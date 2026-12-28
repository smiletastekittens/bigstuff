"""The convergence session: blind round 1, then cross-examination; tiers by family.

At most two rounds: round 2 only when there is a blocker/major finding, a proposed pair, a
routed item or a design question. A dispute that survives round 2 goes to a person. Seats
run concurrently and a failed seat doesn't cancel the others.
"""

from __future__ import annotations

import asyncio
import json
import random
import shutil
import string
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from bigstuff.artifacts import LoadedArtifact
from bigstuff.backends.base import (
    NO_JSON_MARKER,
    BackendExecutionError,
    NoJSONOutput,
    BackendTurnRequest,
    BackendTurnResponse,
    ReviewerBackend,
)
from bigstuff.config import ConsensusConfig, is_model_name
from bigstuff.schemas import SEVERITY_RANK, ReviewerSlotIdentity, reviewer_id_for, to_strict_json_schema
from bigstuff.storage import SessionArchive, generate_session_id

from . import prompts
from .anchors import AnchorCheck, check_anchor
from .counting import SEAT_REASONS, current_records, opinion_uncounted_reason, vote_uncounted_reason
from .attention import AttentionConfig, derive_verdict, project
from .ballots import (
    BallotShape,
    RequiredEntries,
    ballot_classes,
    completeness_errors,
)
from .families import MIN_FAMILIES, SOURCE_STRENGTH, UNKNOWN, attribute_turn, family_of, preflight_errors
from .items import (
    ItemResult,
    ItemsSetup,
    ItemSpec,
    ItemVote,
    anchor_for_check,
    item_counts_as_major,
    latest_votes,
    split_matters,
    tally,
)
from .matching import (
    Proposal,
    _overlap,
    conflicting_edge,
    family_decision,
    hub_clusters,
    line_pair,
    neutral_majority,
    propose_pairs,
    same_heading,
    stated_range,
)
from .questions import propose_question_pairs
from .report import build_report, render_report_markdown
from .state import (
    FindingRecord,
    QuestionRecord,
    QuestionStanceRecord,
    SeatState,
    StanceRecord,
    id_key,
)
from .tiers import (
    HIGH,
    TierInput,
    TierResult,
    compute_tier,
    counts_for_author_rule,
    effective_severity,
    family_severity_opinion,
    most_negative_stance,
    most_negative_verdict,
    quorum,
    synthesize_verdict,
)

ProgressCallback = Callable[[str], None]
MAX_ROUNDS = 3


class PreflightError(ValueError):
    """The panel can't run the convergence protocol (exit 2, before any paid call)."""


class SessionAbortedError(RuntimeError):
    """A session failed before any round completed, so no report could be produced."""

    def __init__(self, message: str, *, session_dir: Path) -> None:
        super().__init__(message)
        self.session_dir = session_dir


def _provider(backend: ReviewerBackend) -> str:
    """The vendor endpoint a backend runs against ('' for the runtime's own)."""
    return str(getattr(backend, "provider", "") or "")


def assign_anonymized_slots(
    backends: list[ReviewerBackend],
    seed: int | None = None,
) -> tuple[list[ReviewerSlotIdentity], dict[str, ReviewerBackend]]:
    """Randomly shuffle backends into 'Reviewer A', 'Reviewer B', ... to eliminate brand bias."""
    if len(backends) > 26:
        raise ValueError("At most 26 concurrent reviewer backends are supported.")
    ids = [reviewer_id_for(b.name, b.model_hint, _provider(b)) for b in backends]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Each reviewer must be a distinct runtime[@provider]:model, got {ids}.")

    shuffled = list(backends)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    identities: list[ReviewerSlotIdentity] = []
    slot_to_backend_obj: dict[str, ReviewerBackend] = {}

    for idx, backend in enumerate(shuffled):
        code = string.ascii_uppercase[idx]
        slot = f"Reviewer {code}"
        identities.append(
            ReviewerSlotIdentity(
                slot=slot,
                short_code=code,
                backend=backend.name,
                model_hint=backend.model_hint,
                reviewer_id=reviewer_id_for(backend.name, backend.model_hint, _provider(backend)),
                requested_model=backend.model_hint,
                provider=_provider(backend),
            )
        )
        slot_to_backend_obj[slot] = backend

    return identities, slot_to_backend_obj


class ConvergenceAborted(SessionAbortedError):
    """Too few families answered a round for its result to count (exit 5)."""


class SeatTurnFailed(RuntimeError):
    """A seat's turn failed on every attempt, or its repaired ballot was still invalid."""


def _no_json(exc: BaseException | None) -> bool:
    """The turn ran but answered without JSON (backends re-wrap the error, keeping its text)."""
    while exc is not None:
        if isinstance(exc, NoJSONOutput) or NO_JSON_MARKER in str(exc):
            return True
        exc = exc.__cause__
    return False


@dataclass
class TurnResult:
    ballot: BaseModel
    response: BackendTurnResponse
    repaired: bool
    missing: list[str]


@dataclass
class Cluster:
    members: list[str]  # hub first
    tier: TierResult
    severity: str
    start_severity: str
    severity_overridden: bool
    match_basis: str
    reviewed: bool
    round1_severity: str = ""  # the members' highest severity as raised, before author updates
    # Counted non-member families' severity opinions (the author rule applied): for severity_split.
    opinions: dict[str, str] = field(default_factory=dict)


@dataclass
class ItemOutcome:
    spec: ItemSpec
    result: ItemResult
    votes: list[ItemVote]
    routed: bool  # sent to round 2 for item_updates


@dataclass
class _Session:
    artifact: LoadedArtifact
    user_context: str
    session_dir: Path
    scratch_dir: Path
    seats: dict[str, SeatState]
    backends: dict[str, ReviewerBackend]
    # The identities written to session.json and the key when the session ends; each learns
    # the model its runtime first reports.
    identities: dict[str, ReviewerSlotIdentity] = field(default_factory=dict)
    findings: dict[str, FindingRecord] = field(default_factory=dict)
    stances: list[StanceRecord] = field(default_factory=list)
    proposals: list[Proposal] = field(default_factory=list)
    decisions: dict[str, dict[str, str]] = field(default_factory=dict)  # pair -> seat -> decision
    extra: list[tuple[str, str, str]] = field(default_factory=list)  # (seat, a, b)
    edges: dict[frozenset[str], str] = field(default_factory=dict)  # edge -> basis
    proposed_matches: list[dict[str, str]] = field(default_factory=list)
    reviewed_ids: set[str] = field(default_factory=set)
    warnings: list[str] = field(default_factory=list)
    degraded: bool = False
    families: list[str] = field(default_factory=list)  # known families after round 1
    q: int = 1
    rounds_completed: int = 0
    next_number: dict[str, int] = field(default_factory=dict)
    shape: BallotShape = field(default_factory=BallotShape)
    questions: dict[str, QuestionRecord] = field(default_factory=dict)
    question_stances: list[QuestionStanceRecord] = field(default_factory=list)
    question_proposals: list[Proposal] = field(default_factory=list)
    item_proposals: list[Proposal] = field(default_factory=list)  # new finding <-> --verify item
    items: dict[str, ItemSpec] = field(default_factory=dict)
    item_votes: dict[str, list[ItemVote]] = field(default_factory=dict)
    item_checks: dict[tuple[str, str], AnchorCheck] = field(default_factory=dict)  # (seat, item)
    routed_items: set[str] = field(default_factory=set)

    @property
    def all_proposals(self) -> list[Proposal]:
        return [*self.proposals, *self.question_proposals, *self.item_proposals]

    def record(self, rid: str) -> FindingRecord | QuestionRecord | None:
        return self.findings.get(rid) or self.questions.get(rid)


class ConvergenceEngine:
    def __init__(
        self,
        *,
        workspace_dir: Path,
        backends: list[ReviewerBackend],
        consensus_config: ConsensusConfig | None = None,
        archive: SessionArchive | None = None,
        family_map: Mapping[str, str] | None = None,
        author_model: str = "",
        items: ItemsSetup | None = None,
        design_map: bool = True,
        attention: AttentionConfig | None = None,
    ) -> None:
        if not backends:
            raise ValueError("ConvergenceEngine requires at least one reviewer.")
        self.workspace_dir = workspace_dir.resolve()
        self.backends = list(backends)
        self.config = consensus_config or ConsensusConfig()
        self.archive = archive or SessionArchive(self.workspace_dir)
        self.family_map = dict(family_map or {})
        self.author_model = author_model.strip()
        self.author_family = family_of(self.author_model, self.family_map) if self.author_model else ""
        self.items = items
        self.design_map = design_map
        self.attention = attention or AttentionConfig()

    def _shape(self, artifact: LoadedArtifact) -> BallotShape:
        questions = self.design_map
        mode = self.items.mode if self.items and self.items.items else ""
        findings = not (self.items and self.items.mode == "verify" and self.items.verify_only)
        return BallotShape(mode=mode, questions=bool(questions), findings=findings)  # type: ignore[arg-type]

    # ------------------------------------------------------------------ pre-flight
    def preflight_errors(self) -> list[str]:
        errors = preflight_errors([(b.name, b.model_hint, _provider(b)) for b in self.backends], self.family_map)
        hint = self._model_choices_hint()
        if hint:
            errors = [f"{e} {hint}" if e.startswith("antigravity reports no model") else e for e in errors]
        if self.author_model and self.author_family == UNKNOWN:
            errors.append(
                f"--author-model {self.author_model!r} maps to no known family; name a model whose "
                "family Bigstuff recognises, or add it to [families] in the global config."
            )
        return errors

    def _model_choices_hint(self) -> str:
        """For a seat refused for having no model: the models its runtime offers (only runtimes
        that can list them, i.e. antigravity), so a caller never has to guess a name."""
        for b in self.backends:
            lister = getattr(b, "list_models", None)
            if b.model_hint or lister is None:
                continue
            ids = [m for m, _ in lister()]
            gemini = [m for m in ids if family_of(m, self.family_map) == "google"]
            if ids:
                shown = gemini or ids
                return f"Its {'Gemini ' if gemini else ''}models: {', '.join(shown)}."
        return ""

    # ------------------------------------------------------------------ session
    async def run_session(
        self,
        artifact: LoadedArtifact,
        *,
        user_context: str = "",
        session_id: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        errors = self.preflight_errors()
        if errors:
            raise PreflightError("; ".join(errors))

        created_at = datetime.now(timezone.utc)
        sid = session_id or generate_session_id(created_at)
        identities, slot_backends = assign_anonymized_slots(self.backends, seed=self.config.random_seed)
        session_dir = self.archive.init_session(
            session_id=sid,
            created_at=created_at,
            artifact=artifact,
            identities=identities,
            user_context=user_context,
        )
        progress = on_progress or (lambda _msg: None)
        scratch: Path | None = None
        try:
            scratch = Path(tempfile.mkdtemp(prefix="bigstuff-"))
            st = _Session(
                artifact=artifact,
                user_context=user_context,
                session_dir=session_dir,
                scratch_dir=scratch,
                seats={
                    i.slot: SeatState(
                        slot=i.slot,
                        short_code=i.short_code,
                        runtime=i.backend,
                        requested_model=i.requested_model,
                        reviewer_id=i.reviewer_id,
                        provider=i.provider,
                    )
                    for i in identities
                },
                backends=slot_backends,
                identities={i.slot: i for i in identities},
                shape=self._shape(artifact),
            )
            if self.items:
                st.warnings.extend(self.items.warnings)
                for spec in self.items.items:
                    st.items[spec.item_id] = spec
                    anchor = anchor_for_check(spec)
                    if anchor is not None:
                        spec.check = check_anchor(anchor, artifact, self.workspace_dir)
            await self._round1(st)
            progress(
                f"Round 1: {len(st.findings)} findings, {len(st.questions)} questions, "
                f"{len(st.items)} items, {len(st.all_proposals)} proposed pairs"
            )

            clusters = self._cluster_all(st)
            qclusters = self._cluster_questions(st)
            outcomes = self._item_outcomes(st, after_round=1)
            st.routed_items = {i for i, o in outcomes.items() if o.routed}
            if self._needs_round2(st):
                await self._round2(st)
                self._resolve_matches(st)
                clusters = self._cluster_all(st)
                qclusters = self._cluster_questions(st)
                outcomes = self._item_outcomes(st, after_round=2)
                progress(f"Round 2: {len(st.edges)} confirmed matches, {len(clusters)} clusters")

            completed_at = datetime.now(timezone.utc)
            report = self._finish(st, sid, created_at, completed_at, clusters, qclusters, outcomes)
            self.archive.finalize_convergence_session(
                session_dir=session_dir,
                report=report,
                report_markdown=render_report_markdown(report),
                status=report["outcome"],
                completed_at=completed_at,
            )
            return report
        except BaseException as exc:
            status = "cancelled" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"
            self.archive.mark_session_failed(
                session_dir=session_dir, status=status, error=str(exc) or type(exc).__name__
            )
            raise
        finally:
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)

    # ------------------------------------------------------------------ turns
    async def _call(
        self, st: _Session, slot: str, request: BackendTurnRequest, *, label: str = ""
    ) -> BackendTurnResponse:
        backend = st.backends[slot]
        attempts = 1 + self.config.turn_retries
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return await backend.run_turn(request)
            except Exception as exc:  # noqa: BLE001 - CLI errors, timeouts, unparseable output
                last = exc
                raw = exc.raw_output if isinstance(exc, BackendExecutionError) else ""
                self.archive.persist_turn_failure(
                    session_dir=st.session_dir,
                    round_number=request.round_number,
                    slot=label or slot,
                    attempt=attempt,
                    error=f"{type(exc).__name__}: {exc}",
                    raw_output=raw,
                )
        raise SeatTurnFailed(f"{slot} failed {attempts} attempt(s): {last}") from last

    @staticmethod
    def _validate(
        payload: dict[str, Any], ballot_cls: type[BaseModel], required: RequiredEntries | None
    ) -> tuple[BaseModel | None, list[str]]:
        try:
            ballot = ballot_cls.model_validate(payload)
        except ValidationError as exc:
            return None, [
                f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in exc.errors()
            ]
        if required is not None:
            return ballot, completeness_errors(ballot, required)
        return ballot, []

    async def _turn(
        self,
        st: _Session,
        slot: str,
        round_number: int,
        prompt: str,
        ballot_cls: type[BaseModel],
        required: RequiredEntries | None,
    ) -> TurnResult:
        request = BackendTurnRequest(
            round_number=round_number,
            slot=slot,
            prompt_text=prompt,
            json_schema=to_strict_json_schema(ballot_cls),
            workspace_dir=self.workspace_dir,
            scratch_dir=st.scratch_dir,
            # A provider seat may carry its own timeout (vendor turns run longer).
            timeout_seconds=getattr(st.backends[slot], "timeout_seconds", None) or self.config.turn_timeout_seconds,
        )
        try:
            resp = await self._call(st, slot, request)
        except SeatTurnFailed as exc:
            if not _no_json(exc.__cause__):
                raise
            return await self._repair_no_json(st, slot, round_number, prompt, request, ballot_cls, required)
        ballot, errors = self._validate(resp.parsed_payload, ballot_cls, required)
        if not errors:
            assert ballot is not None
            self._persist_turn(st, round_number, slot, prompt, resp, ballot, [], repaired=False)
            return TurnResult(ballot, resp, repaired=False, missing=[])

        # One blind repair turn: the seat's own rejected ballot and the errors, nothing from peers.
        # The echo is the parsed ballot, never the CLI's raw output: envelopes, banners and stream
        # logs name the runtime and model, and a repair prompt goes to a reviewer (anonymity).
        self._persist_turn(st, round_number, slot, prompt, resp, ballot, errors, repaired=False, rejected=True)
        repair_prompt = prompts.build_repair_prompt(
            original_prompt=prompt,
            rejected_output=json.dumps(resp.parsed_payload, indent=2, default=str),
            errors=errors,
        )
        first, first_resp = ballot, resp

        def keep_first() -> TurnResult:
            # A valid but incomplete first ballot is accepted, its missing entries as abstentions.
            assert first is not None
            missing = completeness_errors(first, required) if required is not None else []
            self._persist_turn(st, round_number, slot, prompt, first_resp, first, missing, repaired=False)
            return TurnResult(first, first_resp, repaired=False, missing=missing)

        try:
            resp = await self._call(
                st, slot, replace(request, prompt_text=repair_prompt), label=f"{slot} repair"
            )
        except SeatTurnFailed:
            if first is None:
                raise
            return keep_first()
        ballot, errors = self._validate(resp.parsed_payload, ballot_cls, required)
        if ballot is None:
            self._persist_turn(st, round_number, slot, repair_prompt, resp, None, errors, repaired=True, rejected=True)
            if first is None:
                raise SeatTurnFailed(f"{slot}: ballot still invalid after repair: {'; '.join(errors[:5])}")
            return keep_first()
        self._persist_turn(st, round_number, slot, repair_prompt, resp, ballot, errors, repaired=True)
        return TurnResult(ballot, resp, repaired=True, missing=errors)

    async def _repair_no_json(
        self,
        st: _Session,
        slot: str,
        round_number: int,
        prompt: str,
        request: BackendTurnRequest,
        ballot_cls: type[BaseModel],
        required: RequiredEntries | None,
    ) -> TurnResult:
        """One repair turn for an answer with no JSON at all. Nothing of the answer is echoed:
        the raw output names the runtime and model."""
        repair_prompt = prompts.build_repair_prompt(
            original_prompt=prompt,
            rejected_output="(no JSON object was found in your answer)",
            errors=["the answer contained no JSON object: finish the review, then return only the JSON object"],
        )
        resp = await self._call(st, slot, replace(request, prompt_text=repair_prompt), label=f"{slot} repair")
        ballot, errors = self._validate(resp.parsed_payload, ballot_cls, required)
        if ballot is None:
            self._persist_turn(st, round_number, slot, repair_prompt, resp, None, errors, repaired=True, rejected=True)
            raise SeatTurnFailed(f"{slot}: no JSON, and the repaired ballot is invalid: {'; '.join(errors[:5])}")
        self._persist_turn(st, round_number, slot, repair_prompt, resp, ballot, errors, repaired=True)
        return TurnResult(ballot, resp, repaired=True, missing=errors)

    def _persist_turn(
        self,
        st: _Session,
        round_number: int,
        slot: str,
        prompt: str,
        resp: BackendTurnResponse,
        ballot: BaseModel | None,
        errors: list[str],
        *,
        repaired: bool,
        rejected: bool = False,
    ) -> None:
        name = slot + (" repair" if repaired else "") + (" rejected" if rejected else "")
        self.archive.persist_turn_record(
            session_dir=st.session_dir,
            round_number=round_number,
            slot=name,
            prompt_text=prompt,
            raw_output=resp.raw_output,
            record={
                "round_number": round_number,
                "slot": slot,
                "repair": repaired,
                "accepted": not rejected,
                "errors": errors,
                "reported_model": resp.reported_model,
                "schema_enforced": resp.schema_enforced,
                "duration_ms": resp.duration_ms,
                "ballot": ballot.model_dump(mode="json") if ballot is not None else None,
            },
            artifact=st.artifact,
        )

    async def _run_round(
        self,
        st: _Session,
        round_number: int,
        jobs: dict[str, tuple[str, type[BaseModel], RequiredEntries | None]],
    ) -> dict[str, TurnResult]:
        """Run every seat's turn; a failed seat is recorded and the others carry on."""
        slots = list(jobs)
        results = await asyncio.gather(
            *(self._turn(st, s, round_number, *jobs[s]) for s in slots), return_exceptions=True
        )
        out: dict[str, TurnResult] = {}
        for slot, res in zip(slots, results, strict=True):
            if isinstance(res, SeatTurnFailed):
                st.seats[slot].failed_round = round_number
                st.degraded = True
                st.warnings.append(f"seat_failed: {slot} failed in round {round_number}: {res}")
                st.seats[slot].timeline.append({"round": round_number, "failed": True})
            elif isinstance(res, BaseException):
                raise res
            else:
                out[slot] = res
                self._attribute(st, slot, round_number, res)
                if res.missing:
                    st.warnings.append(
                        f"abstentions: {slot} left entries unanswered in round {round_number} "
                        f"after a repair ({'; '.join(res.missing)})"
                    )
        return out

    def _attribute(self, st: _Session, slot: str, round_number: int, res: TurnResult) -> None:
        seat = st.seats[slot]
        reported = res.response.reported_model if is_model_name(res.response.reported_model) else ""
        for note in res.response.notes:
            code, _, detail = note.partition(": ")
            st.warnings.append(f"{code}: {slot} in round {round_number}: {detail}" if detail else f"{note} ({slot})")
        ident = st.identities.get(slot)
        if ident is not None and reported and not ident.reported_model:
            ident.reported_model = reported
        att = attribute_turn(
            runtime=seat.runtime,
            requested_model=seat.requested_model,
            reported_model=reported,
            schema_enforced=res.response.schema_enforced,
            extra=self.family_map,
            provider=seat.provider,
        )
        seat.timeline.append(
            {
                "round": round_number,
                "requested_model": att.requested_model,
                "reported_model": att.reported_model,
                "effective_model": att.effective_model,
                "model_source": att.model_source,
                "family": att.family,
                "schema_enforced": att.schema_enforced,
                "repaired": res.repaired,
                "duration_ms": res.response.duration_ms,
            }
        )
        ballot = res.ballot
        seat.verdicts[round_number] = ballot.verdict  # type: ignore[attr-defined]
        seat.scores[round_number] = ballot.scores.overall  # type: ignore[attr-defined]
        if round_number == 1:
            seat.family, seat.model_source, seat.effective_model = att.family, att.model_source, att.effective_model
            if att.model_source in ("requested", "none", "presumed") and seat.runtime in ("claude", "codex"):
                using = "the requested one" if att.model_source == "requested" else f"its runtime's family ({att.family})"
                st.warnings.append(f"attribution_degraded: {slot} reported no model in round 1; using {using}")
            return
        if not att.reported_model and (att.family == UNKNOWN or att.model_source == "presumed") and seat.family != UNKNOWN:
            # Nothing (recognisable) reported this turn: weaker attribution, not a different family.
            st.warnings.append(
                f"attribution_degraded: {slot}'s model in round {round_number} is unknown "
                f"({att.model_source}); keeping its round-1 family {seat.family}"
            )
            return
        if att.family != seat.family:
            if not seat.uncounted_from:
                seat.uncounted_from = round_number
                st.warnings.append(
                    f"family_changed: {slot} answered round {round_number} with {att.effective_model or '?'} "
                    f"({att.family}), not {seat.family}; its later votes are recorded but not counted"
                )
        elif seat.effective_model and att.effective_model != seat.effective_model:
            st.warnings.append(
                f"model_changed: {slot} answered round {round_number} with {att.effective_model} "
                f"(round 1: {seat.effective_model})"
            )
        if SOURCE_STRENGTH[att.model_source] < SOURCE_STRENGTH[seat.model_source]:
            st.warnings.append(
                f"attribution_degraded: {slot}'s model in round {round_number} is {att.model_source} "
                f"(round 1: {seat.model_source})"
            )

    def _add_finding(self, st: _Session, slot: str, draft: Any, round_number: int, family: str) -> FindingRecord:
        seat = st.seats[slot]
        n = st.next_number.get(slot, 0) + 1
        st.next_number[slot] = n
        rec = FindingRecord(
            internal_id=f"{seat.short_code}-{n}",
            slot=slot,
            family=family,
            draft=draft,
            check=check_anchor(draft.anchor, st.artifact, self.workspace_dir),
            round_raised=round_number,
            severity=draft.severity,
            proposal=draft.proposal,
        )
        if rec.check.warning:
            st.warnings.append(f"anchor_out_of_bounds: {rec.internal_id}: {rec.check.warning}")
        st.findings[rec.internal_id] = rec
        return rec

    def _counted_seats(self, st: _Session, round_number: int, results: Mapping[str, TurnResult]) -> set[str]:
        return {s for s in results if st.seats[s].counted_in(round_number)}

    @staticmethod
    def _failure_reasons(st: _Session, round_number: int) -> str:
        """The round's seat failures, so an abort says why (a quota, a login, no JSON)."""
        prefix = "seat_failed: "
        lines = [
            w[len(prefix):][:400]
            for w in st.warnings
            if w.startswith(prefix) and f" failed in round {round_number}: " in w
        ]
        return "".join(f"\n  - {line}" for line in lines)

    def _check_floor(self, st: _Session, round_number: int, results: Mapping[str, TurnResult]) -> None:
        answered = {st.seats[s].family for s in self._counted_seats(st, round_number, results)}
        answered &= set(st.families)
        if len(answered) < st.q:
            raise ConvergenceAborted(
                f"Round {round_number}: only {len(answered)} known families returned valid ballots; "
                f"{st.q} are needed for the round to count{self._failure_reasons(st, round_number)}",
                session_dir=st.session_dir,
            )

    # ------------------------------------------------------------------ round 1
    def _round1_required(self, st: _Session) -> RequiredEntries | None:
        if not st.shape.mode:
            return None
        return RequiredEntries(items=frozenset(st.items), assessment_field=st.shape.assessment_field)

    async def _round1(self, st: _Session) -> None:
        r1_cls = ballot_classes(st.shape)[0]
        required = self._round1_required(st)
        jobs = {
            slot: (
                prompts.build_round1_prompt(
                    slot=slot,
                    artifact=st.artifact,
                    user_context=st.user_context,
                    embed_json_schema=st.backends[slot].needs_embedded_schema,
                    shape=st.shape,
                    items=list(st.items.values()),
                    items_setup=self.items,
                ),
                r1_cls,
                required,
            )
            for slot in st.seats
        }
        results = await self._run_round(st, 1, jobs)
        st.families = sorted({st.seats[s].family for s in results} - {UNKNOWN})
        if len(st.families) < MIN_FAMILIES:
            raise ConvergenceAborted(
                f"Round 1: valid ballots came from {len(st.families)} known families "
                f"({', '.join(st.families) or 'none'}); convergence needs {MIN_FAMILIES}{self._failure_reasons(st, 1)}",
                session_dir=st.session_dir,
            )
        if len(st.families) == 2:
            st.warnings.append(
                f"two_families: {' and '.join(st.families)} only (reduced mode): no neutral family confirms "
                "matches, so the two authors decide them (mutual endorsement plus nearby anchors, or both naming the pair); only "
                "converged findings go to the agent queue, and corroborated ones go to you."
            )
        st.q = quorum(len(st.families))
        for slot in sorted(results, key=lambda s: st.seats[s].short_code):
            ballot = results[slot].ballot
            family = st.seats[slot].family
            for draft in getattr(ballot, "findings", None) or []:
                self._add_finding(st, slot, draft, 1, family)
            for n, q in enumerate(getattr(ballot, "design_questions", None) or [], start=1):
                qid = f"{st.seats[slot].short_code}-Q{n}"
                qcheck = check_anchor(q.anchor, st.artifact, self.workspace_dir)
                if qcheck.warning:
                    st.warnings.append(f"anchor_out_of_bounds: {qid}: {qcheck.warning}")
                st.questions[qid] = QuestionRecord(
                    internal_id=qid, slot=slot, family=family, draft=q, check=qcheck
                )
            if st.shape.mode:
                self._record_item_votes(st, slot, getattr(ballot, st.shape.assessment_field), 1)
        st.proposals = propose_pairs(list(st.findings.values()))
        st.question_proposals = propose_question_pairs(list(st.questions.values()), start=len(st.proposals) + 1)
        st.item_proposals = self._propose_item_pairs(st, start=len(st.proposals) + len(st.question_proposals) + 1)
        st.rounds_completed = 1
        self._persist_state(st, 1)

    def _record_item_votes(self, st: _Session, slot: str, entries: Sequence[Any], round_number: int) -> None:
        seat = st.seats[slot]
        mode = st.shape.mode
        latest = {e.item_id: e for e in entries if e.item_id in st.items}
        for item_id, e in latest.items():
            seat_counted = seat.counted_in(round_number) and seat.family in (st.families or [seat.family])
            counted = seat_counted and counts_for_author_rule(
                mode, e.value, is_author_family=self._is_author_family(seat.family)
            )
            st.item_votes.setdefault(item_id, []).append(
                ItemVote(
                    seat=slot,
                    family=seat.family,
                    value=e.value,
                    rationale=e.rationale,
                    round_number=round_number,
                    counted=counted,
                    seat_counted=seat_counted,
                    fix_harm=getattr(e, "fix_harm", "") or "",
                )
            )
            anchor = getattr(e, "anchor", None)
            if anchor is not None:
                icheck = check_anchor(anchor, st.artifact, self.workspace_dir)
                if icheck.warning:
                    st.warnings.append(f"anchor_out_of_bounds: {slot} on item {item_id}: {icheck.warning}")
                st.item_checks[(slot, item_id)] = icheck

    def _propose_item_pairs(self, st: _Session, *, start: int) -> list[Proposal]:
        """--verify: a new finding whose line anchor overlaps an unresolved item's re-checked
        anchor is proposed as a match to that item."""
        if not (self.items and self.items.mode == "verify"):
            return []
        out: list[Proposal] = []
        n = start
        # Items round 1 already settled as fixed or obsolete take no pairs: a new finding there
        # stays a finding, so it can't vanish into a resolved item.
        resolved = {
            i for i, o in self._item_outcomes(st, after_round=1).items()
            if o.result.result == "converged" and o.result.value in ("fixed", "obsolete")
        }
        for f in sorted(st.findings.values(), key=lambda f: id_key(f.internal_id)):
            if f.scope != "line" or not f.check.checked:
                continue
            for spec in st.items.values():
                c = spec.check
                if c is None or not c.checked or spec.item_id in resolved:
                    continue
                if (c.path, c.source) != (f.check.path, f.check.source):
                    continue
                if _overlap(stated_range(c), stated_range(f.check)) or _overlap(
                    (c.matched_start, c.matched_end), (f.check.matched_start, f.check.matched_end)
                ):
                    out.append(Proposal(f"P{n}", f.internal_id, spec.item_id, "item", True))
                    n += 1
        return out

    def _item_outcomes(self, st: _Session, *, after_round: int) -> dict[str, ItemOutcome]:
        out: dict[str, ItemOutcome] = {}
        mode = st.shape.mode
        if not mode:
            return out
        for item_id, spec in st.items.items():
            votes = latest_votes(st.item_votes.get(item_id, []))
            routed = item_id in st.routed_items
            # Items not routed to round 2 keep their round-1 result.
            res = tally(votes, after_round=after_round if routed else 1, min_families=self._item_min_families(st))
            out[item_id] = ItemOutcome(
                spec=spec,
                result=res,
                votes=votes,
                routed=routed or (after_round == 1 and split_matters(spec, res)),
            )
        return out

    def _item_min_families(self, st: _Session) -> int:
        """Families that must agree on an item: 2, or 1 when only one family is outside the
        author's (two families under --author-model), else the author rule would block every
        `fixed` for good."""
        independent = [f for f in st.families if not self._is_author_family(f)]
        return 1 if len(independent) < 2 else 2

    def _active_seats(self, st: _Session) -> list[str]:
        """Seats asked in round 2: all but those that failed round 1."""
        return [s for s, seat in st.seats.items() if seat.failed_round != 1]

    def _needs_round2(self, st: _Session) -> bool:
        high = any(f.active and f.severity in HIGH for f in st.findings.values())
        return high or bool(st.all_proposals) or bool(st.routed_items) or bool(st.questions)

    # ------------------------------------------------------------------ round 2
    def _round2_required(self, st: _Session, slot: str) -> RequiredEntries:
        stances: set[str] = set()
        for f in st.findings.values():
            if f.active and f.slot != slot and f.severity in HIGH:
                stances.add(f.internal_id)
        pairs: set[str] = set()
        for p in st.proposals:
            a, b = st.findings[p.left], st.findings[p.right]
            for half in (a, b):
                if half.slot != slot:
                    stances.add(half.internal_id)
            if slot not in (a.slot, b.slot):
                pairs.add(p.pair_id)
        for p in st.question_proposals:
            if slot not in (st.questions[p.left].slot, st.questions[p.right].slot):
                pairs.add(p.pair_id)
        for p in st.item_proposals:
            if st.findings[p.left].slot != slot:
                pairs.add(p.pair_id)
        own = {f.internal_id for f in st.findings.values() if f.active and f.slot == slot}
        questions = {qid for qid, q in st.questions.items() if q.slot != slot}
        return RequiredEntries(
            stances=frozenset(stances),
            pairs=frozenset(pairs),
            own=frozenset(own),
            items=frozenset(st.routed_items),
            questions=frozenset(questions),
        )

    async def _round2(self, st: _Session) -> None:
        r2_cls = ballot_classes(st.shape)[1]
        jobs: dict[str, tuple[str, type[BaseModel], RequiredEntries | None]] = {}
        for slot in self._active_seats(st):
            req = self._round2_required(st, slot)
            st.reviewed_ids |= req.stances | req.questions
            own = sorted((f for f in st.findings.values() if f.active and f.slot == slot), key=lambda f: id_key(f.internal_id))
            peers = sorted((f for f in st.findings.values() if f.active and f.slot != slot), key=lambda f: id_key(f.internal_id))
            prompt = prompts.build_round2_prompt(
                slot=slot,
                artifact=st.artifact,
                own=own,
                peers=peers,
                proposals=st.all_proposals,
                required=req,
                user_context=st.user_context,
                embed_json_schema=st.backends[slot].needs_embedded_schema,
                shape=st.shape,
                questions=sorted(st.questions.values(), key=lambda q: id_key(q.internal_id)),
                items=[st.items[i] for i in sorted(st.routed_items)],
                item_votes=st.item_votes,
                items_setup=self.items,
            )
            jobs[slot] = (prompt, r2_cls, req)
        results = await self._run_round(st, 2, jobs)
        self._check_floor(st, 2, results)
        pair_ids = {p.pair_id: p for p in st.all_proposals}
        for slot in sorted(results, key=lambda s: st.seats[s].short_code):
            ballot = results[slot].ballot
            self._apply_own_updates(st, slot, ballot.own_updates, 2)  # type: ignore[attr-defined]
            self._record_stances(st, slot, ballot.peer_stances, 2)  # type: ignore[attr-defined]
            self._record_question_stances(st, slot, getattr(ballot, "question_stances", None) or [], 2)
            if st.routed_items:
                updates = [u for u in getattr(ballot, "item_updates", None) or [] if u.item_id in st.routed_items]
                self._record_item_votes(st, slot, updates, 2)
            for d in ballot.match_decisions:  # type: ignore[attr-defined]
                p = pair_ids.get(d.pair_id)
                if p and slot not in self._pair_authors(st, p):
                    st.decisions.setdefault(d.pair_id, {})[slot] = d.decision
            for m in ballot.extra_matches:  # type: ignore[attr-defined]
                st.extra.append((slot, m.left_id, m.right_id))
        # Late findings are added after every seat's stances are in, so no seat can vote on one.
        if st.shape.findings:
            for slot in sorted(results, key=lambda s: st.seats[s].short_code):
                seat = st.seats[slot]
                family = seat.timeline[-1].get("family", seat.family)
                if family == UNKNOWN and seat.counted_in(2):
                    family = seat.family  # nothing reported this turn: keep the round-1 family
                for draft in results[slot].ballot.late_findings:  # type: ignore[attr-defined]
                    self._add_finding(st, slot, draft, 2, family)
        st.rounds_completed = 2
        self._persist_state(st, 2)

    @staticmethod
    def _pair_authors(st: _Session, p: Proposal) -> set[str]:
        if p.basis == "item":
            return {st.findings[p.left].slot}
        a, b = st.record(p.left), st.record(p.right)
        return {r.slot for r in (a, b) if r is not None}

    def _record_question_stances(self, st: _Session, slot: str, entries: Sequence[Any], round_number: int) -> None:
        latest = {e.question_id: e for e in entries}
        for qid, e in latest.items():
            q = st.questions.get(qid)
            if q is None or q.slot == slot:
                continue
            st.question_stances.append(
                QuestionStanceRecord(
                    seat=slot,
                    target_id=qid,
                    is_open=e.is_open,
                    preferred_option=e.preferred_option,
                    argument=e.argument,
                    round_number=round_number,
                )
            )

    def _apply_own_updates(self, st: _Session, slot: str, updates: Sequence[Any], round_number: int) -> list[str]:
        """Apply a seat's updates to its own findings; returns the IDs it withdrew. A seat that no
        longer counts (a family change) can't withdraw or rewrite its round-1 family's findings:
        its updates stay in the turn record only."""
        withdrawn: list[str] = []
        if not st.seats[slot].counted_in(round_number):
            return withdrawn
        for u in updates:
            f = st.findings.get(u.finding_id)
            if f is None or f.slot != slot or not f.active:
                continue
            f.last_action = u.action
            if u.action == "withdraw":
                f.status, f.withdrawn_round = "withdrawn", round_number
                withdrawn.append(f.internal_id)
            elif u.action == "modify":
                f.severity = u.updated_severity
                if u.updated_proposal.strip():
                    f.proposal = u.updated_proposal.strip()
        return withdrawn

    def _record_stances(self, st: _Session, slot: str, stances: Sequence[Any], round_number: int) -> None:
        latest = {s.target_id: s for s in stances}  # a repeated target: the last entry wins
        for target, s in latest.items():
            f = st.findings.get(target)
            if f is None or f.slot == slot:
                continue
            # Every round's stance is kept: the latest one from a round the seat still counts in
            # is its current stance (`_current_stances`), so a later uncounted vote never erases
            # an earlier counted one. An empty severity opinion keeps the seat's earlier one.
            opinion = s.severity_opinion
            if not opinion:
                earlier = [r for r in st.stances if r.seat == slot and r.target_id == target and r.severity_opinion]
                opinion = earlier[-1].severity_opinion if earlier else ""
            st.stances.append(
                StanceRecord(
                    seat=slot,
                    target_id=target,
                    stance=s.stance,
                    severity_opinion=opinion,
                    evidence=s.evidence,
                    round_number=round_number,
                    settle_by=getattr(s, "settle_by", "") or "",
                )
            )

    def _current_stances(self, st: _Session) -> list[StanceRecord]:
        """Per (seat, target): the latest stance from a round the seat counts in, else its latest."""
        return self._current(st, st.stances)

    def _current_question_stances(self, st: _Session) -> list[QuestionStanceRecord]:
        return self._current(st, st.question_stances)

    def _uncounted(self, st: _Session, r: Any, context: str, value: str, *, own_member: bool = False) -> str:
        """Why a recorded vote doesn't count ("" when it does): see `counting.py`."""
        seat = st.seats[r.seat]
        return vote_uncounted_reason(
            family=seat.family,
            uncounted_from=seat.uncounted_from,
            round_number=r.round_number,
            panel_families=st.families,
            author_family=self.author_family,
            context=context,
            value=value,
            own_member=own_member,
        )

    def _counts(self, st: _Session, r: Any, context: str, value: str) -> bool:
        return not self._uncounted(st, r, context, value)

    def _counted_finding_stances(self, st: _Session) -> list[StanceRecord]:
        """The stances the tiers counted, for the report's positions and map."""
        return [r for r in self._current_stances(st) if self._counts(st, r, "finding", r.stance)]

    def _counted_question_stances(self, st: _Session) -> list[QuestionStanceRecord]:
        return [r for r in self._current_question_stances(st) if self._counts(st, r, "question", r.is_open)]

    @staticmethod
    def _current(st: _Session, records: Sequence[Any]) -> list[Any]:
        return current_records(records, lambda seat, rnd: st.seats[seat].counted_in(rnd))

    # ------------------------------------------------------------------ matching
    def _is_author_family(self, family: str) -> bool:
        return bool(self.author_family) and family == self.author_family

    def _family_stances_for_conflicts(self, st: _Session) -> dict[str, dict[str, str]]:
        """Each family's counted stance per finding; an active author's keep/modify endorses its own."""
        raw: dict[str, dict[str, list[str]]] = {}
        for r in self._current_stances(st):
            seat = st.seats[r.seat]
            if not seat.counted_in(r.round_number):
                continue
            if not counts_for_author_rule("finding", r.stance, is_author_family=self._is_author_family(seat.family)):
                continue
            raw.setdefault(seat.family, {}).setdefault(r.target_id, []).append(r.stance)
        for f in st.findings.values():
            seat = st.seats[f.slot]
            if f.active and f.last_action in ("keep", "modify") and seat.counted_in(2):
                raw.setdefault(seat.family, {}).setdefault(f.internal_id, []).append("endorse")
        return {
            fam: {fid: most_negative_stance(v) or "" for fid, v in per.items()} for fam, per in raw.items()
        }

    def _counted_endorses(self, st: _Session, seat_slot: str, target: str) -> bool:
        seat = st.seats[seat_slot]
        return any(
            r.seat == seat_slot and r.target_id == target and r.stance == "endorse" and seat.counted_in(r.round_number)
            for r in self._current_stances(st)
        )

    def _resolve_matches(self, st: _Session) -> None:
        """Confirm edges once, after round 2; they are frozen from here on."""
        self._resolve_item_matches(st)
        # Late findings are never matched; findings and questions never match each other.
        active = {fid for fid, f in st.findings.items() if f.active and not f.late} | set(st.questions)
        is_question = set(st.questions)
        decisions = {pid: dict(v) for pid, v in st.decisions.items()}
        proposal_by_pair = {frozenset((p.left, p.right)): p for p in [*st.proposals, *st.question_proposals]}
        candidates: dict[frozenset[str], str] = {}
        author_only: dict[frozenset[str], dict[str, str]] = {}
        # Pairs an author named as the same issue (extra_matches), by the naming authors' slots.
        named_by: dict[frozenset[str], set[str]] = {}

        for slot, a, b in st.extra:
            if a not in active or b not in active or a == b or ((a in is_question) != (b in is_question)):
                continue
            fa, fb = st.record(a), st.record(b)
            assert fa is not None and fb is not None
            if fa.slot == fb.slot:
                continue
            key = frozenset((a, b))
            seat = st.seats[slot]
            neutral = seat.family not in (fa.family, fb.family) and not self._is_author_family(seat.family)
            if slot in (fa.slot, fb.slot) and seat.counted_in(2):
                named_by.setdefault(key, set()).add(slot)
            if key in proposal_by_pair:
                p = proposal_by_pair[key]
                if slot not in (fa.slot, fb.slot):
                    decisions.setdefault(p.pair_id, {}).setdefault(slot, "confirm")
                continue
            if neutral and seat.counted_in(2) and slot not in (fa.slot, fb.slot):
                candidates[key] = "peer"
            else:
                author_only.setdefault(key, {"left": a, "right": b, "proposed_by": slot})

        for p in [*st.proposals, *st.question_proposals]:
            if p.left not in active or p.right not in active:
                continue
            fa, fb = st.record(p.left), st.record(p.right)
            assert fa is not None and fb is not None
            neutral_families = self._neutral_families(fa, fb, st)
            by_family: dict[str, str | None] = {}
            for fam in neutral_families:
                seat_decisions = [
                    d
                    for s, d in decisions.get(p.pair_id, {}).items()
                    if st.seats[s].family == fam and st.seats[s].counted_in(2)
                ]
                by_family[fam] = family_decision(seat_decisions)
            merged = neutral_majority(by_family)
            key = frozenset((p.left, p.right))
            # The mutual rule applies only when no neutral family can vote at all (e.g. the
            # author family is the only one left); a neutral that abstained or failed doesn't
            # hand the decision to the two authors.
            neutral_exists = self._neutral_exists(st, neutral_families)
            named = named_by.get(key, set()) >= {fa.slot, fb.slot}
            if merged is True:
                candidates[key] = p.basis
            elif merged is None and not neutral_exists and self._mutual(st, fa, fb, named=named):
                candidates[key] = "mutual"
            elif merged is None and neutral_exists:
                st.warnings.append(
                    f"match_undecided: {p.pair_id} ({p.left}, {p.right}) not merged: no neutral family decided it"
                )

        # A pair no proposal covered, named by both authors: with no neutral family to ask, the
        # mutual rule decides it (two families, or the author family as the only other one).
        for key, slots in named_by.items():
            if key in candidates or key in proposal_by_pair or key not in author_only:
                continue
            a, b = author_only[key]["left"], author_only[key]["right"]
            fa, fb = st.record(a), st.record(b)
            assert fa is not None and fb is not None
            if slots >= {fa.slot, fb.slot} and not self._neutral_exists(st, self._neutral_families(fa, fb, st)):
                if self._mutual(st, fa, fb, named=True):
                    candidates[key] = "mutual"

        # Recorded only when no counted neutral family proposed the same pair.
        st.proposed_matches.extend(v for k, v in author_only.items() if k not in candidates)
        family_stances = self._family_stances_for_conflicts(st)
        for fam, per in self._family_question_stances(st).items():
            family_stances.setdefault(fam, {}).update(per)
        for key, basis in candidates.items():
            a, b = sorted(key, key=id_key)
            if conflicting_edge(a, b, family_stances):
                st.warnings.append(f"match_conflict: {a} and {b} not merged: a family endorsed one and disputed the other")
                continue
            st.edges[key] = basis

    def _family_question_stances(self, st: _Session) -> dict[str, dict[str, str]]:
        raw: dict[str, dict[str, list[str]]] = {}
        for r in self._current_question_stances(st):
            seat = st.seats[r.seat]
            if not seat.counted_in(r.round_number):
                continue
            if not counts_for_author_rule("question", r.is_open, is_author_family=self._is_author_family(seat.family)):
                continue
            raw.setdefault(seat.family, {}).setdefault(r.target_id, []).append(r.stance)
        # Raising a question endorses it, for the conflict rule only (as keep/modify does for findings).
        for q in st.questions.values():
            seat = st.seats[q.slot]
            if seat.counted_in(2):
                raw.setdefault(seat.family, {}).setdefault(q.internal_id, []).append("endorse")
        return {fam: {qid: most_negative_stance(v) or "" for qid, v in per.items()} for fam, per in raw.items()}

    def _resolve_item_matches(self, st: _Session) -> None:
        """--verify: a new finding confirmed as the same issue as an unresolved item joins the
        item (status `absorbed`) and gets no new ID. Neutral families: all but the finding's."""
        # An item round 2 settled as fixed or obsolete is resolved: a finding there stays a finding.
        resolved = {
            i for i, o in self._item_outcomes(st, after_round=2).items()
            if o.result.result in ("converged", "agreed") and o.result.value in ("fixed", "obsolete")
        }
        for p in st.item_proposals:
            f = st.findings[p.left]
            spec = st.items[p.right]
            if not f.active or spec.item_id in resolved:
                continue
            neutral = set(st.families) - {f.family}
            if self.author_family:
                neutral.discard(self.author_family)
            by_family = {
                fam: family_decision(
                    d
                    for s, d in st.decisions.get(p.pair_id, {}).items()
                    if st.seats[s].family == fam and st.seats[s].counted_in(2)
                )
                for fam in neutral
            }
            if neutral_majority(by_family) is True:
                f.status = "absorbed"
                spec.absorbed.append(f.internal_id)
                if SEVERITY_RANK[f.severity] > SEVERITY_RANK.get(spec.severity, 0):
                    # The item takes the absorbed finding's severity, so it can't count for less.
                    spec.severity = f.severity
                if f.family not in spec.raised_again_by:
                    spec.raised_again_by.append(f.family)
                st.warnings.append(f"raised_again: {f.internal_id} is item {spec.item_id} raised again; it joins the item")

    def _neutral_families(self, fa: Any, fb: Any, st: _Session) -> set[str]:
        out = set(st.families) - {fa.family, fb.family}
        if self.author_family:
            out.discard(self.author_family)
        return out

    def _neutral_exists(self, st: _Session, neutral_families: set[str]) -> bool:
        return any(seat.family in neutral_families and seat.counted_in(2) for seat in st.seats.values())

    def _mutual(self, st: _Session, fa: Any, fb: Any, *, named: bool = False) -> bool:
        """No counted neutral family can decide the pair, so the two authors do.

        Design questions (no endorse stance): both authors named the pair in `extra_matches`.
        Findings: both authors endorse each other's finding, and either their line anchors
        overlap or nearly do (status verified or relocated), or their section anchors name the
        same heading, or both authors named the pair."""
        if isinstance(fa, QuestionRecord) or isinstance(fb, QuestionRecord):
            return named
        if not (self._counted_endorses(st, fa.slot, fb.internal_id) and self._counted_endorses(st, fb.slot, fa.internal_id)):
            return False
        if named:
            return True
        if fa.scope == "section" and fb.scope == "section":
            return bool(fa.check.path) and fa.check.path == fb.check.path and same_heading(
                fa.draft.anchor.section, fb.draft.anchor.section
            )
        if fa.check.status not in ("verified", "relocated") or fb.check.status not in ("verified", "relocated"):
            return False
        return line_pair(fa, fb)

    # ------------------------------------------------------------------ clusters and tiers
    def _cluster_all(self, st: _Session) -> list[Cluster]:
        survivors = [fid for fid, f in st.findings.items() if f.active]
        edges = [e for e in st.edges if e <= set(survivors)]
        clusters = [self._evaluate(st, members) for members in hub_clusters(survivors, edges)]
        return clusters

    def _cluster_questions(self, st: _Session) -> list[Cluster]:
        ids = list(st.questions)
        edges = [e for e in st.edges if e <= set(ids)]
        return [self._evaluate_question(st, members) for members in hub_clusters(ids, edges)]

    def _evaluate_question(self, st: _Session, members: list[str]) -> Cluster:
        recs = [st.questions[m] for m in members]
        member_families = frozenset(q.family for q in recs if q.family in st.families)
        votes: dict[str, list[str]] = {}
        ids = set(members)
        for r in self._current_question_stances(st):
            if r.target_id not in ids:
                continue
            seat = st.seats[r.seat]
            why = self._uncounted(st, r, "question", r.is_open, own_member=st.questions[r.target_id].slot == r.seat)
            if not why:
                votes.setdefault(seat.family, []).append(r.stance)
        stances = {fam: most_negative_stance(v) or "" for fam, v in votes.items()}
        cluster_edges = {e: b for e, b in st.edges.items() if e <= ids}
        cross = any(
            len({st.questions[x].family for x in e}) == 2 and all(st.questions[x].family in st.families for x in e)
            for e in cluster_edges
        )
        reviewed = bool(ids & st.reviewed_ids)
        tier = compute_tier(
            TierInput(
                member_families=member_families,
                stances=stances,
                quorum=st.q,
                cross_family_edge=cross,
                reviewed=reviewed,
            )
        )
        blocking = any(q.draft.blocking for q in recs)
        sev = "major" if blocking else "minor"
        return Cluster(
            members=members,
            tier=tier,
            severity=sev,
            start_severity=sev,
            severity_overridden=False,
            match_basis="peer" if cluster_edges else "",
            reviewed=reviewed,
        )

    def _latest_stances(self, st: _Session, members: Sequence[str]) -> list[StanceRecord]:
        ids = set(members)
        return [r for r in self._current_stances(st) if r.target_id in ids]

    def _evaluate(self, st: _Session, members: list[str]) -> Cluster:
        recs = [st.findings[m] for m in members]
        surviving = [f for f in recs if f.active]
        member_families = frozenset(f.family for f in surviving if f.family in st.families)

        stance_votes: dict[str, list[str]] = {}
        opinions_by_family: dict[str, list[str]] = {}
        start = max((f.severity for f in surviving), key=SEVERITY_RANK.__getitem__, default="minor")
        for r in self._latest_stances(st, [f.internal_id for f in surviving]):
            seat = st.seats[r.seat]
            why = self._uncounted(st, r, "finding", r.stance, own_member=st.findings[r.target_id].slot == r.seat)
            if why in SEAT_REASONS:
                continue  # nothing of this vote counts, its severity opinion included
            if not why:
                stance_votes.setdefault(seat.family, []).append(r.stance)
            if r.severity_opinion and not opinion_uncounted_reason(
                family=seat.family,
                opinion=r.severity_opinion,
                stated=start,
                raiser_families=member_families,
                author_family=self.author_family,
            ):
                opinions_by_family.setdefault(seat.family, []).append(r.severity_opinion)
        stances = {fam: most_negative_stance(v) or "" for fam, v in stance_votes.items()}
        opinions = {
            fam: op for fam, v in opinions_by_family.items() if (op := family_severity_opinion(v))
        }
        severity, overridden = effective_severity([f.severity for f in surviving], opinions, st.q)

        member_ids = {f.internal_id for f in surviving}
        cluster_edges = {e: b for e, b in st.edges.items() if e <= member_ids}
        cross = any(
            len({st.findings[x].family for x in e}) == 2
            and all(st.findings[x].family in st.families for x in e)
            for e in cluster_edges
        )
        tier = compute_tier(
            TierInput(
                member_families=member_families,
                stances=stances,
                quorum=st.q,
                all_withdrawn=not surviving,
                cross_family_edge=cross,
                line_cluster=any(f.scope == "line" for f in surviving),
                anchor_ok=any(f.check.checked for f in surviving),
                late=bool(surviving) and all(f.late for f in surviving),
                reviewed=bool(member_ids & st.reviewed_ids),
            )
        )
        bases = set(cluster_edges.values())
        if "mutual" in bases:
            basis = "anchor+mutual"
        elif bases and bases == {"line"}:
            basis = "anchor+peer"
        elif bases:
            basis = "peer"
        else:
            basis = ""
        return Cluster(
            members=members,
            tier=tier,
            severity=severity,
            start_severity=start,
            severity_overridden=overridden,
            match_basis=basis,
            reviewed=bool(member_ids & st.reviewed_ids),
            round1_severity=max((f.draft.severity for f in surviving), key=SEVERITY_RANK.__getitem__, default="minor"),
            opinions=opinions,
        )

    # ------------------------------------------------------------------ result
    def _family_verdicts(self, st: _Session) -> dict[str, str]:
        votes: dict[str, list[str]] = {}
        for seat in st.seats.values():
            latest = seat.latest_verdict()
            if latest is None or seat.family not in st.families:
                continue
            r, verdict = latest
            if not seat.counted_in(r):
                # A family change: the last verdict cast while the seat still counted.
                earlier = [rr for rr in seat.verdicts if seat.counted_in(rr)]
                if not earlier:
                    continue
                r = max(earlier)
                verdict = seat.verdicts[r]
            if vote_uncounted_reason(
                family=seat.family,
                uncounted_from=seat.uncounted_from,
                round_number=r,
                panel_families=st.families,
                author_family=self.author_family,
                context="verdict",
                value=verdict,
            ):
                continue
            votes.setdefault(seat.family, []).append(verdict)
        return {fam: most_negative_verdict(v) or "" for fam, v in votes.items()}

    def _finish(
        self,
        st: _Session,
        sid: str,
        created_at: datetime,
        completed_at: datetime,
        clusters: list[Cluster],
        qclusters: Sequence[Cluster] = (),
        outcomes: Mapping[str, ItemOutcome] | None = None,
    ) -> dict[str, Any]:
        outcomes = outcomes or {}
        family_verdicts = self._family_verdicts(st)
        accepted = [c.severity for c in clusters if c.tier.tier in ("converged", "corroborated")]
        disputed_high = any(c.tier.tier == "disputed" and c.severity in HIGH for c in clusters)
        # Blocking design questions: accepted ones count as major findings, disputed ones block.
        accepted += ["major" for c in qclusters if c.severity == "major" and c.tier.tier in ("converged", "corroborated")]
        disputed_high |= any(c.severity == "major" and c.tier.tier == "disputed" for c in qclusters)
        for o in outcomes.values():
            if sev := item_counts_as_major(o.spec, o.result):
                accepted.append(sev)
            if split_matters(o.spec, o.result):
                disputed_high = True
        # Verdict quorum is over the families whose verdicts count (under --author-model the
        # author family's passing verdict doesn't), not over the whole panel.
        verdict_q = quorum(len(family_verdicts)) if family_verdicts else st.q
        verdict = synthesize_verdict(
            family_verdicts, verdict_q, accepted_severities=accepted, disputed_high=disputed_high
        )
        outcome = "no_consensus" if disputed_high else "consensus"
        report = build_report(
            session_id=sid,
            created_at=created_at,
            completed_at=completed_at,
            artifact=st.artifact,
            session_dir=st.session_dir,
            outcome=outcome,
            verdict=verdict,
            family_verdicts=family_verdicts,
            degraded=st.degraded,
            rounds_completed=st.rounds_completed,
            families=st.families,
            quorum=st.q,
            author_model=self.author_model,
            author_family=self.author_family,
            seats=list(st.seats.values()),
            findings=st.findings,
            clusters=clusters,
            stances=self._counted_finding_stances(st),
            proposals=st.proposals,
            edges=st.edges,
            proposed_matches=st.proposed_matches,
            warnings=st.warnings,
            first_finding_number=self.items.next_finding_number if self.items and self.items.mode == "verify" else 1,
            first_question_number=self.items.next_question_number if self.items and self.items.mode == "verify" else 1,
            questions=st.questions,
            question_clusters=qclusters,
            question_stances=self._counted_question_stances(st),
            items_setup=self.items,
            item_outcomes=outcomes,
            item_checks=st.item_checks,
            shape=st.shape,
        )
        # Attention-first: route everything, then derive the verdict from the two lists.
        project(
            report,
            config=self.attention,
            skipped_paths=st.artifact.skipped,
        )
        report["voted_verdict"] = verdict
        report["verdict"] = derive_verdict(report, family_verdicts, verdict_q)
        return report

    def _persist_state(self, st: _Session, round_number: int) -> None:
        state = {
            "round_number": round_number,
            "findings": [
                {
                    "internal_id": f.internal_id,
                    "slot": f.slot,
                    "family": f.family,
                    "status": f.status,
                    "severity": f.severity,
                    "round_raised": f.round_raised,
                    "claim": f.draft.claim,
                    "anchor_status": f.check.status,
                    "anchor_path": f.check.path or f.draft.anchor.path,
                    "anchor_scope": f.scope,
                    "category": f.draft.category,
                    "anchor_lines": [f.check.start_line, f.check.end_line],
                    "matched_lines": [f.check.matched_start, f.check.matched_end],
                }
                for f in sorted(st.findings.values(), key=lambda f: id_key(f.internal_id))
            ],
            "proposals": [p.__dict__ for p in st.all_proposals],
            "questions": [
                {"internal_id": q.internal_id, "slot": q.slot, "family": q.family, "question": q.draft.question}
                for q in sorted(st.questions.values(), key=lambda q: id_key(q.internal_id))
            ],
            "question_stances": [r.__dict__ for r in st.question_stances],
            "item_votes": {k: [v.__dict__ for v in vs] for k, vs in st.item_votes.items()},
            "routed_items": sorted(st.routed_items),
            "match_decisions": st.decisions,
            "extra_matches": [list(x) for x in st.extra],
            "edges": [{"pair": sorted(e, key=id_key), "basis": b} for e, b in st.edges.items()],
            "stances": [r.__dict__ for r in st.stances],
        }
        self.archive.persist_session_file(
            session_dir=st.session_dir,
            relative_path=f"round_{round_number:02d}/state.json",
            text=json.dumps(state, indent=2, default=str) + "\n",
        )
