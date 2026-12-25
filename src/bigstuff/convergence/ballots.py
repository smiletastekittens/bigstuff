"""Ballot schemas for the convergence protocol: one claim per finding, one anchor per claim.

Two layers: claude and codex constrain decoding to `to_strict_json_schema(...)` of these
models (best effort); Pydantic validation after parsing is authoritative. Round 2 and 3
completeness is a separate check, `completeness_errors`, so a ballot that is valid but
incomplete can be repaired once and then accepted with the missing entries as abstentions.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, create_model, field_validator, model_validator

from bigstuff.schemas import RubricScores, Severity, StrictBallotModel, Verdict

from .labels import normalize_label

Category = Literal[
    "correctness",
    "security",
    "data_loss",
    "concurrency",
    "performance",
    "api_contract",
    "error_handling",
    "testing",
    "maintainability",
    "requirements",
    "design",
    "documentation",
]
SeverityOpinion = Literal["blocker", "major", "minor", "nit", ""]

MAX_CLAIM_CHARS = 200
MAX_TEXT_CHARS = 4000
MAX_QUOTE_CHARS = 2000
MAX_FINDINGS = 30
MAX_LATE_FINDINGS = 5
MAX_RELATED_PATHS = 10
_LABEL_DESCRIPTION = (
    "2 to 4 lowercase words joined by hyphens naming the topic, e.g. 'skill-duration' or "
    "'custom-scheme-redirects': the name a person sees instead of an ID"
)

# `(1) ... (2) ...` or `1) ... 2) ...`: a claim listing several defects. A bare `N)` counts only
# outside parentheses, so `range(0, 1) and range(0, 2)` is one claim.
_LIST_MARKER_RE = re.compile(r"(?:^|(?<=[\s,;:]))(\()?\d{1,2}\)")


def _list_markers(text: str) -> int:
    n = 0
    for m in _LIST_MARKER_RE.finditer(text):
        before = text[: m.start()]
        if m.group(1) or before.count("(") <= before.count(")"):
            n += 1
    return n


class Anchor(StrictBallotModel):
    scope: Literal["line", "section", "global"] = Field(
        description="line: a quoted span of a file; section: a heading of a document; global: the whole artifact"
    )
    path: str = Field(
        max_length=500,
        description="Repository-relative path, or '<artifact>' for pasted input; '' only for global",
    )
    start_line: int = Field(ge=0, description="First line of the quoted span (line scope); 0 otherwise")
    end_line: int = Field(ge=0, description="Last line of the quoted span (line scope); 0 otherwise")
    section: str = Field(max_length=300, description="Heading path for section scope (e.g. 'Protocol > Round 2'); '' otherwise")
    quote: str = Field(
        max_length=MAX_QUOTE_CHARS,
        description="Exact source text the claim is about, copied verbatim (line scope); optional for section; '' for global",
    )

    @model_validator(mode="after")
    def _scope_rules(self) -> Anchor:
        if self.scope == "line":
            if not self.path.strip() or not self.quote.strip():
                raise ValueError("a line anchor needs a path and a quote")
            if not (1 <= self.start_line <= self.end_line):
                raise ValueError("a line anchor needs 1 <= start_line <= end_line")
            if self.section:
                raise ValueError("a line anchor has an empty section")
        elif self.scope == "section":
            if not self.path.strip() or not self.section.strip():
                raise ValueError("a section anchor needs a path and a section")
            if self.start_line or self.end_line:
                raise ValueError("a section anchor has lines 0")
        else:
            if self.path or self.quote or self.section or self.start_line or self.end_line:
                raise ValueError("a global anchor has empty path, quote and section, and lines 0")
        return self


def _check_relative(path: str) -> str:
    p = path.strip().replace("\\", "/")
    if not p or p.startswith("/") or re.match(r"^[A-Za-z]:", p) or ".." in p.split("/"):
        raise ValueError(f"related path {path!r} must be repository-relative without '..'")
    return posixpath.normpath(p)


class FindingDraft(StrictBallotModel):
    kind: Literal["defect", "omission", "deviation"] = Field(
        description="defect: something wrong; omission: something missing; deviation: departs from a stated plan or requirement"
    )
    category: Category
    severity: Severity = Field(description="blocker | major | minor | nit")
    claim: str = Field(
        min_length=1,
        max_length=MAX_CLAIM_CHARS,
        description="One sentence: the single thing that is wrong",
    )
    label: str = Field(default="", max_length=MAX_CLAIM_CHARS, description=_LABEL_DESCRIPTION)
    anchor: Anchor
    related_paths: list[str] = Field(
        max_length=MAX_RELATED_PATHS, description="Other repository-relative paths involved; [] if none"
    )
    evidence: str = Field(min_length=1, max_length=MAX_TEXT_CHARS, description="Why it is wrong, citing the source")
    proposal: str = Field(min_length=1, max_length=MAX_TEXT_CHARS, description="A concrete fix")
    depends_on_intent: bool = Field(
        default=False,
        description="true if whether this is wrong, or how to fix it, depends on behaviour only the owner "
        "can say was intended; false if the source settles it",
    )

    @field_validator("claim")
    @classmethod
    def _one_claim(cls, v: str) -> str:
        if "\n" in v or "\r" in v:
            raise ValueError("claim must be one line")
        if _list_markers(v) >= 2:
            raise ValueError("claim lists several defects; report one defect per finding")
        return v.strip()

    @field_validator("label")
    @classmethod
    def _label(cls, v: str) -> str:
        return normalize_label(v)

    @field_validator("related_paths")
    @classmethod
    def _relative_paths(cls, v: list[str]) -> list[str]:
        return [_check_relative(p) for p in v]


class Round1Ballot(StrictBallotModel):
    """The blind, independent review."""

    verdict: Verdict
    scores: RubricScores
    summary: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    findings: list[FindingDraft] = Field(
        max_length=MAX_FINDINGS, description="One defect per finding; [] if none"
    )


class PeerStance(StrictBallotModel):
    target_id: str = Field(description="The peer finding's ID, e.g. 'B-2'")
    stance: Literal["endorse", "dispute", "cannot_verify"] = Field(
        description="endorse: you checked and it holds; dispute: it is wrong; cannot_verify: the evidence can't settle it"
    )
    severity_opinion: SeverityOpinion = Field(
        description="The severity you think it deserves, or '' to accept the stated one"
    )
    evidence: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    settle_by: str = Field(
        default="",
        max_length=MAX_CLAIM_CHARS,
        description="For dispute or cannot_verify: what would settle it (a check, a person, a test); '' otherwise",
    )


class MatchDecision(StrictBallotModel):
    pair_id: str = Field(description="The proposed pair's ID, e.g. 'P1'")
    decision: Literal["confirm", "reject"] = Field(
        description="confirm: both findings describe the same issue; reject: they don't"
    )
    rationale: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class ExtraMatch(StrictBallotModel):
    left_id: str
    right_id: str
    rationale: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class OwnUpdate(StrictBallotModel):
    finding_id: str = Field(description="Your own finding's ID")
    action: Literal["keep", "modify", "withdraw"]
    updated_severity: Severity = Field(description="The current severity (unchanged unless modifying)")
    updated_proposal: str = Field(max_length=MAX_TEXT_CHARS, description="A revised proposal when modifying, else ''")
    rationale: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class Round2Ballot(StrictBallotModel):
    """Cross-examination: stances, match decisions and updates to your own findings."""

    verdict: Verdict
    scores: RubricScores
    summary: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    peer_stances: list[PeerStance]
    match_decisions: list[MatchDecision]
    extra_matches: list[ExtraMatch] = Field(description="Pairs of findings that describe the same issue but were not proposed; [] if none")
    own_updates: list[OwnUpdate]
    late_findings: list[FindingDraft] = Field(
        max_length=MAX_LATE_FINDINGS, description="New issues only; [] if none"
    )


# ---------------------------------------------------------------- items to verify
VerifyValue = Literal["fixed", "partial", "not_fixed", "obsolete"]
VERIFY_VALUES: tuple[str, ...] = ("fixed", "partial", "not_fixed", "obsolete")
FixHarm = Literal["none", "harm", "unknown", ""]
_FIX_HARM_DESCRIPTION = (
    "For fixed or partial: did the revision made for this item break something the plan needed, "
    "or add a new problem? "
    "none | harm | unknown; '' for not_fixed or obsolete"
)
MAX_QUESTIONS = 10


class VerifyAssessment(StrictBallotModel):
    item_id: str = Field(description="The item's ID, e.g. 'F3'")
    value: VerifyValue = Field(
        description="fixed: addressed, the issue is gone; partial: part of it remains; not_fixed: it remains; "
        "obsolete: the part of the plan it was about was removed, or no longer matters"
    )
    rationale: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    anchor: Anchor
    fix_harm: FixHarm = Field(default="", description=_FIX_HARM_DESCRIPTION)


class VerifyUpdate(StrictBallotModel):
    item_id: str
    value: VerifyValue
    rationale: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    fix_harm: FixHarm = Field(default="", description=_FIX_HARM_DESCRIPTION)


# ---------------------------------------------------------------- design questions (item 7)
class DesignQuestion(StrictBallotModel):
    question: str = Field(min_length=1, max_length=MAX_CLAIM_CHARS, description="One sentence")
    label: str = Field(default="", max_length=MAX_CLAIM_CHARS, description=_LABEL_DESCRIPTION)
    options: list[str] = Field(min_length=2, max_length=5, description="2 to 5 concrete options")
    recommendation: str = Field(max_length=MAX_CLAIM_CHARS, description="One of options, or ''")
    argument: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    settle_by: str = Field(
        max_length=MAX_CLAIM_CHARS, description="What would settle it: a person, an experiment, a measurement"
    )
    blocking: bool = Field(description="True if the work can't proceed until this is decided")
    anchor: Anchor

    @field_validator("question")
    @classmethod
    def _one_line(cls, v: str) -> str:
        if "\n" in v or "\r" in v:
            raise ValueError("question must be one line")
        return v.strip()

    @field_validator("label")
    @classmethod
    def _label(cls, v: str) -> str:
        return normalize_label(v)

    @model_validator(mode="after")
    def _recommendation_is_an_option(self) -> DesignQuestion:
        opts = [o.strip() for o in self.options]
        if any(not o for o in opts):
            raise ValueError("options must be non-empty")
        if self.recommendation.strip() and self.recommendation.strip() not in opts:
            raise ValueError("recommendation must be one of options, or ''")
        return self


class QuestionStance(StrictBallotModel):
    question_id: str = Field(description="The peer question's ID, e.g. 'B-Q1'")
    is_open: Literal["yes", "no", "cannot_verify"] = Field(
        description="yes: it really is undecided and needs a decision; no: the artifact or repository "
        "already settles it; cannot_verify: you can't tell"
    )
    preferred_option: str = Field(max_length=MAX_CLAIM_CHARS, description="One of its options, or ''")
    argument: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


# ---------------------------------------------------------------- ballot shapes
@dataclass(frozen=True)
class BallotShape:
    """What a session's ballots contain: the items mode, design questions, new findings."""

    mode: Literal["", "verify"] = ""
    questions: bool = False
    findings: bool = True  # False under --verify-only

    @property
    def assessment_field(self) -> str:
        return "verify_assessments" if self.mode == "verify" else ""


_BASE_FIELDS = ("verdict", "scores", "summary")


def _make(name: str, base: type[StrictBallotModel], doc: str, **fields: Any) -> type[StrictBallotModel]:
    model = create_model(name, __base__=base, __doc__=doc, **fields)  # type: ignore[call-overload]
    return model


@lru_cache(maxsize=None)
def ballot_classes(shape: BallotShape) -> tuple[type[StrictBallotModel], type[StrictBallotModel]]:
    """(round 1, round 2) ballot classes for a shape. The plain shape returns the
    static classes; only the active mode's lists are in a schema."""
    if shape == BallotShape():
        return Round1Ballot, Round2Ballot
    assess = VerifyAssessment if shape.mode == "verify" else None
    update = VerifyUpdate if shape.mode == "verify" else None
    r1: dict[str, Any] = {}
    if not shape.findings:
        r1_base: type[StrictBallotModel] = _Round1Base
    else:
        r1_base = Round1Ballot
    if assess is not None:
        r1[shape.assessment_field] = (list[assess], Field(description="One assessment per item listed"))
    if shape.questions:
        r1["design_questions"] = (
            list[DesignQuestion],
            Field(max_length=MAX_QUESTIONS, description="Open design questions; [] if none"),
        )
    suffix = f"{shape.mode.capitalize() or 'Plain'}{'Q' if shape.questions else ''}{'' if shape.findings else 'Only'}"
    r1_cls = _make(f"Round1Ballot{suffix}", r1_base, "The blind, independent review.", **r1)
    r2: dict[str, Any] = {}
    if update is not None:
        r2["item_updates"] = (list[update], Field(description="One per item listed for an update; [] if none"))
    if shape.questions:
        r2["question_stances"] = (list[QuestionStance], Field(description="One per peer question; [] if none"))
    r2_cls = _make(f"Round2Ballot{suffix}", Round2Ballot, "Cross-examination.", **r2)
    return r1_cls, r2_cls


class _Round1Base(StrictBallotModel):
    """Round 1 without new findings (--verify-only)."""

    verdict: Verdict
    scores: RubricScores
    summary: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


@dataclass(frozen=True)
class RequiredEntries:
    """IDs one seat must answer in a ballot."""

    stances: frozenset[str] = frozenset()
    pairs: frozenset[str] = frozenset()
    own: frozenset[str] = frozenset()
    optional_stances: frozenset[str] = field(default_factory=frozenset)  # visible, not required
    items: frozenset[str] = frozenset()  # round 1: assessments; round 2: item_updates
    questions: frozenset[str] = frozenset()  # question_stances
    assessment_field: str = ""  # verify_assessments (round 1)


def _given(ballot: Any, attr: str, key: str) -> set[str]:
    return {getattr(x, key) for x in getattr(ballot, attr, None) or []}


def completeness_errors(ballot: Any, required: RequiredEntries) -> list[str]:
    """Missing entries, as messages a repair prompt can show the reviewer."""
    errors: list[str] = []
    checks = [
        ("peer_stances", "target_id", required.stances),
        ("own_updates", "finding_id", required.own),
        ("match_decisions", "pair_id", required.pairs),
        ("question_stances", "question_id", required.questions),
    ]
    if required.items:
        attr = required.assessment_field or "item_updates"
        checks.append((attr, "item_id", required.items))
    for attr, key, want in checks:
        if not want:
            continue
        missing = sorted(want - _given(ballot, attr, key))
        if missing:
            errors.append(f"{attr} is missing: {', '.join(missing)}")
    return errors
