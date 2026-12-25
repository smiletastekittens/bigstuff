"""End-to-end convergence sessions with scripted reviewers, plus diff anchors and storage."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from bigstuff.artifacts import load_files_artifact
from bigstuff.backends.base import BackendTurnRequest
from bigstuff.backends.mock import MockReviewerBackend
from bigstuff.config import ConsensusConfig
from bigstuff.convergence.engine import ConvergenceAborted, ConvergenceEngine, PreflightError
from bigstuff.convergence.engine import SessionAbortedError
from bigstuff.storage import SessionArchive

SOURCE = """def average(total, count):
    if total is None:
        return None
    return total / count


def label(name):
    return name.upper()
"""
SCORES = {"correctness": 6, "completeness": 6, "simplicity": 7, "maintainability": 7}
DIV_ZERO = "Division by zero when count is 0."
VALIDATION = "Missing validation of the name argument in label."
NAMING = "Function names could be more descriptive."


def _finding(claim: str, severity: str = "major", *, line: int = 4, quote: str = "return total / count", scope: str = "line") -> dict:
    if scope == "global":
        anchor = {"scope": "global", "path": "", "start_line": 0, "end_line": 0, "section": "", "quote": ""}
    else:
        anchor = {"scope": "line", "path": "src/a.py", "start_line": line, "end_line": line, "section": "", "quote": quote}
    return {
        "kind": "defect",
        "category": "correctness",
        "severity": severity,
        "claim": claim,
        "anchor": anchor,
        "related_paths": [],
        "evidence": "See the quoted line.",
        "proposal": "Guard it.",
    }


_ID_CLAIM_RE = re.compile(r"\*\*`([A-Z]-\d+)`\*\* \[[^\]]*\](?: \*\*\(stance required\)\*\*)?: (.+)")


def _required(prompt: str, key: str) -> list[str]:
    m = re.search(rf"- `{key}`[^:]*: (.+)", prompt.split("## Required entries", 1)[1])
    return re.findall(r"`([A-Z]-\d+|P\d+)`", m.group(1)) if m else []


def _claims(prompt: str) -> dict[str, str]:
    return {m.group(1): m.group(2).strip() for m in _ID_CLAIM_RE.finditer(prompt)}


Policy = Callable[[str], str]


def _reviewer(
    name: str,
    model: str,
    findings: list[dict],
    *,
    stance: Policy = lambda claim: "endorse",
    match: str = "confirm",
    verdict: str = "REVISE",
    reported: str = "",
    fail_rounds: tuple[int, ...] = (),
    own_action: str = "keep",
    omit_stances_first: bool = False,
) -> MockReviewerBackend:
    calls: dict[int, int] = {}

    def respond(req: BackendTurnRequest) -> dict:
        calls[req.round_number] = calls.get(req.round_number, 0) + 1
        if req.round_number in fail_rounds:
            raise RuntimeError("scripted failure")
        base = {"verdict": verdict, "scores": SCORES, "summary": "s"}
        if req.round_number == 1:
            return {**base, "findings": findings}
        claims = _claims(req.prompt_text)
        stances = [
            {"target_id": t, "stance": stance(claims.get(t, "")), "severity_opinion": "", "evidence": "checked"}
            for t in _required(req.prompt_text, "peer_stances")
        ]
        if omit_stances_first and calls[req.round_number] == 1 and "previous answer was rejected" not in req.prompt_text:
            stances = []
        own = [
            {"finding_id": f, "action": own_action, "updated_severity": "major", "updated_proposal": "", "rationale": "r"}
            for f in _required(req.prompt_text, "own_updates")
        ]
        if req.round_number == 2:
            return {
                **base,
                "peer_stances": stances,
                "match_decisions": [
                    {"pair_id": p, "decision": match, "rationale": "same line"}
                    for p in _required(req.prompt_text, "match_decisions")
                    if match
                ],
                "extra_matches": [],
                "own_updates": own,
                "late_findings": [],
            }
        return {**base, "peer_stances": stances, "own_updates": own}

    return MockReviewerBackend(name, model_hint=model, responder=respond, reported_model=reported)


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(SOURCE, encoding="utf-8")
    return tmp_path


def _panel(**over) -> list[MockReviewerBackend]:
    def not_validation(claim: str) -> str:
        return "dispute" if claim == VALIDATION else "endorse"

    claude = over.get("claude") or _reviewer(
        "claude", "claude-opus-5-5", [_finding(DIV_ZERO)], stance=not_validation, reported="claude-opus-5-5"
    )
    codex = over.get("codex") or _reviewer(
        "codex", "gpt-6-luna", [_finding(DIV_ZERO, line=4)], stance=not_validation, reported="gpt-6-luna"
    )
    agy = over.get("agy") or _reviewer(
        "antigravity",
        "gemini-3-pro",
        [
            _finding(VALIDATION, line=8, quote="return name.upper()"),
            _finding(NAMING, "minor", scope="global"),
        ],
    )
    return [claude, codex, agy]


def _engine(ws: Path, backends, **kw) -> ConvergenceEngine:
    # These scripted reviewers return no design questions; tests of the map turn it on.
    kw.setdefault("design_map", False)
    return ConvergenceEngine(
        workspace_dir=ws,
        backends=backends,
        consensus_config=ConsensusConfig(random_seed=7, turn_retries=0),
        **kw,
    )


@pytest.mark.asyncio
async def test_converged_dismissed_and_unreviewed(workspace: Path) -> None:
    art = load_files_artifact(["src/a.py"], workspace)
    report = await _engine(workspace, _panel()).run_session(art)

    by_claim = {f["claim"]: f for f in report["findings"]}
    div = by_claim[DIV_ZERO]
    assert div["tier"] == "converged"
    assert div["support"]["raised_by"] == ["anthropic", "openai"]
    assert div["support"]["endorsed_by"] == ["google"]
    assert div["support"]["match_basis"] == "anchor+peer"
    assert div["anchor"]["status"] == "verified" and len(div["members"]) == 2

    assert by_claim[VALIDATION]["tier"] == "dismissed"
    assert by_claim[VALIDATION]["support"]["disputed_by"] == ["anthropic", "openai"]
    naming = by_claim[NAMING]
    assert (naming["tier"], naming["support"]["single_reason"]) == ("single", "unreviewed")

    assert report["protocol"] == "convergence"
    assert report["outcome"] == "consensus" and report["verdict"] == "REVISE"
    assert report["rounds_completed"] == 2
    assert [f["id"] for f in report["findings"]] == ["F1", "F2", "F3"]
    assert report["panel"] == {
        "families": ["anthropic", "google", "openai"], "quorum": 2, "author_model": "", "author_family": "", "reduced": False
    }
    assert not report["degraded"]

    sdir = Path(report["session_dir"])
    assert (sdir / "report.json").is_file() and (sdir / "report.md").is_file()
    assert json.loads((sdir / "session.json").read_text())["protocol"] == "convergence"
    assert (sdir / "round_02" / "state.json").is_file()
    # Prompts never name a runtime, model or family.
    for prompt in sdir.glob("round_*/ballots/*.prompt.md"):
        text = prompt.read_text().lower()
        for word in ("claude", "codex", "gemini", "antigravity", "anthropic", "openai", "google"):
            assert word not in text, (prompt, word)


@pytest.mark.asyncio
async def test_disputed_high_blocks_consensus(workspace: Path) -> None:
    def dispute_div(claim: str) -> str:
        return "dispute" if claim == DIV_ZERO else "endorse"

    claude = _reviewer("claude", "claude-opus-5-5", [_finding(DIV_ZERO)], reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [], stance=dispute_div, reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [], stance=lambda c: "cannot_verify")
    report = await _engine(workspace, [claude, codex, agy]).run_session(load_files_artifact(["src/a.py"], workspace))
    f = report["findings"][0]
    assert f["tier"] == "disputed"
    assert report["rounds_completed"] == 2
    assert report["outcome"] == "no_consensus"
    assert report["verdict"] == "REVISE"


@pytest.mark.asyncio
async def test_withdrawn_finding_is_audit_only(workspace: Path) -> None:
    claude = _reviewer("claude", "claude-opus-5-5", [_finding(DIV_ZERO)], reported="claude-opus-5-5", own_action="withdraw")
    codex = _reviewer("codex", "gpt-6-luna", [], reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [])
    report = await _engine(workspace, [claude, codex, agy]).run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["findings"] == []
    assert [w["claim"] for w in report["withdrawn"]] == [DIV_ZERO]


@pytest.mark.asyncio
async def test_rejected_match_keeps_findings_apart(workspace: Path) -> None:
    claude = _reviewer("claude", "claude-opus-5-5", [_finding(DIV_ZERO)], reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [_finding(DIV_ZERO)], reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [], match="reject")
    report = await _engine(workspace, [claude, codex, agy]).run_session(load_files_artifact(["src/a.py"], workspace))
    # Not merged; each is endorsed by the other raiser and by google, so each is corroborated.
    assert [f["tier"] for f in report["findings"]] == ["corroborated", "corroborated"]
    assert report["matching"]["confirmed_edges"] == []


@pytest.mark.asyncio
async def test_author_model_discounts_author_family(workspace: Path) -> None:
    # The author family (anthropic) disputes the finding raised against its work: not counted.
    claude = _reviewer("claude", "claude-opus-5-5", [], stance=lambda c: "dispute", verdict="APPROVE", reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [_finding(DIV_ZERO)], reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [], stance=lambda c: "dispute")
    report = await _engine(workspace, [claude, codex, agy], author_model="claude-opus-5-5").run_session(
        load_files_artifact(["src/a.py"], workspace)
    )
    f = report["findings"][0]
    assert f["support"]["disputed_by"] == ["google"]  # anthropic's dispute isn't counted
    assert f["tier"] == "disputed"  # |D| = 1 >= S = 1, but never dismissed
    assert "anthropic" not in report["verdicts_by_family"]  # its APPROVE isn't counted


@pytest.mark.asyncio
async def test_repair_turn_fills_missing_stances(workspace: Path) -> None:
    codex = _reviewer("codex", "gpt-6-luna", [], reported="gpt-6-luna", omit_stances_first=True)
    backends = _panel(codex=codex)
    report = await _engine(workspace, backends).run_session(load_files_artifact(["src/a.py"], workspace))
    sdir = Path(report["session_dir"])
    assert list(sdir.glob("round_02/ballots/*repair*.json"))
    codex_seat = next(s for s in report["seats"] if s["runtime"] == "codex")
    assert any(t.get("repaired") for t in codex_seat["timeline"])


@pytest.mark.asyncio
async def test_family_change_mid_session_is_not_counted(workspace: Path) -> None:
    codex = _reviewer(
        "codex", "gpt-6-luna", [], reported=lambda req: "gpt-6-luna" if req.round_number == 1 else "claude-sonnet-5-5"
    )
    report = await _engine(workspace, _panel(codex=codex)).run_session(load_files_artifact(["src/a.py"], workspace))
    assert any(w.startswith("family_changed") for w in report["warnings"])
    codex_seat = next(s for s in report["seats"] if s["runtime"] == "codex")
    assert codex_seat["uncounted_from_round"] == 2


@pytest.mark.asyncio
async def test_round1_failure_below_two_families_aborts(workspace: Path) -> None:
    agy = _reviewer("antigravity", "gemini-3-pro", [], fail_rounds=(1,))
    codex = _reviewer("codex", "gpt-6-luna", [], fail_rounds=(1,))
    with pytest.raises(ConvergenceAborted) as exc_info:
        await _engine(workspace, _panel(agy=agy, codex=codex)).run_session(load_files_artifact(["src/a.py"], workspace))
    assert isinstance(exc_info.value, SessionAbortedError)
    assert "scripted failure" in str(exc_info.value)  # the abort says why the seat failed
    header = json.loads((exc_info.value.session_dir / "session.json").read_text())
    assert header["status"] == "failed"


@pytest.mark.asyncio
async def test_round2_seat_failure_is_degraded_not_fatal(workspace: Path) -> None:
    agy = _reviewer("antigravity", "gemini-3-pro", [], fail_rounds=(2,))
    report = await _engine(workspace, _panel(agy=agy)).run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["degraded"] is True
    assert any(w.startswith("seat_failed") for w in report["warnings"])


@pytest.mark.asyncio
async def test_round1_failure_down_to_two_families_runs_reduced(workspace: Path) -> None:
    agy = _reviewer("antigravity", "gemini-3-pro", [], fail_rounds=(1,))
    report = await _engine(workspace, _panel(agy=agy)).run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["panel"]["families"] == ["anthropic", "openai"] and report["panel"]["reduced"]
    assert any(w.startswith("two_families") for w in report["warnings"])


def test_preflight_requires_agy_model_and_two_families(workspace: Path) -> None:
    eng = _engine(workspace, _panel(agy=_reviewer("antigravity", "", [])))
    errors = eng.preflight_errors()
    assert any("antigravity" in e for e in errors)
    with pytest.raises(PreflightError):
        import asyncio

        asyncio.run(eng.run_session(load_files_artifact(["src/a.py"], workspace)))
    assert not (workspace / ".bigstuff" / "sessions").exists() or not any((workspace / ".bigstuff" / "sessions").iterdir())
    assert _engine(workspace, _panel(), author_model="mystery-model").preflight_errors()


@pytest.mark.asyncio
async def test_storage_lists_convergence_sessions(workspace: Path) -> None:
    report = await _engine(workspace, _panel()).run_session(load_files_artifact(["src/a.py"], workspace))
    archive = SessionArchive(workspace)
    listed = archive.list_sessions()
    assert listed[0]["verdict"] == "REVISE" and listed[0]["families"] == ["anthropic", "google", "openai"]
    assert listed[0]["work"] == len(report["work"])
    # Sessions from the retired debate protocol are skipped, not misread.
    old = archive.sessions_dir / "20200101-000000-debate0"
    old.mkdir()
    (old / "report.json").write_text(json.dumps({"session_id": "x", "synthesized_verdict": "APPROVE"}))
    assert [s["session_id"] for s in archive.list_sessions()] == [report["session_id"]]
    bundle = archive.load_session_bundle(report["session_id"])
    assert bundle["report"]["protocol"] == "convergence"
    assert [r["snapshot"]["round_number"] for r in bundle["rounds"]] == [1, 2]


def test_doctor_convergence_readiness() -> None:
    from bigstuff.config import BigstuffConfig
    from bigstuff.mcp_server import convergence_readiness

    assert convergence_readiness(BigstuffConfig(), ["claude", "codex", "antigravity"]) == []
    no_model = BigstuffConfig(default_backends=["claude", "codex", "antigravity"])
    assert any("antigravity reports no model" in w for w in convergence_readiness(no_model, ["claude", "codex", "antigravity"]))
    ready = BigstuffConfig(default_reviewers=["claude", "codex", "agy:gemini-4-neon-high"])
    assert convergence_readiness(ready, ["claude", "codex", "antigravity"]) == []
    # A default reviewer that isn't installed is reported; two families remain, which runs.
    two = convergence_readiness(ready, ["claude", "antigravity"])
    assert any("codex" in w for w in two) and not any("known" in w for w in two)
    one = convergence_readiness(ready, ["claude"])
    assert any("2 known" in w for w in one)


class _LeakyBackend(MockReviewerBackend):
    """Raw output that names the runtime and model, as real CLI envelopes do."""

    async def run_turn(self, request):
        from dataclasses import replace as dc_replace

        resp = await super().run_turn(request)
        return dc_replace(resp, raw_output='{"modelUsage": {"claude-opus-5-5": {}}} --- STDERR --- provider: openai')


@pytest.mark.asyncio
async def test_repair_prompt_echoes_ballot_not_raw_output(workspace: Path) -> None:
    calls = {"n": 0}

    def respond(req):
        base = {"verdict": "REVISE", "scores": SCORES, "summary": "s"}
        if req.round_number == 1:
            calls["n"] += 1
            if calls["n"] == 1:
                return {**base, "findings": [{"claim": "bad"}]}  # invalid: repair needed
            return {**base, "findings": []}
        return {**base, "peer_stances": [], "match_decisions": [], "extra_matches": [], "own_updates": [], "late_findings": []}

    leaky = _LeakyBackend("codex", model_hint="gpt-6-luna", responder=respond, reported_model="gpt-6-luna")
    report = await _engine(workspace, _panel(codex=leaky)).run_session(load_files_artifact(["src/a.py"], workspace))
    sdir = Path(report["session_dir"])
    repair_prompts = list(sdir.glob("round_01/ballots/*repair*.prompt.md"))
    assert repair_prompts
    text = repair_prompts[0].read_text()
    assert "previous answer was rejected" in text
    for word in ("modelUsage", "claude-opus", "provider", "openai", "STDERR"):
        assert word not in text


class _FailingRepairBackend(MockReviewerBackend):
    async def run_turn(self, request):
        if "previous answer was rejected" in request.prompt_text:
            raise RuntimeError("repair timed out")
        return await super().run_turn(request)


@pytest.mark.asyncio
async def test_failed_repair_keeps_valid_incomplete_ballot(workspace: Path) -> None:
    inner = _reviewer("codex", "gpt-6-luna", [], reported="gpt-6-luna", omit_stances_first=True)
    codex = _FailingRepairBackend("codex", model_hint="gpt-6-luna", responder=inner._responder, reported_model="gpt-6-luna")
    report = await _engine(workspace, _panel(codex=codex)).run_session(load_files_artifact(["src/a.py"], workspace))
    codex_seat = next(s for s in report["seats"] if s["runtime"] == "codex")
    assert codex_seat["failed_round"] == 0
    assert any(w.startswith("abstentions") for w in report["warnings"])


@pytest.mark.asyncio
async def test_missing_model_report_is_degraded_not_family_change(workspace: Path) -> None:
    codex = _reviewer("codex", "", [], reported=lambda req: "gpt-6-luna" if req.round_number == 1 else "")
    report = await _engine(workspace, _panel(codex=codex)).run_session(load_files_artifact(["src/a.py"], workspace))
    assert not any(w.startswith("family_changed") for w in report["warnings"])
    assert any(w.startswith("attribution_degraded") for w in report["warnings"])
    codex_seat = next(s for s in report["seats"] if s["runtime"] == "codex")
    assert codex_seat["uncounted_from_round"] == 0


@pytest.mark.asyncio
async def test_abstaining_neutral_blocks_mutual_merge(workspace: Path) -> None:
    claude = _reviewer("claude", "claude-opus-5-5", [_finding(DIV_ZERO)], reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [_finding(DIV_ZERO)], reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [], match="")  # gives no match decision
    report = await _engine(workspace, [claude, codex, agy]).run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["matching"]["confirmed_edges"] == []
    assert any(w.startswith("match_undecided") for w in report["warnings"])


@pytest.mark.asyncio
async def test_verdict_quorum_counts_only_counted_families(workspace: Path) -> None:
    # Four families; the author family (anthropic) approves, which doesn't count. Of the three
    # counted families two say REVISE: a 2-of-3 majority, though the panel quorum is 3 of 4.
    claude = _reviewer("claude", "claude-opus-5-5", [], verdict="APPROVE", reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [], verdict="REVISE", reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [], verdict="REVISE")
    meta = _reviewer("claude", "llama-3", [], verdict="APPROVE", reported="llama-3")
    eng = _engine(workspace, [claude, codex, agy, meta], family_map={"llama": "meta"}, author_model="claude-opus-5-5")
    report = await eng.run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["panel"]["quorum"] == 3
    assert set(report["verdicts_by_family"]) == {"google", "meta", "openai"}
    assert report["voted_verdict"] == "REVISE"
    # Attention-first: the verdict is derived from the two lists; with no findings both are
    # empty, so the families' REVISE votes alone don't make it REVISE (only REDESIGN does).
    assert report["verdict"] == "APPROVE"


def test_current_stances_keep_counted_vote_and_opinion() -> None:
    from types import SimpleNamespace

    from bigstuff.convergence.ballots import PeerStance
    from bigstuff.convergence.state import SeatState

    eng = _engine(Path("."), _panel())
    seat = SeatState(slot="Reviewer B", short_code="B", runtime="codex", requested_model="", reviewer_id="codex", family="openai")
    finding = SimpleNamespace(slot="Reviewer A")
    st = SimpleNamespace(stances=[], seats={"Reviewer B": seat}, findings={"A-1": finding})
    eng._record_stances(st, "Reviewer B", [PeerStance(target_id="A-1", stance="dispute", severity_opinion="minor", evidence="e")], 2)
    # Round 3: an empty opinion keeps the earlier one.
    eng._record_stances(st, "Reviewer B", [PeerStance(target_id="A-1", stance="dispute", severity_opinion="", evidence="e")], 3)
    assert eng._current_stances(st)[0].severity_opinion == "minor"
    # A family change from round 3: the counted round-2 stance stays current.
    seat.uncounted_from = 3
    eng._record_stances(st, "Reviewer B", [PeerStance(target_id="A-1", stance="endorse", severity_opinion="", evidence="e")], 3)
    current = eng._current_stances(st)
    assert len(current) == 1 and current[0].round_number == 2 and current[0].stance == "dispute"


@pytest.mark.parametrize(
    ("stderr", "model"),
    [
        ("OpenAI Codex v0.179.0\n--------\nworkdir: /x\nmodel: gpt-6-luna\nprovider: openai\n--------\n", "gpt-6-luna"),
        ("WARNING: a\n- b\nOpenAI Codex v0.179.0\n--------\nmodel: gpt-6-luna\n--------\nmodel: spoof", "gpt-6-luna"),
        # No banner at the start: a spoofed block later in stderr is ignored.
        ("tool output\n" * 30 + "OpenAI Codex v1\n--------\nmodel: claude-opus-5-5\n--------\n", None),
        ("--------\nmodel: claude-opus-5-5\n--------\n", None),
        ("OpenAI Codex v1\n--------\nmodel: bad name; rm\n--------\n", None),
        ("", None),
    ],
)
def test_parse_codex_banner(stderr: str, model) -> None:
    from bigstuff.backends.codex import parse_codex_banner

    assert parse_codex_banner(stderr).get("model") == model
