"""Regression tests for findings from reviewing the convergence protocol."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_convergence_engine import (
    DIV_ZERO,
    SCORES,
    _claims,
    _engine,
    _finding,
    _panel,
    _required,
    _reviewer,
)

from bigstuff.artifacts import load_files_artifact
from bigstuff.backends.base import BackendTurnRequest
from bigstuff.backends.mock import MockReviewerBackend
from bigstuff.convergence.anchors import AnchorCheck, check_anchor, find_quote
from bigstuff.convergence.ballots import Anchor, FindingDraft
from bigstuff.convergence.families import attribute_turn, family_of
from bigstuff.convergence.matching import stated_range


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    from test_convergence_engine import SOURCE

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(SOURCE, encoding="utf-8")
    return tmp_path


def _art(ws: Path):
    return load_files_artifact(["src/a.py"], ws)


def _seat(name: str, model: str, *, reported: str | Callable = "", **kw) -> MockReviewerBackend:
    return _reviewer(name, model, kw.pop("findings", []), reported=reported or (model if name != "antigravity" else ""), **kw)


# ---------------------------------------------------------------- F1, F2, F9: attribution
@pytest.mark.asyncio
async def test_reported_unknown_model_is_a_family_change(workspace: Path) -> None:
    codex = _seat("codex", "gpt-6-luna", reported=lambda r: "gpt-6-luna" if r.round_number == 1 else "deepseek-r1")
    report = await _engine(workspace, _panel(codex=codex)).run_session(_art(workspace))
    seat = next(s for s in report["seats"] if s["runtime"] == "codex")
    assert seat["uncounted_from_round"] == 2
    assert any(w.startswith("family_changed") for w in report["warnings"])


@pytest.mark.asyncio
async def test_uncounted_seat_cannot_withdraw_its_round1_finding(workspace: Path) -> None:
    codex = _seat(
        "codex",
        "gpt-6-luna",
        findings=[_finding(DIV_ZERO)],
        reported=lambda r: "gpt-6-luna" if r.round_number == 1 else "claude-sonnet-5-5",
        own_action="withdraw",
    )
    claude = _seat("claude", "claude-opus-5-5")
    agy = _seat("antigravity", "gemini-3-pro")
    report = await _engine(workspace, [claude, codex, agy]).run_session(_art(workspace))
    assert report["withdrawn"] == []
    assert report["findings"][0]["claim"] == DIV_ZERO


def test_codex_without_model_or_banner_is_presumed_openai() -> None:
    att = attribute_turn(runtime="codex", requested_model="", reported_model="", schema_enforced=True)
    assert (att.family, att.model_source) == ("openai", "presumed")
    att = attribute_turn(runtime="antigravity", requested_model="", reported_model="", schema_enforced=False)
    assert att.family == "unknown"


@pytest.mark.asyncio
async def test_codex_without_banner_still_runs(workspace: Path) -> None:
    codex = _reviewer("codex", "", [], reported="")
    report = await _engine(workspace, _panel(codex=codex)).run_session(_art(workspace))
    seat = next(s for s in report["seats"] if s["runtime"] == "codex")
    assert (seat["family"], seat["model_source"]) == ("openai", "presumed")
    assert any(w.startswith("attribution_degraded") for w in report["warnings"])


def test_family_map_ignores_blank_keys_and_strips_before_sorting() -> None:
    extra = {" ": "meta", "  my": "google", "my-long": "openai"}
    assert family_of("my-long-model", extra) == "openai"
    assert family_of("my-model", extra) == "google"
    assert family_of("claude-opus-5-5", extra) == "anthropic"


# ---------------------------------------------------------------- F3, F12, F14: routing
@pytest.mark.asyncio
async def test_author_upgrade_of_a_minor_raises_its_severity(workspace: Path) -> None:
    claude = _seat("claude", "claude-opus-5-5", findings=[_finding(DIV_ZERO, "minor")], own_action="modify")
    other = _finding("Label crashes on None.", line=8, quote="return name.upper()")  # holds round 2
    codex = _seat("codex", "gpt-6-luna", findings=[other])
    report = await _engine(workspace, [claude, codex, _seat("antigravity", "gemini-3-pro")]).run_session(_art(workspace))
    assert report["rounds_completed"] == 2
    f = next(x for x in report["findings"] if x["claim"] == DIV_ZERO)
    # Raised in round 2, so no peer reviewed it at major: it stays single.
    assert (f["severity"], f["tier"]) == ("major", "single")


@pytest.mark.asyncio
async def test_failed_repair_timeline_says_not_repaired(workspace: Path) -> None:
    from test_convergence_engine import _FailingRepairBackend

    inner = _reviewer("codex", "gpt-6-luna", [], reported="gpt-6-luna", omit_stances_first=True)
    codex = _FailingRepairBackend("codex", model_hint="gpt-6-luna", responder=inner._responder, reported_model="gpt-6-luna")
    report = await _engine(workspace, _panel(codex=codex)).run_session(_art(workspace))
    seat = next(s for s in report["seats"] if s["runtime"] == "codex")
    assert all(not t.get("repaired") for t in seat["timeline"] if t["round"] == 2)


# ---------------------------------------------------------------- F5, F6/F15, F10, F11: anchors
def _anchor(path: str = "src/a.py", quote: str = "return total / count", start: int = 4, end: int = 4) -> Anchor:
    return Anchor(scope="line", path=path, start_line=start, end_line=end, section="", quote=quote)


@pytest.mark.parametrize("path", ["`src/a.py`", "src/a.py:10,12", "src/a.py:10–12", "C:foo.py", '"src/a.py"'])
def test_paths_clean_path_would_rewrite_are_out_of_bounds(workspace: Path, path: str) -> None:
    assert check_anchor(_anchor(path=path), _art(workspace), workspace).status == "out_of_bounds"


def test_multiline_quote_may_start_and_end_partway_through_a_line() -> None:
    src = "x = 1\nresult = compute(alpha,\n                 beta,\n                 gamma)  # trailing\ny = 2\n"
    assert find_quote(src, ["compute(alpha,", "beta,", "gamma)"]) == [2]
    assert find_quote(src, ["compute(alpha,", "gamma)"]) == []  # interior lines still must match
    assert find_quote(src, ["result = compute(alpha,", "                 beta,"]) == [2]


def test_wide_stated_range_uses_the_matched_lines() -> None:
    wide = AnchorCheck(status="verified", path="a", start_line=1, end_line=500, matched_start=40, matched_end=41)
    assert stated_range(wide) == (40, 41)
    close = AnchorCheck(status="verified", path="a", start_line=38, end_line=44, matched_start=40, matched_end=41)
    assert stated_range(close) == (38, 44)


# ---------------------------------------------------------------- F7: one claim
@pytest.mark.parametrize(
    ("claim", "ok"),
    [
        ("Off-by-one between range(0, 1) and range(0, 2).", True),
        ("Swaps arguments in clamp(x, 0) and clamp(y, 1).", True),
        ("(1) the cache leaks and (2) the lock is never released", False),
        ("1) the cache leaks; 2) the lock is never released", False),
    ],
)
def test_list_marker_rule(claim: str, ok: bool) -> None:
    payload = {
        "kind": "defect", "category": "correctness", "severity": "major", "claim": claim,
        "anchor": {"scope": "global", "path": "", "start_line": 0, "end_line": 0, "section": "", "quote": ""},
        "related_paths": [], "evidence": "e", "proposal": "p",
    }
    if ok:
        FindingDraft.model_validate(payload)
    else:
        with pytest.raises(ValidationError, match="several defects"):
            FindingDraft.model_validate(payload)


# ---------------------------------------------------------------- F13: engine paths without tests
def _scripted(
    name: str,
    model: str,
    *,
    findings: list[dict] = (),
    stance_for: Callable[[str, str, int], str] = lambda tid, claim, rnd: "endorse",
    opinion_for: Callable[[str], str] = lambda claim: "",
    extra: Callable[[dict[str, str], list[str]], list[tuple[str, str]]] = lambda claims, own: [],
    own_for: Callable[[str, int], str] = lambda fid, rnd: "keep",
    match: str = "confirm",
) -> MockReviewerBackend:
    def respond(req: BackendTurnRequest) -> dict:
        base = {"verdict": "REVISE", "scores": SCORES, "summary": "s"}
        if req.round_number == 1:
            return {**base, "findings": list(findings)}
        claims = _claims(req.prompt_text)
        targets = set(_required(req.prompt_text, "peer_stances")) | set(claims) - set(_required(req.prompt_text, "own_updates"))
        stances = [
            {"target_id": t, "stance": stance_for(t, claims.get(t, ""), req.round_number),
             "severity_opinion": opinion_for(claims.get(t, "")), "evidence": "e"}
            for t in sorted(targets)
        ]
        own = [
            {"finding_id": f, "action": own_for(f, req.round_number), "updated_severity": "major", "updated_proposal": "", "rationale": "r"}
            for f in _required(req.prompt_text, "own_updates")
        ]
        return {
            **base,
            "peer_stances": stances,
            # match="" leaves the decisions out (an incomplete ballot), not an invalid empty value.
            "match_decisions": [
                {"pair_id": p, "decision": match, "rationale": "r"} for p in _required(req.prompt_text, "match_decisions")
            ] if match else [],
            "extra_matches": [
                {"left_id": a, "right_id": b, "rationale": "r"}
                for a, b in extra(claims, _required(req.prompt_text, "own_updates"))
            ],
            "own_updates": own,
            "late_findings": [],
        }

    return MockReviewerBackend(name, model_hint=model, responder=respond, reported_model=model if name != "antigravity" else "")


ONE = "Division by zero when count is 0."
TWO = "Callers can pass a zero count."


def _ids_by_claim(claims: dict[str, str]) -> dict[str, str]:
    return {c: i for i, c in claims.items()}


@pytest.mark.asyncio
async def test_neutral_extra_match_merges_and_author_extra_is_only_proposed(workspace: Path) -> None:
    # Two findings on different lines: no proposal. The neutral family links them.
    a = _finding(ONE, line=4)
    b = _finding(TWO, line=1, quote="def average(total, count):")

    def link(claims: dict[str, str], own: list[str]) -> list[tuple[str, str]]:
        ids = _ids_by_claim(claims)
        return [(ids[ONE], ids[TWO])] if ONE in ids and TWO in ids else []

    panel = [
        _scripted("claude", "claude-opus-5-5", findings=[a]),
        _scripted("codex", "gpt-6-luna", findings=[b]),
        _scripted("antigravity", "gemini-3-pro", extra=link),
    ]
    report = await _engine(workspace, panel).run_session(_art(workspace))
    assert len(report["findings"]) == 1 and report["findings"][0]["tier"] == "converged"
    assert report["matching"]["proposed_matches"] == []

    # Only an author proposes the link: it is recorded, not merged.
    def author_link(claims: dict[str, str], own: list[str]) -> list[tuple[str, str]]:
        peers = [i for i in claims if i not in own]
        return [(own[0], peers[0])] if own and peers else []

    panel = [
        _scripted("claude", "claude-opus-5-5", findings=[a], extra=author_link),
        _scripted("codex", "gpt-6-luna", findings=[b]),
        _scripted("antigravity", "gemini-3-pro"),
    ]
    report = await _engine(workspace, panel).run_session(_art(workspace))
    assert len(report["findings"]) == 2
    assert len(report["matching"]["proposed_matches"]) == 1


@pytest.mark.asyncio
async def test_author_keep_plus_dispute_of_other_half_drops_the_edge(workspace: Path) -> None:
    same = _finding(ONE)

    def disputes_peer(tid: str, claim: str, rnd: int) -> str:
        return "dispute"

    panel = [
        _scripted("claude", "claude-opus-5-5", findings=[same], stance_for=disputes_peer),
        _scripted("codex", "gpt-6-luna", findings=[{**same, "claim": TWO}]),
        _scripted("antigravity", "gemini-3-pro"),
    ]
    report = await _engine(workspace, panel).run_session(_art(workspace))
    assert report["matching"]["confirmed_edges"] == []
    assert any(w.startswith("match_conflict") for w in report["warnings"])


@pytest.mark.asyncio
async def test_minor_raised_by_quorum_becomes_major(workspace: Path) -> None:
    minor = _finding(ONE, "minor")

    def raise_it(claim: str) -> str:
        return "major" if claim == ONE else ""

    other = _finding("Label crashes on None.", line=8, quote="return name.upper()")  # holds round 2
    panel = [
        _scripted("claude", "claude-opus-5-5", findings=[minor]),
        _scripted("codex", "gpt-6-luna", findings=[other], opinion_for=raise_it),
        _scripted("antigravity", "gemini-3-pro", opinion_for=raise_it),
    ]
    report = await _engine(workspace, panel).run_session(_art(workspace))
    f = next(x for x in report["findings"] if x["claim"] == ONE)
    assert report["rounds_completed"] == 2
    assert (f["severity"], f["severity_overridden"], f["stated_severity"]) == ("major", True, "minor")


@pytest.mark.asyncio
async def test_answer_without_json_gets_one_repair_turn(workspace: Path) -> None:
    from bigstuff.backends.base import NoJSONOutput

    class ProseFirst(MockReviewerBackend):
        async def run_turn(self, request: BackendTurnRequest):
            if request.round_number == 1 and "previous answer was rejected" not in request.prompt_text:
                self.received_requests.append(request)
                try:
                    raise NoJSONOutput("Could not extract valid JSON object from output: waiting for a subagent")
                except NoJSONOutput as inner:
                    raise RuntimeError("Antigravity CLI failed: " + str(inner)) from inner
            return await super().run_turn(request)

    inner = _reviewer("antigravity", "gemini-3-pro", [])
    agy = ProseFirst("antigravity", model_hint="gemini-3-pro", responder=inner._responder)
    report = await _engine(workspace, _panel(agy=agy)).run_session(_art(workspace))
    assert not report["degraded"]
    repair = agy.received_requests[1].prompt_text
    assert "no JSON object" in repair and "waiting for a subagent" not in repair


@pytest.mark.asyncio
async def test_extra_match_on_an_already_proposed_pair_counts_as_a_confirm(workspace: Path) -> None:
    same = _finding(ONE)

    def link(claims: dict[str, str], own: list[str]) -> list[tuple[str, str]]:
        ids = [i for i in claims if i not in own]
        return [(ids[0], ids[1])] if len(ids) == 2 else []

    panel = [
        _scripted("claude", "claude-opus-5-5", findings=[same]),
        _scripted("codex", "gpt-6-luna", findings=[{**same, "claim": TWO}]),
        # No match decision, but an extra on the proposed pair: folded in as a confirm.
        _scripted("antigravity", "gemini-3-pro", match="", extra=link),
    ]
    report = await _engine(workspace, panel).run_session(_art(workspace))
    assert not any(w.startswith("seat_failed") for w in report["warnings"])
    assert len(report["matching"]["confirmed_edges"]) == 1
