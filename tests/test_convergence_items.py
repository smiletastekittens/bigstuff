"""Items to verify (--verify), design questions and the disagreement map."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from bigstuff.artifacts import load_files_artifact
from bigstuff.backends.base import BackendTurnRequest
from bigstuff.backends.mock import MockReviewerBackend
from bigstuff.config import ConsensusConfig
from bigstuff.convergence.ballots import BallotShape, DesignQuestion, ballot_classes
from bigstuff.convergence.engine import ConvergenceEngine
from bigstuff.convergence.items import (
    ItemSpec,
    ItemsError,
    ItemVote,
    build_items_setup,
    latest_votes,
    split_matters,
    tally,
    verify_items,
)
from bigstuff.schemas import to_strict_json_schema

SOURCE = """def average(total, count):
    if total is None:
        return None
    return total / count


def label(name):
    return name.upper()
"""
SCORES = {"correctness": 6, "completeness": 6, "simplicity": 7, "maintainability": 7}
GLOBAL = {"scope": "global", "path": "", "start_line": 0, "end_line": 0, "section": "", "quote": ""}


def _line(quote: str = "return total / count", line: int = 4) -> dict:
    return {"scope": "line", "path": "src/a.py", "start_line": line, "end_line": line, "section": "", "quote": quote}


# ---------------------------------------------------------------- --verify loading
def _prev_report(**over) -> dict:
    anchor = {**_line(), "source": "artifact", "status": "verified"}
    rep = {
        "protocol": "convergence",
        "session_id": "S1",
        "findings": [
            {"id": "F1", "tier": "converged", "severity": "major", "claim": "Division by zero.", "anchor": anchor,
             "evidence": "e", "proposal": "p", "support": {"raised_by": ["anthropic", "openai"]}},
            {"id": "F2", "tier": "single", "severity": "major", "claim": "Single one.", "anchor": anchor},
            {"id": "F3", "tier": "corroborated", "severity": "minor", "claim": "Minor one.", "anchor": anchor},
            {"id": "F4", "tier": "dismissed", "severity": "major", "claim": "Dismissed.", "anchor": anchor},
        ],
    }
    rep.update(over)
    return rep


def test_verify_items_selection_and_numbering() -> None:
    items, nxt, sid = verify_items(_prev_report())
    assert [i.item_id for i in items] == ["F1"] and nxt == 5 and sid == "S1"
    items, _, _ = verify_items(_prev_report(), verify_all=True)
    assert sorted(i.item_id for i in items) == ["F1", "F2", "F3"]


def test_verify_items_carry_unresolved_previous_items() -> None:
    prev = _prev_report(
        findings=[],
        verify={
            "items": [
                {"id": "F7", "claim": "still broken", "severity": "major", "anchor": GLOBAL, "result": "split", "value": ""},
                {"id": "F8", "claim": "fixed", "severity": "major", "anchor": GLOBAL, "result": "agreed", "value": "fixed"},
                {"id": "F9", "claim": "partial", "severity": "major", "anchor": GLOBAL, "result": "converged", "value": "partial"},
            ]
        },
    )
    items, nxt, _ = verify_items(prev)
    assert [i.item_id for i in items] == ["F7", "F9"] and nxt == 10
    assert items[0].origin == "carried" and items[0].detail["history"][-1]["session_id"] == "S1"


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"protocol": "debate"}, "convergence report"),
        ({"findings": [{"id": "F1", "anchor": GLOBAL}, {"id": "F1", "anchor": GLOBAL}]}, "duplicate report IDs"),
        ({"findings": [{"id": "X1", "anchor": GLOBAL}]}, "bad report ID"),
        ({"findings": [{"id": "F1", "anchor": {"scope": "line", "path": "a.py"}}]}, "malformed anchor"),
    ],
)
def test_verify_rejects_invalid_reports(bad: dict, match: str) -> None:
    with pytest.raises(ItemsError, match=match):
        verify_items(_prev_report(**bad))


def test_build_items_setup_flags_budget_and_session_id(tmp_path: Path) -> None:
    with pytest.raises(ItemsError, match="need --verify"):
        build_items_setup(tmp_path, verify_only=True)
    with pytest.raises(ItemsError, match="needs --verify"):
        build_items_setup(tmp_path, declined={"F1": "no"})
    assert build_items_setup(tmp_path) is None
    sdir = tmp_path / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    v = build_items_setup(tmp_path, verify="S1")
    assert v is not None and [i.item_id for i in v.items] == ["F1"]
    with pytest.raises(ItemsError, match="over the cap of 0"):
        build_items_setup(tmp_path, verify="S1", max_items=0)


# ---------------------------------------------------------------- the tally
def _v(seat: str, family: str, value: str, rnd: int = 1, counted: bool = True, seat_counted: bool = True) -> ItemVote:
    return ItemVote(
        seat=seat, family=family, value=value, rationale="r", round_number=rnd, counted=counted, seat_counted=seat_counted
    )


def test_tally_rows() -> None:
    assert tally([_v("A", "x", "fixed"), _v("B", "y", "fixed")], after_round=1).result == "converged"
    assert tally([_v("A", "x", "fixed"), _v("B", "y", "fixed")], after_round=2).result == "agreed"
    r = tally([_v("A", "x", "fixed"), _v("B", "y", "fixed"), _v("C", "z", "not_fixed")], after_round=1)
    assert (r.result, r.reason) == ("split", "dissent")
    # Two seats of one family that disagree make the family `mixed`, a dissent.
    r = tally([_v("A", "x", "fixed"), _v("B", "y", "fixed"), _v("C", "y", "partial")], after_round=1)
    assert (r.result, r.reason, r.family_values["y"]) == ("split", "dissent", "mixed")
    r = tally([_v("A", "x", "fixed"), _v("B", "y", "fixed", counted=False)], after_round=1)
    assert (r.result, r.reason) == ("split", "insufficient_votes")


def test_latest_votes_keep_round1_for_a_failed_seat_and_counted_over_uncounted() -> None:
    votes = [_v("A", "x", "fixed"), _v("B", "y", "partial"), _v("B", "y", "fixed", rnd=2)]
    assert {v.seat: v.value for v in latest_votes(votes)} == {"A": "fixed", "B": "fixed"}
    # A family change: the uncounted seat's round-2 vote doesn't supersede its counted one.
    votes = [_v("B", "y", "partial"), _v("B", "y", "fixed", rnd=2, counted=False, seat_counted=False)]
    assert latest_votes(votes)[0].value == "partial"
    # The author rule excludes the round-2 value, but the seat still counts: it supersedes, so a
    # retracted `not_fixed` doesn't stay locked in.
    votes = [_v("A", "x", "not_fixed"), _v("A", "x", "fixed", rnd=2, counted=False)]
    assert (latest_votes(votes)[0].value, latest_votes(votes)[0].counted) == ("fixed", False)


def test_split_routing_by_severity() -> None:
    split = tally([_v("A", "x", "fixed"), _v("B", "y", "not_fixed")], after_round=1)
    assert not split_matters(ItemSpec("F1", "t", "new_finding", severity="minor"), split)
    assert split_matters(ItemSpec("F1", "t", "new_finding", severity="major"), split)
    agreed = tally([_v("A", "x", "fixed"), _v("B", "y", "fixed")], after_round=1)
    assert not split_matters(ItemSpec("F1", "t", "new_finding", severity="major"), agreed)


# ---------------------------------------------------------------- schemas
def test_recommendation_is_an_option() -> None:
    q = {"question": "Which?", "options": ["a", "b"], "recommendation": "c", "argument": "x", "settle_by": "", "blocking": False, "anchor": GLOBAL}
    with pytest.raises(ValidationError, match="one of options"):
        DesignQuestion.model_validate(q)


def test_only_the_active_mode_is_in_the_schema() -> None:
    r1, r2 = ballot_classes(BallotShape(mode="verify"))
    props = to_strict_json_schema(r1)["properties"]
    assert "verify_assessments" in props and "design_questions" not in props
    assert "item_updates" in to_strict_json_schema(r2)["properties"]
    r1, _ = ballot_classes(BallotShape(mode="verify", findings=False))
    assert "findings" not in to_strict_json_schema(r1)["properties"]


# ---------------------------------------------------------------- end to end
_REQ_RE = re.compile(r"`([^`]+)`")


def _required(prompt: str, key: str) -> list[str]:
    if "## Required entries" not in prompt:
        return []
    m = re.search(rf"- `{key}`[^:]*: (.+)", prompt.split("## Required entries", 1)[1])
    return [x for x in _REQ_RE.findall(m.group(1))] if m and "(none)" not in m.group(1) else []


def _seat(
    name: str,
    model: str,
    *,
    findings: list[dict] | None = None,
    items: list[str] = (),
    assess: Callable[[str, int], str] = lambda item, rnd: "fixed",
    mode: str = "",
    questions: list[dict] | None = None,
    is_open: Callable[[str], str] = lambda qid: "yes",
    match: str = "confirm",
    stance: str = "endorse",
    verdict: str = "REVISE",
) -> MockReviewerBackend:
    field = "verify_assessments" if mode == "verify" else ""

    def respond(req: BackendTurnRequest) -> dict:
        base = {"verdict": verdict, "scores": SCORES, "summary": "s"}
        props = req.json_schema.get("properties", {})
        if req.round_number == 1:
            out = dict(base)
            if "findings" in props:
                out["findings"] = findings or []
            if field:
                out[field] = [
                    {"item_id": i, "value": assess(i, 1), "rationale": "r", "anchor": GLOBAL} for i in items
                ]
            if "design_questions" in props:
                out["design_questions"] = questions or []
            return out
        stances = [
            {"target_id": t, "stance": stance, "severity_opinion": "", "evidence": "e"}
            for t in _required(req.prompt_text, "peer_stances")
        ]
        own = [
            {"finding_id": f, "action": "keep", "updated_severity": "major", "updated_proposal": "", "rationale": "r"}
            for f in _required(req.prompt_text, "own_updates")
        ]
        qst = [
            {"question_id": q, "is_open": is_open(q), "preferred_option": "", "argument": "a"}
            for q in _required(req.prompt_text, "question_stances")
        ]
        out = {**base, "peer_stances": stances, "own_updates": own}
        if "question_stances" in props:
            out["question_stances"] = qst
        if req.round_number == 2:
            out.update(
                match_decisions=[
                    {"pair_id": p, "decision": match, "rationale": "r"} for p in _required(req.prompt_text, "match_decisions")
                ],
                extra_matches=[],
                late_findings=[],
            )
            if "item_updates" in props:
                out["item_updates"] = [
                    {"item_id": i, "value": assess(i, 2), "rationale": "r"} for i in _required(req.prompt_text, "item_updates")
                ]
        return out

    reported = model if name != "antigravity" else ""
    return MockReviewerBackend(name, model_hint=model, responder=respond, reported_model=reported)


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "plan.md").write_text("# Plan\n\n## B-1. Guard the division\nx\n\n## B-2. Validate names\ny\n", encoding="utf-8")
    return tmp_path


def _engine(ws: Path, backends, **kw) -> ConvergenceEngine:
    return ConvergenceEngine(
        workspace_dir=ws, backends=backends, consensus_config=ConsensusConfig(random_seed=7, turn_retries=0), **kw
    )


@pytest.mark.asyncio
async def test_verify_loop_done_and_author_rule(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1")
    ids = [i.item_id for i in setup.items]
    assert setup.items[0].check is None  # re-checked by the engine

    def panel(google_value: str):
        return [
            _seat("claude", "claude-opus-5-5", items=ids, mode="verify", verdict="APPROVE"),
            _seat("codex", "gpt-6-luna", items=ids, mode="verify", verdict="APPROVE"),
            _seat("antigravity", "gemini-3-pro", items=ids, assess=lambda i, r: google_value, mode="verify", verdict="APPROVE"),
        ]

    art = load_files_artifact(["src/a.py"], workspace)
    report = await _engine(workspace, panel("fixed"), items=setup).run_session(art)
    item = report["verify"]["items"][0]
    assert (item["id"], item["result"], item["value"]) == ("F1", "converged", "fixed")
    assert item["anchor"]["status"] == "verified"  # the quote is still there
    assert report["verify"]["status"] == "done" and report["verdict"] == "APPROVE"

    # Under --author-model the author family's `fixed` doesn't count: two families remain.
    setup = build_items_setup(workspace, verify="S1")
    report = await _engine(workspace, panel("not_fixed"), items=setup, author_model="claude-opus-5-5").run_session(art)
    item = report["verify"]["items"][0]
    assert item["excluded_votes"] == [{"family": "anthropic", "value": "fixed", "rationale": "r"}]
    assert (item["result"], item["reason"]) == ("split", "dissent")
    assert report["verify"]["status"] == "not_done" and report["outcome"] == "no_consensus"


@pytest.mark.asyncio
async def test_verify_new_findings_numbered_after_previous_and_raised_again(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1")
    ids = [i.item_id for i in setup.items]
    again = {
        "kind": "defect", "category": "correctness", "severity": "major", "claim": "Still divides by zero.",
        "anchor": _line(), "related_paths": [], "evidence": "e", "proposal": "p",
    }
    other = {**again, "claim": "Label crashes on None.", "anchor": _line("return name.upper()", 8)}
    panel = [
        _seat("claude", "claude-opus-5-5", items=ids, mode="verify", assess=lambda i, r: "not_fixed", findings=[again]),
        _seat("codex", "gpt-6-luna", items=ids, mode="verify", assess=lambda i, r: "not_fixed", findings=[other]),
        _seat("antigravity", "gemini-3-pro", items=ids, mode="verify", assess=lambda i, r: "not_fixed"),
    ]
    report = await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    item = report["verify"]["items"][0]
    assert item["raised_again_by"] == ["anthropic"] and len(item["absorbed_findings"]) == 1
    # The re-raised finding joined the item; the other new finding is numbered after F4.
    assert [f["id"] for f in report["findings"]] == ["F5"]
    assert report["findings"][0]["claim"] == "Label crashes on None."
    assert report["verify"]["status"] == "not_done"


@pytest.mark.asyncio
async def test_verify_only_asks_for_no_findings(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1", verify_only=True)
    seats = [
        _seat("claude", "claude-opus-5-5", items=["F1"], mode="verify"),
        _seat("codex", "gpt-6-luna", items=["F1"], mode="verify"),
        _seat("antigravity", "gemini-3-pro", items=["F1"], mode="verify"),
    ]
    report = await _engine(workspace, seats, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["findings"] == [] and report["rounds_completed"] == 1
    schema = seats[0].received_requests[0].json_schema
    assert "findings" not in schema["properties"]
    assert "Verify only" in seats[0].received_requests[0].prompt_text


def _q(text: str, blocking: bool = False) -> dict:
    return {
        "question": text, "options": ["Keep the flag", "Drop the flag"], "recommendation": "Keep the flag",
        "argument": "because", "settle_by": "the product owner", "blocking": blocking, "anchor": GLOBAL,
    }


@pytest.mark.asyncio
async def test_design_questions_converge_into_the_map(workspace: Path) -> None:
    panel = [
        _seat("claude", "claude-opus-5-5", questions=[_q("Should the legacy debate flag stay after the benchmark?")]),
        _seat("codex", "gpt-6-luna", questions=[_q("Should the debate flag stay after the benchmark passes?", blocking=True)]),
        _seat("antigravity", "gemini-3-pro"),
    ]
    art = load_files_artifact(["plan.md"], workspace)
    report = await _engine(workspace, panel).run_session(art)
    q = report["design_questions"]
    assert len(q) == 1 and q[0]["id"] == "Q1" and q[0]["tier"] == "converged"
    assert q[0]["blocking"] and q[0]["options"] == ["Keep the flag", "Drop the flag"]
    assert q[0]["settle_by"] == ["the product owner", "the product owner"]
    assert [p["family"] for p in q[0]["positions"]] == ["anthropic", "google", "openai"]
    entry = report["decisions_needed"][0]
    assert entry["kind"] == "question" and entry["id"] == "Q1"
    # A converged blocking question counts as a major finding.
    assert report["verdict"] == "REVISE"


@pytest.mark.asyncio
async def test_disputed_blocking_question_needs_a_decision(workspace: Path) -> None:
    panel = [
        _seat("claude", "claude-opus-5-5", questions=[_q("Is the cache shared across workspaces?", blocking=True)], verdict="APPROVE"),
        _seat("codex", "gpt-6-luna", is_open=lambda q: "no", verdict="APPROVE"),
        _seat("antigravity", "gemini-3-pro", is_open=lambda q: "cannot_verify", verdict="APPROVE"),
    ]
    art = load_files_artifact(["src/a.py"], workspace)
    report = await _engine(workspace, panel, design_map=True).run_session(art)
    assert report["rounds_completed"] == 2
    assert report["design_questions"][0]["tier"] == "disputed"
    assert report["outcome"] == "no_consensus"
    md = (Path(report["session_dir"]) / "report.md").read_text()
    assert "## Decisions needed" in md and "[BLOCKING]" in md


@pytest.mark.asyncio
async def test_map_off_and_verdict_split_entry(workspace: Path) -> None:
    panel = [
        _seat("claude", "claude-opus-5-5", verdict="APPROVE"),
        _seat("codex", "gpt-6-luna", verdict="REVISE"),
        _seat("antigravity", "gemini-3-pro", verdict="APPROVE"),
    ]
    art = load_files_artifact(["src/a.py"], workspace)
    report = await _engine(workspace, panel, design_map=False).run_session(art)
    assert "design_questions" in report  # present because the verdict split is a map entry
    assert report["decisions_needed"][-1]["kind"] == "verdict"
    assert "design_questions" not in panel[0].received_requests[0].json_schema["properties"]


def test_cli_rejects_bad_items_and_retired_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from bigstuff.cli import app

    monkeypatch.setenv("BIGSTUFF_CONFIG", str(tmp_path / "none.toml"))
    (tmp_path / "a.md").write_text("# Plan\n", encoding="utf-8")
    runner = CliRunner()
    res = runner.invoke(app, ["review", "a.md", "-w", str(tmp_path), "--verify-only"])
    assert res.exit_code == 2 and "need --verify" in res.output
    # Retired flags: the debate protocol's, and those of the cut code-review features.
    retired = (["--protocol", "debate"], ["--max-rounds", "2"], ["--strict-blockers"], ["--against", "a.md"], ["--round3"])
    for flag in retired:
        assert runner.invoke(app, ["review", "a.md", "-w", str(tmp_path), *flag]).exit_code == 2


@pytest.mark.asyncio
async def test_new_finding_at_a_resolved_item_stays_a_finding_and_item_pairs_show_the_item(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    again = {
        "kind": "defect", "category": "correctness", "severity": "major", "claim": "Still divides by zero.",
        "anchor": _line(), "related_paths": [], "evidence": "e", "proposal": "p",
    }
    # Every family says F1 is fixed, yet one raises a major at the same lines: it must survive.
    setup = build_items_setup(workspace, verify="S1")
    panel = [
        _seat("claude", "claude-opus-5-5", items=["F1"], mode="verify", findings=[again]),
        _seat("codex", "gpt-6-luna", items=["F1"], mode="verify"),
        _seat("antigravity", "gemini-3-pro", items=["F1"], mode="verify"),
    ]
    report = await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    assert [f["claim"] for f in report["findings"]] == ["Still divides by zero."]
    assert report["verify"]["items"][0]["absorbed_findings"] == []
    assert report["verify"]["status"] == "not_done"

    # An unresolved item: the pair's round-2 line shows the item's claim and where it was.
    setup = build_items_setup(workspace, verify="S1")
    panel = [
        _seat("claude", "claude-opus-5-5", items=["F1"], mode="verify", assess=lambda i, r: "not_fixed", findings=[again]),
        _seat("codex", "gpt-6-luna", items=["F1"], mode="verify", assess=lambda i, r: "not_fixed"),
        _seat("antigravity", "gemini-3-pro", items=["F1"], mode="verify", assess=lambda i, r: "not_fixed"),
    ]
    await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    r2 = panel[1].received_requests[1].prompt_text
    assert "earlier item `F1` [MAJOR]: \"Division by zero.\"" in r2 and "where it was:" in r2


@pytest.mark.asyncio
async def test_question_positions_exclude_uncounted_votes_and_bad_anchors_warn(workspace: Path) -> None:
    bad = {**_q("Should the cache be shared across workspaces?"), "anchor": {**GLOBAL, "scope": "section", "path": "../x.md", "section": "S"}}
    panel = [
        _seat("claude", "claude-opus-5-5", is_open=lambda q: "no"),  # author family: "settled" doesn't count
        _seat("codex", "gpt-6-luna", questions=[bad]),
        _seat("antigravity", "gemini-3-pro", is_open=lambda q: "yes"),
    ]
    art = load_files_artifact(["src/a.py"], workspace)
    report = await _engine(workspace, panel, design_map=True, author_model="claude-opus-5-5").run_session(art)
    q = report["design_questions"][0]
    assert [p["family"] for p in q["positions"]] == ["google", "openai"]
    assert any(w.startswith("anchor_out_of_bounds") for w in report["warnings"])


@pytest.mark.asyncio
async def test_question_author_disputing_the_paired_question_drops_the_edge(workspace: Path) -> None:
    panel = [
        _seat("claude", "claude-opus-5-5", questions=[_q("Should the legacy debate flag stay after the benchmark?")], is_open=lambda q: "no"),
        _seat("codex", "gpt-6-luna", questions=[_q("Should the debate flag stay after the benchmark passes?")]),
        _seat("antigravity", "gemini-3-pro"),
    ]
    report = await _engine(workspace, panel, design_map=True).run_session(load_files_artifact(["src/a.py"], workspace))
    assert len(report["design_questions"]) == 2
    assert any(w.startswith("match_conflict") for w in report["warnings"])


@pytest.mark.asyncio
async def test_absorbed_major_raises_a_minor_item_and_round2_fixed_items_absorb_nothing(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    prev = _prev_report()
    prev["findings"][2]["anchor"] = {**_line(), "source": "artifact", "status": "verified"}  # F3, minor
    (sdir / "report.json").write_text(json.dumps(prev), encoding="utf-8")
    again = {
        "kind": "defect", "category": "correctness", "severity": "major", "claim": "Still divides by zero.",
        "anchor": _line(), "related_paths": [], "evidence": "e", "proposal": "p",
    }
    # Split on the minor F3 in round 1 (not routed): the absorbed major raises it to major.
    def split(item: str, rnd: int, value: str) -> str:
        return value if item == "F3" else "not_fixed"

    setup = build_items_setup(workspace, verify="S1", verify_all=True)
    ids = [i.item_id for i in setup.items]
    panel = [
        _seat("claude", "claude-opus-5-5", items=ids, mode="verify", findings=[again], assess=lambda i, r: split(i, r, "not_fixed")),
        _seat("codex", "gpt-6-luna", items=ids, mode="verify", assess=lambda i, r: split(i, r, "partial")),
        _seat("antigravity", "gemini-3-pro", items=ids, mode="verify", assess=lambda i, r: split(i, r, "fixed")),
    ]
    report = await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    absorbed = {i["id"]: i for i in report["verify"]["items"] if i["absorbed_findings"]}
    assert absorbed and all(i["severity"] == "major" for i in absorbed.values())

    # A split item that round 2 settles as fixed absorbs nothing: the finding survives.
    setup = build_items_setup(workspace, verify="S1")
    panel = [
        _seat("claude", "claude-opus-5-5", items=["F1"], mode="verify", findings=[again], assess=lambda i, r: "not_fixed" if r == 1 else "fixed"),
        _seat("codex", "gpt-6-luna", items=["F1"], mode="verify"),
        _seat("antigravity", "gemini-3-pro", items=["F1"], mode="verify"),
    ]
    report = await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    item = report["verify"]["items"][0]
    assert (item["result"], item["value"], item["absorbed_findings"]) == ("agreed", "fixed", [])
    assert [f["claim"] for f in report["findings"]] == ["Still divides by zero."]


# ---------------------------------------------------------------- labels and numbering across runs
def test_labels_are_normalized_made_from_the_claim_when_missing_and_unique() -> None:
    from bigstuff.convergence.ballots import FindingDraft
    from bigstuff.convergence.labels import LabelBook, label_from_text, normalize_label

    assert normalize_label("Skill Duration!") == "skill-duration"
    assert normalize_label("one two three four five") == "one-two-three-four"
    assert len(normalize_label("x" * 30 + " " + "y" * 30)) <= 40
    assert label_from_text("The plan never says how the cache expires.") == "cache-expires"
    book = LabelBook(["cache-expires"])
    assert book.take("Cache expires", "") == "cache-expires-2"
    assert book.take("", "The plan never says how the cache expires.") == "cache-expires-3"
    draft = FindingDraft.model_validate(
        {"kind": "defect", "category": "design", "severity": "major", "claim": "c", "label": "Custom Scheme Redirects",
         "anchor": GLOBAL, "related_paths": [], "evidence": "e", "proposal": "p"}
    )
    assert draft.label == "custom-scheme-redirects"


def _labeled_prev() -> dict:
    prev = _prev_report()
    prev["findings"][0]["label"] = "division-by-zero"
    prev["design_questions"] = [{"id": "Q1", "label": "debate-flag"}, {"id": "Q2", "label": "other"}]
    prev["numbering"] = {"next_finding": 9, "next_question": 3}
    return prev


def test_verify_carries_labels_and_numbering_and_declines_by_label(workspace: Path) -> None:
    items, nxt, _ = verify_items(_labeled_prev())
    assert items[0].label == "division-by-zero" and nxt == 9  # the stored numbering beats the IDs seen
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_labeled_prev()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1", declined={"division-by-zero": "not a real path"})
    assert setup.next_question_number == 3 and setup.next_finding_number == 9
    assert setup.items[0].detail["declined"] == "not a real path"
    with pytest.raises(ItemsError, match="not among the items"):
        build_items_setup(workspace, verify="S1", declined={"no-such-label": "x"})


@pytest.mark.asyncio
async def test_a_verify_run_keeps_labels_and_continues_question_numbers(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_labeled_prev()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1")
    ids = [i.item_id for i in setup.items]
    q = {**_q("Should the legacy debate flag stay after the benchmark?"), "label": "debate-flag"}
    panel = [
        _seat("claude", "claude-opus-5-5", items=ids, mode="verify", questions=[q]),
        _seat("codex", "gpt-6-luna", items=ids, mode="verify", questions=[dict(q)]),
        _seat("antigravity", "gemini-3-pro", items=ids, mode="verify"),
    ]
    report = await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["plan.md"], workspace))
    assert report["verify"]["items"][0]["label"] == "division-by-zero"
    (question,) = report["design_questions"]
    assert question["id"] == "Q3" and question["label"] == "debate-flag"
    assert report["numbering"] == {"next_finding": 9, "next_question": 4}
    entry = next(e for e in report["attention"]["all_items"] if e["id"] == "Q3")
    assert entry["label"] == "debate-flag"
    md = Path(report["report_markdown_path"]).read_text(encoding="utf-8")
    assert "debate-flag (Q3)" in md
