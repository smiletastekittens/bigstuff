"""Attention-first routing: work queue, attention list, verdict."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_convergence_engine import DIV_ZERO, NAMING, VALIDATION, _engine, _finding, _panel, _reviewer, workspace
from test_convergence_items import _line, _prev_report, _seat

from bigstuff.artifacts import load_files_artifact
from bigstuff.backends.base import BackendTurnRequest
from bigstuff.backends.mock import MockReviewerBackend
from bigstuff.config import BigstuffConfig
from bigstuff.convergence.attention import (
    AttentionConfig,
    derive_verdict,
    match_glob,
    project,
    route_finding,
    route_verify_item,
)
from bigstuff.convergence.items import ItemsError, build_items_setup, parse_declined, verify_items
from bigstuff.convergence.matching import section_heading_found

__all__ = ["workspace"]  # the shared fixture

FAMS = ["anthropic", "google", "openai"]
LINE_OK = {"scope": "line", "path": "src/a.py", "start_line": 4, "end_line": 4, "status": "verified"}


def _f(tier: str = "corroborated", severity: str = "major", **sup) -> dict:
    support = {"raised_by": ["google"], "endorsed_by": ["anthropic", "openai"], "disputed_by": [], "cannot_verify": []}
    support.update(sup)
    extra = {k: support.pop(k) for k in ("kind", "depends_on_intent", "anchor") if k in support}
    return {
        "id": "F1",
        "tier": tier,
        "severity": severity,
        "claim": "c",
        "kind": extra.get("kind", "defect"),
        "depends_on_intent": extra.get("depends_on_intent", False),
        "anchor": extra.get("anchor", LINE_OK),
        "support": support,
    }


def _route(f: dict, author: str = "") -> tuple[str, str]:
    return route_finding(f, families=FAMS, author_family=author)


# ---------------------------------------------------------------- the routing table
def test_routing_rows_in_order() -> None:
    assert _route(_f("dismissed")) == ("archive", "")
    assert _route(_f(cannot_verify=["openai"])) == ("attention", "unverifiable")
    assert _route(_f(severity="minor", cannot_verify=["openai"])) == ("archive", "")
    # A converged finding with a dispute goes to the human, not the agent (F1 of the review).
    assert _route(_f("converged", raised_by=["google", "openai"], disputed_by=["anthropic"])) == ("attention", "disputed")
    assert _route(_f(kind="deviation")) == ("attention", "deviation")
    assert _route(_f(depends_on_intent=True)) == ("attention", "decision")
    # Families agree it's real and split only on severity: the agent fixes it either way.
    assert _route(_f(severity_by_family={"google": "major"}, severity_opinions={"openai": "minor"})) == (
        "work",
        "corroborated",
    )
    assert _route(_f("converged", raised_by=["google", "openai"])) == ("work", "converged")
    assert _route(_f()) == ("work", "corroborated")


def test_strict_corroboration_needs_every_counted_peer_and_a_checked_anchor() -> None:
    assert _route(_f(endorsed_by=["openai"])) == ("attention", "unsettled")
    assert _route(_f(endorsed_by=["openai"], severity="minor")) == ("archive", "")
    # Under --author-model the author family isn't a counted peer, so openai alone is unanimous.
    assert _route(_f(endorsed_by=["openai"]), author="anthropic") == ("work", "corroborated")
    unchecked = dict(LINE_OK, status="not_found")
    assert _route(_f(anchor=unchecked)) == ("attention", "unsettled")
    section = {"scope": "section", "path": "p.md", "section": "Plan", "heading_found": True}
    assert _route(_f(anchor=section)) == ("work", "corroborated")
    assert _route(_f(anchor={**section, "heading_found": False})) == ("attention", "unsettled")
    assert _route(_f(anchor={"scope": "global"})) == ("attention", "unsettled")


@pytest.mark.parametrize("reason", ["unanchored", "no_response", "late", "unreviewed"])
def test_high_singles_never_vanish(reason: str) -> None:
    f = _f("single", endorsed_by=[], single_reason=reason)
    assert _route(f) == ("attention", "single")


def test_a_high_single_goes_to_the_human_not_the_agent() -> None:
    # D1: one family's blocker/major, endorsed by no other, is shown to the person as `single`.
    rep = project(_report([_f("single", endorsed_by=[], single_reason="unpaired")]))
    assert rep["work"] == []
    (item,) = rep["attention"]["items"]
    assert (item["reason"], item["blocking"]) == ("single", False)
    assert "Only one family raised this" in item["settle_by"][0]


def test_verify_item_routing() -> None:
    fixed = {"severity": "major", "result": "converged", "value": "fixed", "positions": []}
    assert route_verify_item(fixed) == ("resolved", "")
    harmed = {**fixed, "positions": [{"family": "openai", "value": "fixed", "fix_harm": "harm"}]}
    assert route_verify_item(harmed) == ("attention", "disputed")
    not_fixed = {"severity": "minor", "result": "converged", "value": "not_fixed"}
    assert route_verify_item(not_fixed) == ("work", "not_fixed")
    again = {**not_fixed, "history": [{"session_id": "S1", "result": "agreed", "value": "partial", "reason": ""}]}
    assert route_verify_item(again) == ("attention", "stuck")
    assert route_verify_item({**not_fixed, "escalated": "stuck"}) == ("attention", "stuck")
    assert route_verify_item({**not_fixed, "declined": "the claim is wrong"}) == ("attention", "agent_declined")
    assert route_verify_item({"severity": "major", "result": "split", "value": ""}) == ("attention", "disputed")
    assert route_verify_item({"severity": "minor", "result": "split", "value": ""}) == ("archive", "")


@pytest.mark.parametrize(
    "path,pattern,hit",
    [
        ("db/migrations/0001.sql", "**/migrations/**", True),
        ("migrations/0001.sql", "**/migrations/**", True),
        (".github/workflows/ci.yml", ".github/workflows/**", True),
        ("src/auth/token.py", "**/auth/**", True),
        ("src/author.py", "**/auth/**", False),
        ("bigstuff.toml", "bigstuff.toml", True),
        ("sub/bigstuff.toml", "**/bigstuff.toml", True),
        ("src/a.py", "src/*.py", True),
        ("src/x/a.py", "src/*.py", False),
    ],
)
def test_globs(path: str, pattern: str, hit: bool) -> None:
    assert match_glob(path, pattern) is hit


# ---------------------------------------------------------------- ranking, budget, header
def _report(findings: list[dict], **over) -> dict:
    rep = {
        "panel": {"families": FAMS, "author_model": "", "author_family": ""},
        "findings": findings,
        "artifact": {"source_paths": over.pop("paths", ["src/a.py"])},
    }
    rep.update(over)
    return rep


def _numbered(n: int, **kw) -> dict:
    f = _f(**kw)
    f["id"] = f"F{n}"
    return f


def test_budget_ranking_header_and_stakes_cap() -> None:
    findings = [
        _numbered(1, tier="converged", severity="blocker", raised_by=["google", "openai"]),
        _numbered(2, tier="disputed", disputed_by=["openai"]),
        _numbered(3, tier="single", endorsed_by=[]),
        _numbered(4, depends_on_intent=True, severity="minor"),
        _numbered(5, cannot_verify=["openai"]),
    ]
    paths = ["db/migrations/1.sql", "src/auth/a.py", ".github/workflows/ci.yml", "bigstuff.toml"]
    rules = ("**/migrations/**", "**/auth/**", ".github/workflows/**")
    rep = project(
        _report(findings, paths=paths), config=AttentionConfig(budget=4, stakes_paths=rules), skipped_paths=["big.bin"]
    )
    att = rep["attention"]
    assert [w["id"] for w in rep["work"]] == ["F1"]
    # The blocker the agent will fix is named in the header, outside the budget (F8).
    assert att["header"]["work_high"] == [{"id": "F1", "label": "", "severity": "blocker", "claim": "c"}]
    order = [e["id"] for e in att["all_items"]]
    # Blocking first (disputed, then unverifiable); then by reason: a decision before unsettled.
    assert order[:4] == ["F2", "F5", "F4", "F3"]
    assert [e["id"] for e in att["items"]] == order[:4]
    assert att["more"] == len(order) - 4
    stakes = [e for e in att["all_items"] if e["reason"] == "high_stakes"]
    assert len(stakes) == 4  # bigstuff.toml always counts
    assert sum(e["reason"] == "high_stakes" for e in project(
        _report([], paths=paths), config=AttentionConfig(budget=10, stakes_paths=rules))["attention"]["items"]) == 2  # the cap
    assert any(e["reason"] == "uncovered" and e["paths"] == ["big.bin"] for e in att["all_items"])
    first = att["all_items"][0]
    assert first["rank_key"][0] == 0 and "blocking" in first["rank_why"] and first["settle_by"]
    assert rep["findings"][0]["route"] == {"destination": "work", "reason": "converged"}


def test_derived_verdict() -> None:
    empty = project(_report([]))
    assert derive_verdict(empty, {"google": "REVISE", "openai": "REVISE"}, 2) == "APPROVE"
    assert derive_verdict(empty, {"google": "REDESIGN", "openai": "REDESIGN"}, 2) == "REDESIGN"
    nits = project(_report([_f("converged", severity="minor", raised_by=["google", "openai"])]))
    assert derive_verdict(nits, {}, 2) == "APPROVE_WITH_NITS"
    blocking = project(_report([_f("disputed", disputed_by=["openai"])]))
    assert derive_verdict(blocking, {}, 2) == "REVISE"
    stakes_only = project(_report([], paths=["bigstuff.toml"]))
    assert stakes_only["attention"]["items"] and derive_verdict(stakes_only, {}, 2) == "APPROVE"
    unsettled = project(_report([_f("single", endorsed_by=[])]))
    assert derive_verdict(unsettled, {}, 2) == "APPROVE_WITH_NITS"  # unsettled informs, doesn't block


# ---------------------------------------------------------------- config: the stakes trust boundary
def test_repo_config_may_only_add_stakes_paths(tmp_path: Path) -> None:
    gpath = tmp_path / "global.toml"
    gpath.write_text('[stakes]\npaths = ["src/billing/**"]\n', encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bigstuff.toml").write_text('[stakes]\npaths = ["src/payments/**"]\nbuiltin = false\n', encoding="utf-8")
    cfg = BigstuffConfig.load(ws, global_path=gpath)
    assert cfg.stakes.effective_paths() == ("src/billing/**", "src/payments/**")  # the repo adds, never replaces
    assert any("stakes.builtin" in k for k in cfg.ignored_workspace_keys)


def test_no_built_in_stakes_paths_and_the_old_switch_is_noted(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    gpath = tmp_path / "global.toml"
    gpath.write_text("[stakes]\nbuiltin = false\n", encoding="utf-8")
    cfg = BigstuffConfig.load(ws, global_path=gpath)
    assert cfg.stakes.effective_paths() == ()
    assert any("[stakes] builtin ignored" in n for n in cfg.notes)
    rep = project(_report([], paths=["db/migrations/1.sql", "bigstuff.toml"]))
    assert [e["title"] for e in rep["attention"]["all_items"] if e["reason"] == "high_stakes"] == [
        e["title"] for e in rep["attention"]["all_items"] if "bigstuff.toml" in e["title"]
    ] != []


# ---------------------------------------------------------------- --verify: the work queue, --declined
def test_verify_carries_the_work_queue_at_every_severity() -> None:
    prev = _prev_report(work=[{"id": "F3", "kind": "finding"}])
    items, _, _ = verify_items(prev)
    assert [i.item_id for i in items] == ["F3"]  # the minor in work; not F1, which wasn't queued
    prev = _prev_report(
        findings=[],
        verify={"items": [{"id": "F9", "claim": "x", "severity": "minor", "result": "converged", "value": "not_fixed",
                           "anchor": _line(), "escalated": "stuck", "declined": ""}]},
    )
    items, _, _ = verify_items(prev)
    assert items[0].detail["escalated"] == "stuck"


def test_declined_input(tmp_path: Path) -> None:
    assert parse_declined([{"id": "F1", "reason": "wrong"}]) == {"F1": "wrong"}
    assert parse_declined({"declined": [{"id": "F2", "reason": ""}]}) == {"F2": ""}
    assert parse_declined({"F3": "r"}) == {"F3": "r"}
    with pytest.raises(ItemsError):
        parse_declined([{"id": "B-1", "reason": "x"}])
    sdir = tmp_path / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    setup = build_items_setup(tmp_path, verify="S1", declined={"F1": "the guard already exists upstream"})
    assert setup is not None and setup.items[0].detail["declined"] == "the guard already exists upstream"
    with pytest.raises(ItemsError, match="not among"):
        build_items_setup(tmp_path, verify="S1", declined={"F7": "x"})
    with pytest.raises(ItemsError, match="needs --verify"):
        build_items_setup(tmp_path, declined={"F1": "x"})


def test_section_heading_found() -> None:
    text = "# Plan\n\n## Round 2\nx\n### Stakes ###\n"
    assert section_heading_found("Plan > Round 2", text)
    assert section_heading_found("Stakes", text)
    assert not section_heading_found("Round 3", text)
    # `# comment` lines inside fenced code are not headings; after the fence closes, they are.
    fenced = "## Plan\n```bash\n# Setup\n~~~\n# Still code\n```\n## Rollout\n~~~~\n# Teardown\n~~~~\n"
    assert not section_heading_found("Setup", fenced)
    assert not section_heading_found("Still code", fenced)
    assert not section_heading_found("Teardown", fenced)
    assert section_heading_found("Rollout", fenced)
    assert section_heading_found("Input/Output", "## Input/Output\n")


# ---------------------------------------------------------------- end to end
@pytest.mark.asyncio
async def test_session_routes(workspace: Path) -> None:
    def dispute(claim: str) -> str:
        return "dispute" if claim == DIV_ZERO else "endorse"

    claude = _reviewer("claude", "claude-opus-5-5", [_finding(DIV_ZERO)], reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [], stance=dispute, reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [], stance=dispute)
    art = load_files_artifact(["src/a.py"], workspace)
    report = await _engine(workspace, [claude, codex, agy]).run_session(art)
    assert report["rounds_completed"] == 2
    # Both peers dispute: dismissed, so it goes to the archive.
    assert report["findings"][0]["route"]["destination"] == "archive"

    report = await _engine(workspace, _panel()).run_session(art)
    routes = {f["claim"]: f["route"] for f in report["findings"]}
    assert routes[DIV_ZERO] == {"destination": "work", "reason": "converged"}
    assert routes[VALIDATION]["destination"] == "archive"  # dismissed
    assert routes[NAMING]["destination"] in ("work", "archive")  # a minor never reaches the human
    assert report["work"][0]["claim"] == DIV_ZERO and report["work_remaining"] >= 1
    assert report["verdict"] == "REVISE" and "voted_verdict" in report
    assert "## Needs your attention" in (Path(report["report_markdown_path"]).read_text())


@pytest.mark.asyncio
async def test_intent_flag_and_settle_by_reach_the_human(workspace: Path) -> None:
    intent = {**_finding(DIV_ZERO), "depends_on_intent": True}
    claude = _reviewer("claude", "claude-opus-5-5", [intent], reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [], reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [])
    report = await _engine(workspace, [claude, codex, agy]).run_session(load_files_artifact(["src/a.py"], workspace))
    f = report["findings"][0]
    assert f["depends_on_intent"] and f["route"] == {"destination": "attention", "reason": "decision"}
    item = report["attention"]["items"][0]
    assert item["reason"] == "decision" and item["time_cost"] == "a discussion"


def _with_harm(seat: MockReviewerBackend, harm: str) -> MockReviewerBackend:
    inner = seat._responder

    def respond(req: BackendTurnRequest) -> dict:
        out = inner(req)
        for a in out.get("verify_assessments", []):
            a["fix_harm"] = harm if a["value"] in ("fixed", "partial") else ""
        return out

    return MockReviewerBackend(seat.name, model_hint=seat.model_hint, responder=respond, reported_model=seat._reported_model)


@pytest.mark.asyncio
async def test_fix_check_harm_sends_a_fixed_item_to_the_human(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1")
    ids = [i.item_id for i in setup.items]
    panel = [
        _seat("claude", "claude-opus-5-5", items=ids, mode="verify", verdict="APPROVE"),
        _seat("codex", "gpt-6-luna", items=ids, mode="verify", verdict="APPROVE"),
        _with_harm(_seat("antigravity", "gemini-3-pro", items=ids, mode="verify", verdict="APPROVE"), "harm"),
    ]
    report = await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    item = report["verify"]["items"][0]
    assert item["value"] == "fixed"
    assert {p["family"]: p["fix_harm"] for p in item["positions"]}["google"] == "harm"
    assert item["route"] == {"destination": "attention", "reason": "disputed"}
    assert report["verdict"] == "REVISE"


@pytest.mark.asyncio
async def test_declined_item_goes_to_the_human_not_the_agent(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1", declined={"F1": "count is never 0 here"})
    ids = [i.item_id for i in setup.items]
    panel = [
        _seat(n, m, items=ids, mode="verify", assess=lambda i, r: "not_fixed")
        for n, m in (("claude", "claude-opus-5-5"), ("codex", "gpt-6-luna"), ("antigravity", "gemini-3-pro"))
    ]
    report = await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["work"] == []
    entry = next(e for e in report["attention"]["all_items"] if e["id"] == "F1")
    assert entry["reason"] == "agent_declined" and entry["agent_reason"] == "count is never 0 here"
    assert report["verify"]["items"][0]["declined"] == "count is never 0 here"


# ---------------------------------------------------------------- phase-1 review fixes
def test_deviation_and_intent_need_a_settled_finding() -> None:
    # One reviewer's unreviewed claim doesn't reach the human as a deviation or a decision (F4).
    lone = {"endorsed_by": [], "single_reason": "unpaired"}
    assert _route(_f("single", severity="minor", kind="deviation", **lone)) == ("archive", "")
    assert _route(_f("single", kind="deviation", **lone)) == ("attention", "single")
    assert _route(_f("single", depends_on_intent=True, **lone)) == ("attention", "single")
    assert _route(_f("converged", kind="deviation", raised_by=["google", "openai"])) == ("attention", "deviation")
    rep = project(_report([_f("single", kind="deviation", **lone)]))
    assert not rep["attention"]["items"][0]["blocking"] and derive_verdict(rep, {}, 2) == "APPROVE_WITH_NITS"


def test_a_severity_split_goes_to_the_agent_with_the_split_noted() -> None:
    # The families agree it's real and split only across the blocking line: no decision for a
    # person, so the agent takes it and the work entry says how the families rated it.
    f = _f("converged", raised_by=["anthropic", "google", "openai"], endorsed_by=[],
           severity_by_family={"anthropic": "minor", "google": "major", "openai": "major"})
    assert _route(f) == ("work", "converged")
    rep = project(_report([f]))
    assert not rep["attention"]["all_items"]
    assert rep["work"][0]["severity_split"] == {"anthropic": "minor", "google": "major", "openai": "major"}
    # Under --author-model the author family's lower severity doesn't make a split.
    authored = {**_report([dict(f)]), "panel": {"families": FAMS, "author_model": "m", "author_family": "anthropic"}}
    assert "severity_split" not in project(authored)["work"][0]
    unsplit = project(_report([_f("converged", raised_by=["google", "openai"])]))
    assert "severity_split" not in unsplit["work"][0]


def _harmed_item(severity: str = "minor") -> dict:
    return {"id": "F1", "claim": "x", "severity": severity, "anchor": _line(), "result": "agreed", "value": "fixed",
            "positions": [{"family": "google", "value": "fixed", "fix_harm": "harm"},
                          {"family": "openai", "value": "fixed", "fix_harm": "none"}]}


def test_a_fix_that_did_harm_blocks_and_is_carried() -> None:
    # F3: blocking at any severity; F1/F10: the next --verify carries it.
    rep = project(_report([], verify={"items": [_harmed_item()]}))
    entry = rep["attention"]["items"][0]
    assert entry["reason"] == "disputed" and entry["blocking"]
    assert derive_verdict(rep, {}, 2) == "REVISE"
    items, _, _ = verify_items(_prev_report(findings=[], verify={"items": [_harmed_item()]}))
    assert [i.item_id for i in items] == ["F1"]


@pytest.mark.asyncio
async def test_verify_status_is_not_done_when_a_fix_did_harm(workspace: Path) -> None:
    # F2: verify.status follows the harm flag too.
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1")
    ids = [i.item_id for i in setup.items]
    panel = [
        _seat("claude", "claude-opus-5-5", items=ids, mode="verify", verdict="APPROVE"),
        _seat("codex", "gpt-6-luna", items=ids, mode="verify", verdict="APPROVE"),
        _with_harm(_seat("antigravity", "gemini-3-pro", items=ids, mode="verify", verdict="APPROVE"), "harm"),
    ]
    report = await _engine(workspace, panel, items=setup).run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["verify"]["status"] == "not_done"


def test_archived_split_items_are_not_carried() -> None:
    # F11: a minor split the previous report archived stays archived.
    split = {"id": "F1", "claim": "x", "severity": "minor", "anchor": _line(), "result": "split", "value": "",
             "route": {"destination": "archive", "reason": ""}}
    prev = _prev_report(findings=[], verify={"items": [split]})
    assert verify_items(prev)[0] == []
    assert [i.item_id for i in verify_items(prev, verify_all=True)[0]] == ["F1"]


def test_declining_a_stuck_item_keeps_it_blocking() -> None:
    # F12
    item = {"id": "F1", "claim": "x", "severity": "minor", "result": "agreed", "value": "not_fixed",
            "escalated": "stuck", "declined": "won't fix", "positions": []}
    rep = project(_report([], verify={"items": [item]}))
    entry = rep["attention"]["items"][0]
    assert entry["reason"] == "agent_declined" and entry["blocking"]


def _next_report(prev: dict, value: str) -> dict:
    """The verify section the engine would write for `prev`'s carried items, all voted `value`."""
    items, _, _ = verify_items(prev)
    return {
        "protocol": "convergence",
        "session_id": f"{prev['session_id']}+",
        "panel": {"families": FAMS, "author_model": "", "author_family": ""},
        "findings": [],
        "artifact": {"source_paths": ["src/a.py"]},
        "verify": {"items": [
            {"id": s.item_id, "claim": s.text, "severity": s.severity, "anchor": s.anchor, "result": "agreed",
             "value": value, "positions": [], "history": s.detail["history"],
             "escalated": s.detail.get("escalated", ""), "declined": s.detail.get("declined", "")}
            for s in items
        ]},
    }


def test_stuck_across_real_verify_runs() -> None:
    # F15: report N (work) -> verify_items -> project -> report N+1 (stuck) -> ... never back in work.
    found = _numbered(1, tier="converged", severity="minor", raised_by=["google", "openai"], anchor=_line())
    start = project({**_report([found]),
                     "protocol": "convergence", "session_id": "S1"})
    assert [w["id"] for w in start["work"]] == ["F1"]
    first = project(_next_report(start, "not_fixed"))
    assert [w["id"] for w in first["work"]] == ["F1"]  # the first verify: still the agent's
    second = project(_next_report(first, "partial"))
    assert second["work"] == [] and second["verify"]["items"][0]["escalated"] == "stuck"
    assert second["attention"]["items"][0]["reason"] == "stuck" and second["attention"]["items"][0]["blocking"]
    third = project(_next_report(second, "not_fixed"))
    assert third["work"] == [] and third["verify"]["items"][0]["route"]["reason"] == "stuck"


def test_glob_matching_stays_fast_on_hostile_patterns() -> None:
    # F5: patterns that make a backtracking regex explode.
    import time

    path = "a/" * 60 + "b" * 200
    t = time.perf_counter()
    for pattern in ("**/" * 40 + "x", "*" * 150 + "x", "/".join(["*a*a*a*a*a*"] * 30), "**/*" * 50 + "y"):
        assert match_glob(path, pattern) is False
    assert time.perf_counter() - t < 1.0


@pytest.mark.parametrize(
    "path,pattern,hit",
    [
        ("auth", "**/auth/**", False),  # a trailing /** needs something under the directory
        ("docs/a/b.md", "docs/", True),
        ("src/a.py", "src/**", True),
        ("src/a.py", "**", True),
        ("a/b/c.py", "a/**/c.py", True),
        ("a/c.py", "a/**/c.py", True),
        ("src/x.test.py", "src/*.test.*", True),
        ("src/ab.py", "src/a?.py", True),
        ("src/abc.py", "src/a?.py", False),
    ],
)
def test_glob_edges(path: str, pattern: str, hit: bool) -> None:
    assert match_glob(path, pattern) is hit


def test_repo_stakes_paths_are_bounded(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    many = ", ".join(f'"p{n}/**"' for n in range(60))
    (ws / "bigstuff.toml").write_text(f'[stakes]\npaths = [{many}, "{"x" * 300}"]\n', encoding="utf-8")
    cfg = BigstuffConfig.load(ws, global_path=tmp_path / "none.toml")
    assert len(cfg.stakes.repo_paths) == 50
    assert sum("stakes.paths" in k for k in cfg.ignored_workspace_keys) == 2


def test_markdown_header_counts_archived() -> None:
    from bigstuff.convergence.report import _attention_md

    rep = project(_report([_f("single", severity="minor", endorsed_by=[])]))
    assert "1 archived" in "\n".join(_attention_md(rep))


# ---------------------------------------------------------------- two families: reduced mode
FAMS2 = ["anthropic", "openai"]


def _route2(f: dict, author: str = "") -> tuple[str, str]:
    return route_finding(f, families=FAMS2, author_family=author)


def _f2(tier: str = "corroborated", severity: str = "major", **sup) -> dict:
    sup.setdefault("raised_by", ["openai"])
    sup.setdefault("endorsed_by", ["anthropic"])
    return _f(tier, severity, **sup)


def test_reduced_mode_routing() -> None:
    assert _route2(_f2("converged", raised_by=["anthropic", "openai"], endorsed_by=[])) == ("work", "converged")
    # Corroborated: both families back it, but only one found it. It goes to the human.
    assert _route2(_f2()) == ("attention", "unsettled")
    assert _route2(_f2(severity="minor")) == ("attention", "unsettled")
    assert _route2(_f2("single", severity="minor", endorsed_by=[])) == ("archive", "")
    assert _route2(_f2("single", endorsed_by=[])) == ("attention", "single")
    assert _route2(_f2("disputed", endorsed_by=[], disputed_by=["anthropic"])) == ("attention", "disputed")
    assert _route2(_f2(kind="deviation")) == ("attention", "unsettled")  # only converged is settled


def test_reduced_mode_corroborated_high_blocks() -> None:
    rep = project({**_report([_f2(), {**_f2(severity="minor"), "id": "F2"}]), "panel": {"families": FAMS2}})
    by_id = {e["id"]: e for e in rep["attention"]["all_items"]}
    assert by_id["F1"]["blocking"] and not by_id["F2"]["blocking"]
    assert "two-family" in by_id["F1"]["settle_by"][0]
    assert rep["work"] == [] and derive_verdict(rep, {}, 2) == "REVISE"


def test_item_tally_with_one_independent_family() -> None:
    from bigstuff.convergence.items import ItemVote, tally

    def vote(fam: str, value: str, counted: bool = True) -> ItemVote:
        return ItemVote(seat=fam, family=fam, value=value, rationale="", round_number=1, counted=counted)

    # The author family's `fixed` is excluded, so only openai counts.
    votes = [vote("anthropic", "fixed", counted=False), vote("openai", "fixed")]
    assert tally(votes, after_round=1).result == "split"
    assert (tally(votes, after_round=1, min_families=1).result, tally(votes, after_round=1, min_families=1).value) == (
        "converged", "fixed")
    # The author family's unfavourable `not_fixed` still counts and splits it.
    dissent = [vote("anthropic", "not_fixed"), vote("openai", "fixed")]
    assert tally(dissent, after_round=1, min_families=1).result == "split"


@pytest.mark.asyncio
async def test_two_family_panel_end_to_end(workspace: Path) -> None:
    claude = _reviewer("claude", "claude-opus-5-5", [_finding(DIV_ZERO)], reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [_finding(DIV_ZERO), _finding(VALIDATION, line=2, quote="def f")],
                      reported="gpt-6-luna")
    report = await _engine(workspace, [claude, codex]).run_session(load_files_artifact(["src/a.py"], workspace))
    assert report["panel"]["reduced"] and report["panel"]["families"] == ["anthropic", "openai"]
    by_claim = {f["claim"]: f for f in report["findings"]}
    # Both raised it and each endorsed the other's: the mutual rule merges them.
    assert by_claim[DIV_ZERO]["tier"] == "converged" and by_claim[DIV_ZERO]["support"]["match_basis"] == "anchor+mutual"
    assert [w["id"] for w in report["work"]] == [by_claim[DIV_ZERO]["id"]]


@pytest.mark.asyncio
async def test_two_family_verify_under_author_model_can_finish(workspace: Path) -> None:
    sdir = workspace / ".bigstuff" / "sessions" / "S1"
    sdir.mkdir(parents=True)
    (sdir / "report.json").write_text(json.dumps(_prev_report()), encoding="utf-8")
    setup = build_items_setup(workspace, verify="S1")
    ids = [i.item_id for i in setup.items]
    panel = [
        _seat("claude", "claude-opus-5-5", items=ids, mode="verify", verdict="APPROVE"),
        _seat("codex", "gpt-6-luna", items=ids, mode="verify", verdict="APPROVE"),
    ]
    report = await _engine(workspace, panel, items=setup, author_model="claude-opus-5-5").run_session(
        load_files_artifact(["src/a.py"], workspace))
    item = report["verify"]["items"][0]
    assert (item["result"], item["value"]) == ("converged", "fixed")
    assert report["verify"]["status"] == "done"


# ---------------------------------------------------------------- duplicates that should merge
_QID_RE = __import__("re").compile(r"- \*\*`([A-Z]-Q\d+)`\*\*[^:]*: (.+)")


def _naming(seat: MockReviewerBackend, left: str, right: str) -> MockReviewerBackend:
    """In round 2 the seat names the findings (or questions) with these texts as one issue."""
    from test_convergence_engine import _claims

    inner = seat._responder

    def respond(req: BackendTurnRequest) -> dict:
        out = inner(req)
        if req.round_number == 2:
            texts = {**_claims(req.prompt_text), **{m.group(1): m.group(2).strip() for m in _QID_RE.finditer(req.prompt_text)}}
            by_text = {t: i for i, t in texts.items()}
            if left in by_text and right in by_text:
                out["extra_matches"] = [{"left_id": by_text[left], "right_id": by_text[right], "rationale": "same issue"}]
        return out

    return MockReviewerBackend(seat.name, model_hint=seat.model_hint, responder=respond, reported_model=seat._reported_model)


def _section_finding(claim: str) -> dict:
    f = _finding(claim)
    f["anchor"] = {"scope": "section", "path": "plan.md", "start_line": 0, "end_line": 0,
                   "section": "B-1. Guard the division", "quote": ""}
    return f


@pytest.fixture()
def plan_ws(workspace: Path) -> Path:
    (workspace / "plan.md").write_text("# Plan\n\n## B-1. Guard the division\nx\n", encoding="utf-8")
    return workspace


@pytest.mark.asyncio
async def test_nearby_line_anchors_pair(workspace: Path) -> None:
    # One reviewer points at the guard (line 2), another at the division (line 4): 2 lines apart.
    claude = _reviewer("claude", "claude-opus-5-5", [_finding(DIV_ZERO, line=2, quote="if total is None:")],
                       reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [_finding(DIV_ZERO)], reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [])
    report = await _engine(workspace, [claude, codex, agy]).run_session(load_files_artifact(["src/a.py"], workspace))
    assert len(report["findings"]) == 1 and report["findings"][0]["tier"] == "converged"


@pytest.mark.asyncio
async def test_two_families_merge_section_duplicates(plan_ws: Path) -> None:
    claude = _reviewer("claude", "claude-opus-5-5", [_section_finding("Division by zero when count is zero.")],
                       reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [_section_finding("Division by zero if the count is zero.")],
                      reported="gpt-6-luna")
    art = load_files_artifact(["plan.md"], plan_ws)
    report = await _engine(plan_ws, [claude, codex], design_map=False).run_session(art)
    assert [(f["tier"], f["support"]["match_basis"]) for f in report["findings"]] == [("converged", "anchor+mutual")]


@pytest.mark.asyncio
async def test_two_families_merge_a_pair_both_authors_name(plan_ws: Path) -> None:
    # Worded too differently to be proposed; each author names the pair and endorses the other.
    a, b = "Division by zero when count is zero.", "The guard is missing before the average is computed."
    claude = _naming(_reviewer("claude", "claude-opus-5-5", [_section_finding(a)], reported="claude-opus-5-5"), a, b)
    codex = _naming(_reviewer("codex", "gpt-6-luna", [_section_finding(b)], reported="gpt-6-luna"), b, a)
    art = load_files_artifact(["plan.md"], plan_ws)
    report = await _engine(plan_ws, [claude, codex], design_map=False).run_session(art)
    assert len(report["findings"]) == 1 and report["findings"][0]["tier"] == "converged"
    # Named by one author only: recorded as a proposal, not merged.
    claude = _naming(_reviewer("claude", "claude-opus-5-5", [_section_finding(a)], reported="claude-opus-5-5"), a, b)
    codex = _reviewer("codex", "gpt-6-luna", [_section_finding(b)], reported="gpt-6-luna")
    report = await _engine(plan_ws, [claude, codex], design_map=False).run_session(art)
    assert len(report["findings"]) == 2


@pytest.mark.asyncio
async def test_author_family_as_only_other_family_leaves_the_pair_to_the_authors(plan_ws: Path) -> None:
    # Three families, but the third is the author's: it can't confirm a match, so the two
    # finders decide by the mutual rule (same heading, mutual endorsement).
    claude = _reviewer("claude", "claude-opus-5-5", [_section_finding("Division by zero when count is zero.")],
                       reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [_section_finding("Division by zero if the count is zero.")],
                      reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [], reported="gemini-3-pro")
    art = load_files_artifact(["plan.md"], plan_ws)
    report = await _engine(plan_ws, [claude, codex, agy], design_map=False,
                           author_model="gemini-3-pro").run_session(art)
    assert [(f["tier"], f["support"]["match_basis"]) for f in report["findings"]] == [("converged", "anchor+mutual")]


@pytest.mark.asyncio
async def test_two_families_merge_questions_both_authors_name(plan_ws: Path) -> None:
    from test_convergence_items import _q

    qa, qb = "Is the cache shared across workspaces?", "Should each repository get its own cache?"
    claude = _naming(_seat("claude", "claude-opus-5-5", questions=[_q(qa)]), qa, qb)
    codex = _naming(_seat("codex", "gpt-6-luna", questions=[_q(qb)]), qb, qa)
    art = load_files_artifact(["plan.md"], plan_ws)
    report = await _engine(plan_ws, [claude, codex], design_map=True).run_session(art)
    assert len(report["design_questions"]) == 1


# ---------------------------------------------------------------- verify-run follow-ups (F16-F18)
def test_harm_routes_partial_and_split_items_to_the_human() -> None:
    harm = [{"family": "google", "value": "partial", "fix_harm": "harm"}]
    partial = {"severity": "minor", "result": "agreed", "value": "partial", "positions": harm}
    assert route_verify_item(partial) == ("attention", "disputed")
    split = {"severity": "minor", "result": "split", "value": "", "positions": harm}
    assert route_verify_item(split) == ("attention", "disputed")


def test_severity_split_needs_a_settled_finding() -> None:
    # F17: an unsettled high finding a peer rates minor stays `unsettled`, which doesn't block.
    f = _f(endorsed_by=["openai"], severity_by_family={"google": "major"}, severity_opinions={"openai": "minor"})
    assert _route(f) == ("attention", "unsettled")


def test_author_family_harm_report_counts_unless_two_families_cleared_the_fix() -> None:
    # F18: the author rule drops the author family's `fixed`, not its harm report.
    item = {"id": "F1", "claim": "x", "severity": "minor", "result": "converged", "value": "fixed",
            "positions": [{"family": "google", "value": "fixed", "fix_harm": "unknown"},
                          {"family": "openai", "value": "fixed", "fix_harm": "none"}],
            "harm_by": ["anthropic"], "harm_notes": [{"family": "anthropic", "rationale": "it broke the cache"}]}
    assert route_verify_item(item) == ("attention", "disputed")
    rep = project(_report([], verify={"items": [item]}))
    entry = rep["attention"]["items"][0]
    assert entry["blocking"]
    assert {"family": "anthropic", "position": "the fix did harm (author family): it broke the cache"} in entry["positions"]
    # Two independent families checked the fix and found no harm: their check outweighs it.
    cleared = {**item, "positions": [{**p, "fix_harm": "none"} for p in item["positions"]]}
    assert route_verify_item(cleared) == ("resolved", "")
    # One independent family isn't enough to outweigh it.
    one = {**cleared, "positions": cleared["positions"][:1]}
    assert route_verify_item(one) == ("attention", "disputed")


def test_round2_prompt_invites_question_pairs_and_settle_by() -> None:
    from bigstuff.convergence import prompts

    src = Path(prompts.__file__).read_text(encoding="utf-8")
    assert "list them as a pair in" in src and "`settle_by`" in src and "`depends_on_intent`" in src
    assert "`fix_harm`" in src


@pytest.mark.asyncio
async def test_files_no_reviewer_saw_become_one_uncovered_item(workspace: Path) -> None:
    (workspace / "src" / "logo.bin").write_bytes(b"\x89PNG\0\0binary")
    art = load_files_artifact(["src/a.py", "src/logo.bin"], workspace)
    assert art.skipped == ["src/logo.bin"]
    report = await _engine(workspace, _panel()).run_session(art)
    uncovered = [e for e in report["attention"]["all_items"] if e["reason"] == "uncovered"]
    assert len(uncovered) == 1 and uncovered[0]["paths"] == ["src/logo.bin"]
    assert uncovered[0]["time_cost"] == "a glance" and not uncovered[0]["blocking"]


def test_lean_markdown_shows_each_familys_view_and_only_the_decisions() -> None:
    from bigstuff.convergence.report import render_lean_markdown

    f = _f("converged", depends_on_intent=True, raised_by=["google", "openai"])
    f.update(id="F4", label="skill-duration", claim="One highlight credits a skill with the whole role.",
             members=[{"family": "google", "claim": "Months come from the whole role. Even for one bullet.  Third."},
                      {"family": "openai", "claim": "One highlight credits a skill with the whole role."}])
    q = {"id": "Q2", "label": "message-retention", "question": "How long are messages kept?", "tier": "converged",
         "options": ["1 year", "Until deleted"], "blocking": False,
         "positions": [{"family": "google", "preferred_option": "1 year", "argument": "Limits PII."}]}
    work = _f("converged", severity="minor", raised_by=["google", "openai"])
    work["id"] = "F5"
    rep = project(_report([f, work], design_questions=[q], verdict="REVISE", session_id="S1",
                          artifact={"title": "plan.md", "source_paths": []}))
    md = render_lean_markdown(rep)
    assert "## Decisions for you (2)" in md
    assert "- **skill-duration (F4)** (holds up the plan): One highlight" in md
    assert "  - *google:* Months come from the whole role. Even for one bullet." in md and "Third" not in md
    assert "  - *openai:* raised it." in md  # its view is the item's own text: not printed twice
    assert "  - *google:* prefers `1 year`: Limits PII." in md and "  - Options: 1 year · Until deleted" in md
    assert "The agent's queue: 1 item(s) (1 minor)" in md and "F5" not in md
