"""Table-driven tests for the convergence protocol's pure rules."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from bigstuff.artifacts import LoadedArtifact, load_files_artifact, load_inline_artifact
from bigstuff.convergence.anchors import AnchorCheck, check_anchor, find_quote, normalize_quote
from bigstuff.convergence.ballots import (
    Anchor,
    FindingDraft,
    RequiredEntries,
    Round2Ballot,
    completeness_errors,
)
from bigstuff.convergence.families import (
    attribute_turn,
    family_of,
    preflight_errors,
)
from bigstuff.convergence.matching import (
    conflicting_edge,
    family_decision,
    hub_clusters,
    neutral_majority,
    propose_pairs,
    same_heading,
)
from bigstuff.convergence.state import FindingRecord, id_key
from bigstuff.convergence.tiers import (
    TierInput,
    compute_tier,
    counts_for_author_rule,
    effective_severity,
    quorum,
    severity_counts_for_author_rule,
    synthesize_verdict,
)

# ---------------------------------------------------------------- families


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("claude-opus-5-5", "anthropic"),
        ("Claude-Sonnet-5-5", "anthropic"),
        ("opus", "anthropic"),
        ("sonnet-5", "anthropic"),
        ("haiku", "anthropic"),
        ("gpt-6-luna", "openai"),
        ("o3", "openai"),
        ("o4-mini", "openai"),
        ("o1.5", "openai"),
        ("codex-mini", "openai"),
        ("gemini-3-pro", "google"),
        ("openai/claude-lookalike", "openai"),
        ("anthropic/whatever", "anthropic"),
        ("google/x", "google"),
        ("opusx", "unknown"),
        ("ollama-llama", "unknown"),
        ("o", "unknown"),
        ("", "unknown"),
        ("MODEL_PLACEHOLDER_M437", "unknown"),
    ],
)
def test_family_of(model: str, family: str) -> None:
    assert family_of(model) == family


def test_family_extra_mapping_longest_prefix_and_vendor_prefix_wins() -> None:
    extra = {"llama": "meta", "llama-guard": "meta-guard"}
    assert family_of("llama-3", extra) == "meta"
    assert family_of("llama-guard-2", extra) == "meta-guard"
    assert family_of("openai/llama-3", extra) == "openai"


@pytest.mark.parametrize(
    ("runtime", "requested", "reported", "effective", "source"),
    [
        ("claude", "opus", "claude-opus-5-5", "claude-opus-5-5", "runtime-reported"),
        ("codex", "", "gpt-6-luna", "gpt-6-luna", "cli-declared"),
        ("antigravity", "gemini-3-pro", "", "gemini-3-pro", "requested"),
        ("antigravity", "", "", "", "none"),
    ],
)
def test_attribute_turn(runtime, requested, reported, effective, source) -> None:
    att = attribute_turn(runtime=runtime, requested_model=requested, reported_model=reported, schema_enforced=True)
    assert (att.effective_model, att.model_source) == (effective, source)


def test_preflight() -> None:
    ok = [("claude", ""), ("codex", ""), ("antigravity", "gemini-3-pro")]
    assert preflight_errors(ok) == []
    errs = preflight_errors([("claude", ""), ("codex", ""), ("antigravity", "")])
    # Antigravity without a model is refused; claude and codex alone are still two families.
    assert any("antigravity" in e for e in errs) and not any("known" in e for e in errs)
    # Two families run in reduced mode; one family is refused.
    assert preflight_errors([("claude", ""), ("codex", ""), ("antigravity", "claude-sonnet-5-5")]) == []
    assert any("2 known" in e for e in preflight_errors([("claude", ""), ("antigravity", "claude-sonnet-5-5")]))


# ---------------------------------------------------------------- ballot schema


def _anchor(**kw) -> dict:
    base = {"scope": "line", "path": "src/a.py", "start_line": 3, "end_line": 4, "section": "", "quote": "x = compute(y)"}
    base.update(kw)
    return base


def _draft(**kw) -> dict:
    base = {
        "kind": "defect",
        "category": "correctness",
        "severity": "major",
        "claim": "Division by zero when count is 0.",
        "anchor": _anchor(),
        "related_paths": [],
        "evidence": "e",
        "proposal": "p",
    }
    base.update(kw)
    return base


@pytest.mark.parametrize(
    ("anchor", "ok"),
    [
        (_anchor(), True),
        (_anchor(quote=""), False),
        (_anchor(path=""), False),
        (_anchor(start_line=0), False),
        (_anchor(start_line=5, end_line=4), False),
        (_anchor(section="Intro"), False),
        ({"scope": "section", "path": "docs/p.md", "start_line": 0, "end_line": 0, "section": "Protocol", "quote": ""}, True),
        ({"scope": "section", "path": "docs/p.md", "start_line": 1, "end_line": 1, "section": "Protocol", "quote": ""}, False),
        ({"scope": "section", "path": "", "start_line": 0, "end_line": 0, "section": "Protocol", "quote": ""}, False),
        ({"scope": "global", "path": "", "start_line": 0, "end_line": 0, "section": "", "quote": ""}, True),
        ({"scope": "global", "path": "x", "start_line": 0, "end_line": 0, "section": "", "quote": ""}, False),
    ],
)
def test_anchor_scope_rules(anchor: dict, ok: bool) -> None:
    if ok:
        Anchor.model_validate(anchor)
    else:
        with pytest.raises(ValidationError):
            Anchor.model_validate(anchor)


@pytest.mark.parametrize(
    ("claim", "ok"),
    [
        ("Division by zero when count is 0.", True),
        ("Calls f(1) before init.", True),  # one marker-like token is fine
        ("(1) races on write and (2) leaks the handle.", False),
        ("It 1) races and 2) leaks.", False),
        ("two\nlines", False),
        ("x" * 201, False),
    ],
)
def test_claim_rules(claim: str, ok: bool) -> None:
    if ok:
        FindingDraft.model_validate(_draft(claim=claim))
    else:
        with pytest.raises(ValidationError):
            FindingDraft.model_validate(_draft(claim=claim))


@pytest.mark.parametrize("path", ["/etc/passwd", "../x", "a/../../x", "C:/x"])
def test_related_paths_must_be_relative(path: str) -> None:
    with pytest.raises(ValidationError):
        FindingDraft.model_validate(_draft(related_paths=[path]))


def test_related_paths_capped() -> None:
    with pytest.raises(ValidationError):
        FindingDraft.model_validate(_draft(related_paths=[f"f{i}.py" for i in range(11)]))


def test_completeness_errors() -> None:
    ballot = Round2Ballot.model_validate(
        {
            "verdict": "REVISE",
            "scores": {"correctness": 5, "completeness": 5, "simplicity": 5, "maintainability": 5},
            "summary": "s",
            "peer_stances": [{"target_id": "B-1", "stance": "endorse", "severity_opinion": "", "evidence": "e"}],
            "match_decisions": [],
            "extra_matches": [],
            "own_updates": [],
            "late_findings": [],
        }
    )
    req = RequiredEntries(stances=frozenset({"B-1", "C-2"}), pairs=frozenset({"P1"}), own=frozenset({"A-1"}))
    errs = completeness_errors(ballot, req)
    assert len(errs) == 3 and "C-2" in errs[0] and "A-1" in errs[1] and "P1" in errs[2]


# ---------------------------------------------------------------- anchors

SOURCE = """def average(total, count):
    if total is None:
        return None
    return total / count


def other():
    return total / count
"""


@pytest.fixture()
def files_artifact(tmp_path: Path) -> LoadedArtifact:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "src" / "ctx.py").write_text("CONTEXT_VALUE = compute_the_thing()\n", encoding="utf-8")
    (tmp_path / ".bigstuff").mkdir()
    (tmp_path / ".bigstuff" / "x.py").write_text("SECRET_SECRET_SECRET\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\0\1\2" * 10)
    return load_files_artifact(["src/a.py"], tmp_path)


def _line(path: str, start: int, end: int, quote: str) -> Anchor:
    return Anchor(scope="line", path=path, start_line=start, end_line=end, section="", quote=quote)


@pytest.mark.parametrize(
    ("anchor", "status", "lines"),
    [
        (_line("src/a.py", 1, 1, "def average(total, count):"), "verified", (1, 1)),
        (_line("src/a.py", 6, 6, "def average(total, count):"), "verified", (6, 6)),  # within ±5
        (_line("src/a.py", 30, 30, "def average(total, count):"), "relocated", (1, 1)),
        (_line("src/a.py", 30, 30, "return total / count"), "ambiguous", (8, 8)),  # nearest of 4, 8
        (_line("src/a.py", 4, 4, "return total / count"), "verified", (4, 4)),
        (_line("src/a.py", 20, 21, "  1 | def average(total,   count):\n  2 |     if total is None:"), "relocated", (1, 2)),
        (_line("src/a.py", 2, 3, "if total is None:\n    return None"), "verified", (2, 3)),  # dedented
        (_line("src/a.py", 1, 1, "return x"), "too_short", (0, 0)),
        # A short quote that is the whole stated line verifies (`return None`); not elsewhere.
        (_line("src/a.py", 3, 3, "return None"), "verified", (3, 3)),
        (_line("src/a.py", 4, 4, "return None"), "too_short", (0, 0)),
        (_line("src/a.py", 4, 4, "total / count"), "too_short", (0, 0)),  # a fragment, not the line
        (_line("src/a.py", 1, 1, "this text is not in the file"), "not_found", (0, 0)),
        (_line("src/ctx.py", 1, 1, "CONTEXT_VALUE = compute_the_thing()"), "verified", (1, 1)),
        (_line("src/missing.py", 1, 1, "CONTEXT_VALUE = compute_the_thing()"), "not_found", (0, 0)),
        (_line("bin.dat", 1, 1, "some sixteen chars here"), "uncheckable", (0, 0)),
        (_line("/etc/passwd", 1, 1, "root:x:0:0:root:/root"), "out_of_bounds", (0, 0)),
        (_line("../x.py", 1, 1, "aaaaaaaaaaaaaaaaaaaa"), "out_of_bounds", (0, 0)),
        (_line("src/a.py:4", 1, 1, "return total / count"), "out_of_bounds", (0, 0)),
        (_line("<workspace>/src/a.py", 1, 1, "return total / count"), "out_of_bounds", (0, 0)),
        (_line(".bigstuff/x.py", 1, 1, "SECRET_SECRET_SECRET"), "out_of_bounds", (0, 0)),
        (_line("<artifact>", 1, 1, "def average(total, count):"), "out_of_bounds", (0, 0)),
    ],
)
def test_check_anchor(files_artifact: LoadedArtifact, tmp_path: Path, anchor: Anchor, status: str, lines) -> None:
    res = check_anchor(anchor, files_artifact, tmp_path)
    assert res.status == status
    assert (res.start_line, res.end_line) == lines
    assert bool(res.warning) == (status == "out_of_bounds")


def test_anchor_reads_captured_source_not_workspace(files_artifact: LoadedArtifact, tmp_path: Path) -> None:
    (tmp_path / "src" / "a.py").write_text("everything changed after load\n", encoding="utf-8")
    res = check_anchor(_line("src/a.py", 1, 1, "def average(total, count):"), files_artifact, tmp_path)
    assert res.status == "verified" and res.source == "artifact"


def test_symlink_out_of_workspace_is_out_of_bounds(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "s.py").write_text("OUTSIDE_SECRET_VALUE = 1\n", encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.md").write_text("# T\n", encoding="utf-8")
    (ws / "link.py").symlink_to(outside / "s.py")
    art = load_files_artifact(["a.md"], ws)
    res = check_anchor(_line("link.py", 1, 1, "OUTSIDE_SECRET_VALUE = 1"), art, ws)
    assert res.status == "out_of_bounds"


def test_inline_artifact_anchor(tmp_path: Path) -> None:
    art = load_inline_artifact("Step one: migrate the database first.\nStep two: deploy.\n", tmp_path)
    ok = check_anchor(_line("<artifact>", 1, 1, "migrate the database first"), art, tmp_path)
    assert ok.status == "verified"


def test_normalization_strips_quote_not_source() -> None:
    assert normalize_quote("  12 |     x  =  1") == ["    x = 1"]
    assert normalize_quote("+x = 1") == ["+x = 1"]
    # A literal '+' in raw source is real content.
    assert find_quote("+x = 1\n", ["+x = 1"]) == [1]
    assert find_quote("x = 1\n", ["+x = 1"]) == []


# ---------------------------------------------------------------- matching


def _rec(fid: str, *, scope: str = "line", path: str = "src/a.py", lines=(3, 4), status="verified",
         section: str = "", claim: str = "Division by zero when count is zero.", category="correctness",
         family: str = "anthropic", round_raised: int = 1) -> FindingRecord:
    slot = f"Reviewer {fid[0]}"
    if scope == "line":
        a = Anchor(scope="line", path=path, start_line=lines[0], end_line=lines[1], section="", quote="q" * 20)
        check = AnchorCheck(status=status, path=path, source="artifact", start_line=lines[0],
                            end_line=lines[1], matched_start=lines[0], matched_end=lines[1])
    elif scope == "section":
        a = Anchor(scope="section", path=path, start_line=0, end_line=0, section=section, quote="")
        check = AnchorCheck(status="not_applicable", path=path)
    else:
        a = Anchor(scope="global", path="", start_line=0, end_line=0, section="", quote="")
        check = AnchorCheck(status="not_applicable")
    draft = FindingDraft(kind="defect", category=category, severity="major", claim=claim, anchor=a,
                         related_paths=[], evidence="e", proposal="p")
    return FindingRecord(internal_id=fid, slot=slot, family=family, draft=draft, check=check,
                         round_raised=round_raised, severity="major", proposal="p")


def test_propose_pairs_rules() -> None:
    recs = [
        _rec("A-1", lines=(3, 4)),
        _rec("B-1", lines=(4, 6), family="openai"),  # overlaps A-1
        _rec("C-1", lines=(10, 12), family="google"),  # no overlap
        _rec("A-2", lines=(3, 4)),  # same seat as A-1: never paired with it
        # Quote not found, and a different claim: no line pair.
        _rec("C-2", lines=(3, 4), status="not_found", family="google", claim="Variable shadows the builtin."),
        _rec("B-2", lines=(3, 4), path="src/b.py", family="openai"),  # other file
        _rec("C-3", lines=(3, 3), family="google", round_raised=2),  # late: not matched
    ]
    pairs = {(p.left, p.right) for p in propose_pairs(recs)}
    assert pairs == {("A-1", "B-1"), ("A-2", "B-1")}


def _misquoted(fid: str, lines, claim: str, family: str) -> FindingRecord:
    """A line finding whose quote wasn't found: the check carries no lines, as check_anchor's does."""
    r = _rec(fid, lines=lines, claim=claim, family=family)
    r.check = AnchorCheck(status="not_found", path=r.check.path, source="artifact")
    return r


# The RFC 4016 benchmark's missed pair (F8, F9): the same line, the same claim, one quote misquoted.
DOCS_RS_A = ("The guide says docs.rs builds withheld versions when released, but the reference says no "
             "rebuild occurs without a new publish.")
DOCS_RS_B = ("The guide says docs.rs builds withheld versions once they are released, but the reference says "
             "removing `withheld` triggers no docs.rs rebuild.")


def test_a_misquoted_line_anchor_pairs_on_stated_lines_and_shared_wording() -> None:
    from bigstuff.convergence.matching import unverified_line_pair

    a = _misquoted("A-2", (94, 94), DOCS_RS_A, "deepseek")
    c = _rec("C-3", path="src/a.py", lines=(94, 94), claim=DOCS_RS_B)
    assert unverified_line_pair(a, c) and unverified_line_pair(c, a)
    assert {(p.left, p.right, p.basis) for p in propose_pairs([a, c])} == {("A-2", "C-3", "line")}
    # Two lines apart still pairs; further does not.
    assert unverified_line_pair(_misquoted("A-2", (96, 96), DOCS_RS_A, "deepseek"), c)
    assert not unverified_line_pair(_misquoted("A-2", (98, 98), DOCS_RS_A, "deepseek"), c)
    # Different claims on the same line don't pair.
    assert not unverified_line_pair(_misquoted("A-2", (94, 94), "Variable shadows the builtin.", "deepseek"), c)
    # Both misquoted: nothing checks out, so no pair.
    assert not unverified_line_pair(a, _misquoted("C-3", (94, 94), DOCS_RS_B, "anthropic"))
    # A stated range far wider than a quote could cover doesn't pair.
    assert not unverified_line_pair(_misquoted("A-2", (80, 120), DOCS_RS_A, "deepseek"), c)
    # Other statuses (a short quote, a path out of bounds) don't stand in for lines.
    short = _misquoted("A-2", (94, 94), DOCS_RS_A, "deepseek")
    short.check = AnchorCheck(status="too_short", path="src/a.py", source="artifact")
    assert not unverified_line_pair(short, c)
    # Another file: no pair.
    assert not unverified_line_pair(_misquoted("A-2", (94, 94), DOCS_RS_A, "deepseek"),
                                    _rec("C-3", path="src/b.py", lines=(94, 94), claim=DOCS_RS_B))


def test_section_pairs_need_heading_tail_and_claim_overlap() -> None:
    a = _rec("A-1", scope="section", path="docs/p.md", section="Protocol > Round 2", claim="Round two skips seats that failed")
    b = _rec("B-1", scope="section", path="docs/p.md", section="Round 2", claim="Seats that failed are skipped in round two", family="openai")
    c = _rec("C-1", scope="section", path="docs/p.md", section="Round 2", claim="Severity opinions are ignored", family="google")
    d = _rec("C-2", scope="section", path="docs/other.md", section="Round 2", claim="Round two skips seats that failed", family="google")
    pairs = {(p.left, p.right) for p in propose_pairs([a, b, c, d])}
    assert pairs == {("A-1", "B-1")}
    assert same_heading("## Protocol > Round 2", "round 2") and not same_heading("Round 2", "Round 3")
    # `/` and `::` split a path only with spaces around them; a heading can contain them.
    assert not same_heading("Input/Output", "Output") and same_heading("Plan / Output", "Output")
    assert not same_heading("Foo::bar", "bar")


def test_section_pairs_check_both_anchors() -> None:
    from bigstuff.convergence.matching import section_pair

    a = _rec("A-1", scope="section", path="docs/p.md", section="Round 2", claim="Round two skips seats that failed")
    b = _rec("B-1", scope="section", path="docs/p.md", section="Round 2", claim="Round two skips seats that failed",
             family="openai")
    assert section_pair(a, b) and section_pair(b, a)
    b.check = AnchorCheck(status="out_of_bounds", path="docs/p.md")
    assert not section_pair(a, b) and not section_pair(b, a)


def test_same_category_pairs_rank_first() -> None:
    a = _rec("A-1")
    b = _rec("B-1", family="openai", category="security")
    c = _rec("C-1", family="google")
    ps = propose_pairs([a, b, c])
    assert ps[0].same_category and {ps[0].left, ps[0].right} == {"A-1", "C-1"}
    assert [p.pair_id for p in ps] == [f"P{i}" for i in range(1, len(ps) + 1)]


@pytest.mark.parametrize(
    ("seat_decisions", "family"),
    [(["confirm"], "confirm"), (["confirm", "reject"], "reject"), ([], None)],
)
def test_family_decision(seat_decisions, family) -> None:
    assert family_decision(seat_decisions) == family


@pytest.mark.parametrize(
    ("decisions", "merged"),
    [
        ({"google": "confirm"}, True),
        ({"google": "reject"}, False),
        ({"google": "confirm", "meta": "reject"}, False),  # a tie rejects
        ({"google": "confirm", "meta": "confirm", "x": "reject"}, True),
        ({"google": None}, None),
        ({}, None),
    ],
)
def test_neutral_majority(decisions, merged) -> None:
    assert neutral_majority(decisions) == merged


def test_conflicting_edge() -> None:
    assert conflicting_edge("A-1", "B-1", {"google": {"A-1": "endorse", "B-1": "dispute"}})
    assert not conflicting_edge("A-1", "B-1", {"google": {"A-1": "endorse", "B-1": "endorse"}})
    assert not conflicting_edge("A-1", "B-1", {"google": {"A-1": "endorse"}})


@pytest.mark.parametrize(
    ("nodes", "edges", "clusters"),
    [
        (["A-1", "B-1"], [], [["A-1"], ["B-1"]]),
        (["A-1", "B-1"], [("A-1", "B-1")], [["A-1", "B-1"]]),
        # A chain A-1 - B-1 - C-1: B-1 is the hub, both spokes join directly.
        (["A-1", "B-1", "C-1"], [("A-1", "B-1"), ("B-1", "C-1")], [["B-1", "A-1", "C-1"]]),
        # A longer chain: spokes only by a direct edge to the hub; D-1 forms its own cluster.
        (["A-1", "B-1", "C-1", "D-1"], [("A-1", "B-1"), ("B-1", "C-1"), ("C-1", "D-1")], [["B-1", "A-1", "C-1"], ["D-1"]]),
        # Tie on degree: the earliest ID is the hub.
        (["A-2", "A-10", "B-1"], [("A-2", "B-1"), ("A-10", "B-1"), ("A-2", "A-10")], [["A-2", "A-10", "B-1"]]),
    ],
)
def test_hub_clusters(nodes, edges, clusters) -> None:
    assert hub_clusters(nodes, [frozenset(e) for e in edges]) == clusters


def test_id_key_orders_numerically() -> None:
    assert sorted(["A-10", "B-1", "A-2"], key=id_key) == ["A-2", "A-10", "B-1"]


# ---------------------------------------------------------------- tiers

Q3 = quorum(3)


@pytest.mark.parametrize(
    ("inp", "tier", "reason", "disputed_by"),
    [
        # The plan's table, three-family panel.
        (TierInput(frozenset({"anthropic"}), {"openai": "endorse", "google": "dispute"}, Q3), "corroborated", "", ("google",)),
        (TierInput(frozenset({"anthropic"}), {"openai": "dispute"}, Q3), "disputed", "", ("openai",)),
        (TierInput(frozenset({"anthropic"}), {"openai": "dispute", "google": "dispute"}, Q3), "dismissed", "", ("google", "openai")),
        (TierInput(frozenset({"anthropic", "openai"}), {"google": "dispute"}, Q3, cross_family_edge=True, line_cluster=True, anchor_ok=True), "converged", "", ("google",)),
        (TierInput(frozenset({"anthropic", "openai"}), {}, Q3, cross_family_edge=True, line_cluster=True, anchor_ok=False), "single", "unanchored", ()),
        # Other rows.
        (TierInput(frozenset(), {}, Q3, all_withdrawn=True), "withdrawn", "", ()),
        (TierInput(frozenset({"anthropic", "openai"}), {}, Q3, cross_family_edge=True, line_cluster=False), "converged", "", ()),
        (TierInput(frozenset({"anthropic"}), {}, Q3, late=True), "single", "late", ()),
        (TierInput(frozenset({"anthropic"}), {}, Q3, reviewed=False), "single", "unreviewed", ()),
        (TierInput(frozenset({"anthropic"}), {"openai": "cannot_verify"}, Q3), "single", "unverifiable", ()),
        (TierInput(frozenset({"anthropic"}), {}, Q3), "single", "no_response", ()),
        # A late finding a peer endorsed is corroborated: rows above `single` win.
        (TierInput(frozenset({"anthropic"}), {"openai": "endorse"}, Q3, late=True), "corroborated", "", ()),
        # Stances from a family among the raisers don't count.
        (TierInput(frozenset({"anthropic"}), {"anthropic": "dispute"}, Q3), "single", "no_response", ()),
    ],
)
def test_compute_tier(inp: TierInput, tier: str, reason: str, disputed_by) -> None:
    res = compute_tier(inp)
    assert (res.tier, res.single_reason, res.disputed_by) == (tier, reason, disputed_by)


@pytest.mark.parametrize(("n", "q"), [(3, 2), (4, 3), (5, 4), (6, 4), (1, 1)])
def test_quorum(n: int, q: int) -> None:
    assert quorum(n) == q


@pytest.mark.parametrize(
    ("members", "opinions", "expected"),
    [
        (["major"], {}, ("major", False)),
        (["minor", "blocker"], {}, ("blocker", False)),
        (["blocker"], {"openai": "minor"}, ("blocker", False)),  # one family can't downgrade
        (["blocker"], {"openai": "minor", "google": "minor"}, ("minor", True)),
        (["blocker"], {"openai": "minor", "google": "nit"}, ("blocker", False)),
        (["minor"], {"openai": "major", "google": "major"}, ("major", True)),  # works upward
        (["major"], {"openai": "major", "google": "major"}, ("major", False)),
    ],
)
def test_effective_severity(members, opinions, expected) -> None:
    assert effective_severity(members, opinions, Q3) == expected


@pytest.mark.parametrize(
    ("context", "value", "counted"),
    [
        ("finding", "dispute", False),
        ("finding", "cannot_verify", False),
        ("finding", "endorse", True),
        ("match", "reject", False),
        ("match", "confirm", True),
        ("question", "no", False),
        ("question", "yes", True),
        ("verify", "fixed", False),
        ("verify", "not_fixed", True),
        ("verdict", "APPROVE", False),
        ("verdict", "APPROVE_WITH_NITS", False),
        ("verdict", "REVISE", True),
    ],
)
def test_author_rule(context: str, value: str, counted: bool) -> None:
    assert counts_for_author_rule(context, value, is_author_family=True) is counted
    assert counts_for_author_rule(context, value, is_author_family=False) is True


def test_author_rule_severity() -> None:
    assert not severity_counts_for_author_rule("minor", "major", is_author_family=True)
    assert severity_counts_for_author_rule("blocker", "major", is_author_family=True)
    assert severity_counts_for_author_rule("minor", "major", is_author_family=False)


@pytest.mark.parametrize(
    ("verdicts", "accepted", "disputed_high", "expected"),
    [
        ({"a": "APPROVE", "b": "APPROVE", "c": "APPROVE"}, [], False, "APPROVE"),
        ({"a": "APPROVE", "b": "APPROVE", "c": "REVISE"}, [], False, "APPROVE"),
        ({"a": "APPROVE", "b": "APPROVE", "c": "APPROVE"}, ["minor"], False, "APPROVE_WITH_NITS"),
        ({"a": "APPROVE", "b": "APPROVE", "c": "APPROVE"}, ["major"], False, "REVISE"),
        ({"a": "APPROVE", "b": "APPROVE", "c": "APPROVE"}, [], True, "REVISE"),
        ({"a": "REVISE", "b": "REVISE", "c": "APPROVE"}, [], False, "REVISE"),
        ({"a": "REDESIGN", "b": "REDESIGN", "c": "APPROVE"}, [], False, "REDESIGN"),
        ({"a": "REDESIGN", "b": "APPROVE", "c": "APPROVE"}, ["major"], False, "REDESIGN"),
    ],
)
def test_synthesize_verdict(verdicts, accepted, disputed_high, expected) -> None:
    assert synthesize_verdict(verdicts, Q3, accepted_severities=accepted, disputed_high=disputed_high) == expected


@pytest.mark.parametrize(
    ("a", "b", "near"),
    [((4, 4), (4, 4), True), ((2, 2), (4, 4), True), ((4, 6), (8, 9), True), ((1, 1), (4, 4), False), ((0, 0), (1, 1), False)],
)
def test_line_anchors_pair_within_two_lines(a: tuple[int, int], b: tuple[int, int], near: bool) -> None:
    from bigstuff.convergence.matching import _near

    assert _near(a, b) is near and _near(b, a) is near
