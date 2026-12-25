"""Tests for scripts/loop.py: run with `python3 -m pytest -q` from the repository root."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import loop  # noqa: E402


def report(sid, *, work=(), attention=(), verify_status=None, findings=()):
    r = {
        "protocol": "convergence",
        "session_id": sid,
        "verdict": "REVISE" if work or attention else "APPROVE",
        "panel": {"families": ["anthropic", "openai", "google"], "reduced": False},
        "findings": list(findings),
        "work": [{"id": i, "kind": "finding", "basis": "converged", "severity": s, "claim": f"claim {i}"} for i, s in work],
        "attention": {
            "items": [],
            "all_items": [
                {"id": i, "kind": "finding", "reason": reason, "blocking": b, "severity": "major", "title": f"title {i}",
                 "positions": [], "settle_by": ["ask"]}
                for i, reason, b in attention
            ],
        },
        "warnings": [],
        "report_markdown_path": f"/x/{sid}/report.md",
    }
    if verify_status:
        r["verify"] = {"status": verify_status, "previous_session": "prev", "items": []}
    return r


def run(tmp_path, capsys, rep, plan_text, cap=0):
    plan = tmp_path / "plan.md"
    plan.write_text(plan_text)
    rp = tmp_path / f"{rep['session_id']}.json"
    rp.write_text(json.dumps(rep))
    args = ["record", "--dir", str(tmp_path / "loop"), "--report", str(rp), "--plan", str(plan)]
    if cap:
        args += ["--cap", str(cap)]
    assert loop.main(args) == 0
    return capsys.readouterr().out.strip().splitlines()[-1]


def ready(tmp_path, capsys):
    code = loop.main(["ready", "--dir", str(tmp_path / "loop"), "--plan", str(tmp_path / "plan.md")])
    return code, capsys.readouterr().out.strip()


def test_a_clean_first_review_stops_done(tmp_path, capsys):
    assert run(tmp_path, capsys, report("s1"), "v1") == "STOP: done"


def test_minor_work_alone_does_not_hold_the_loop_open(tmp_path, capsys):
    assert run(tmp_path, capsys, report("s1", work=[("F1", "minor")]), "v1") == "STOP: done"


def test_major_work_continues_then_verify_done_stops(tmp_path, capsys):
    assert run(tmp_path, capsys, report("s1", work=[("F1", "major")]), "v1").startswith("CONTINUE")
    assert ready(tmp_path, capsys)[0] == 1  # plan unchanged
    (tmp_path / "plan.md").write_text("v2")
    assert ready(tmp_path, capsys)[0] == 0
    assert run(tmp_path, capsys, report("s2", verify_status="done"), "v2") == "STOP: done"
    code, out = ready(tmp_path, capsys)
    assert code == 1 and out.startswith("STOPPED")


def test_verify_not_done_holds_the_loop_open(tmp_path, capsys):
    run(tmp_path, capsys, report("s1", work=[("F1", "major")]), "v1")
    assert run(tmp_path, capsys, report("s2", verify_status="not_done"), "v2").startswith("CONTINUE")


def test_open_attention_holds_the_loop_open(tmp_path, capsys):
    out = run(tmp_path, capsys, report("s1", attention=[("F2", "single", False)]), "v1")
    assert out.startswith("CONTINUE")


def test_the_same_open_items_twice_stops_stalled(tmp_path, capsys):
    rep = dict(work=[("F1", "major")], attention=[("F2", "disputed", True)])
    run(tmp_path, capsys, report("s1", **rep), "v1")
    assert run(tmp_path, capsys, report("s2", verify_status="not_done", **rep), "v2") == "STOP: stalled"


def test_the_cap_stops_the_loop(tmp_path, capsys):
    for n in (1, 2):
        out = run(tmp_path, capsys, report(f"s{n}", work=[(f"F{n}", "major")]), f"v{n}", cap=2 if n == 1 else 0)
    assert out == "STOP: cap"


def test_file_level_entries_count_once(tmp_path, capsys):
    run(tmp_path, capsys, report("s1", work=[("F1", "major")], attention=[("U1", "uncovered", False)]), "v1")
    out = run(tmp_path, capsys, report("s2", verify_status="done", attention=[("U1", "uncovered", False)]), "v2")
    assert out == "STOP: done"


def test_a_session_is_recorded_once(tmp_path, capsys):
    run(tmp_path, capsys, report("s1", work=[("F1", "major")]), "v1")
    rp = tmp_path / "s1.json"
    assert loop.main(["record", "--dir", str(tmp_path / "loop"), "--report", str(rp), "--plan", str(tmp_path / "plan.md")]) == 2


def test_summary_joins_finding_evidence_into_attention(tmp_path, capsys):
    rep = report("s1", attention=[("F2", "single", False)],
                 findings=[{"id": "F2", "evidence": "the quote", "proposal": "do this"}])
    text = loop.summarize(rep)
    assert "evidence: the quote" in text and "proposal: do this" in text
    assert "F2 [doesn't hold it up, single, major] title F2" in text


def test_summary_names_items_by_label_and_shows_family_views():
    rep = report("s1", work=[("F1", "major")], attention=[("Q2", "decision", True)])
    rep["work"][0].update(label="token-expiry", severity_split={"openai": "major", "google": "minor"})
    rep["attention"]["all_items"][0].update(
        label="message-retention", views=[{"family": "openai", "view": "Expire after a year."}],
        positions=[{"family": "openai", "position": "open yes"}])
    text = loop.summarize(rep)
    assert "- token-expiry (F1) [major, converged]" in text and "families split on severity" in text
    assert "- message-retention (Q2) [holds up the plan, decision, major]" in text
    assert "  openai: Expire after a year." in text and "open yes" not in text  # views replace positions


def test_style_is_kept_and_history_lists_every_round(tmp_path, capsys):
    plan = tmp_path / "plan.md"
    plan.write_text("v1")
    d = tmp_path / "loop"
    d.mkdir()
    for n, rep in ((1, report("s1", work=[("F1", "major")])), (2, report("s2", attention=[("F5", "stuck", True)]))):
        if rep["work"]:
            rep["work"][0]["label"] = "alias-matches"
        (d / f"round-{n}.json").write_text(json.dumps(rep))
        if n == 2:
            plan.write_text("v2")
        args = ["record", "--dir", str(d), "--report", str(d / f"round-{n}.json"), "--plan", str(plan)]
        assert loop.main(args + (["--style", "lean"] if n == 1 else [])) == 0
        assert "STYLE: lean" in capsys.readouterr().out
    assert loop.main(["history", "--dir", str(d)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("round 1 · agent · alias-matches (F1)")
    assert lines[1].startswith("round 2 · person (stuck) · F5")
