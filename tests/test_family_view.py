"""One family's view of a finished session (`bigstuff sessions show <id> --family <name>`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_convergence_engine import DIV_ZERO, NAMING, VALIDATION, _engine, _finding, _panel, _reviewer, workspace
from typer.testing import CliRunner

from bigstuff.artifacts import load_files_artifact
from bigstuff.cli import app
from bigstuff.convergence.family_view import FamilyViewError, build_family_view, render_family_markdown

__all__ = ["workspace"]  # the shared fixture


async def _session(ws: Path, backends, **kw) -> Path:
    report = await _engine(ws, backends, **kw).run_session(load_files_artifact(["src/a.py"], ws))
    return Path(report["session_dir"])


def _by_claim(items: list[dict], claim: str) -> dict:
    return next(x for x in items if x["claim"] == claim)


def _alone(view: dict, fid: str) -> str:
    return next(a["text"] for a in view["alone"] if a["id"] == fid)


@pytest.mark.asyncio
async def test_three_families(workspace: Path) -> None:
    # google raised VALIDATION (major, both others dispute it) and NAMING (minor); it disputes
    # DIV_ZERO, which anthropic and openai both raised.
    agy = _reviewer(
        "antigravity",
        "gemini-3-pro",
        [_finding(VALIDATION, line=8, quote="return name.upper()"), _finding(NAMING, "minor", scope="global")],
        stance=lambda c: "dispute" if c == DIV_ZERO else "endorse",
    )
    sdir = await _session(workspace, _panel(agy=agy))
    google = build_family_view(sdir, "Google")  # case doesn't matter
    assert google["family"] == "google"

    validation = _by_claim(google["raised"], VALIDATION)
    assert validation["tier"] == "dismissed" and validation["disputed_by"] == ["anthropic", "openai"]
    assert validation["destination"] == "the person (overruled)"
    assert "a serious finding the majority overruled" in _alone(google, validation["id"])

    div = _by_claim(google["stances"], DIV_ZERO)
    assert div["stance"] == "dispute" and div["uncounted"] == "" and div["arguments"] == ["checked"]
    assert _alone(google, div["id"]).startswith("It disputes what anthropic and openai back")

    # anthropic co-raised DIV_ZERO with openai: it appears under what it raised, not its stances.
    anthropic = build_family_view(sdir, "anthropic")
    assert [f["claim"] for f in anthropic["raised"]] == [DIV_ZERO]
    assert DIV_ZERO not in [s["claim"] for s in anthropic["stances"]]
    assert {s["claim"]: s["stance"] for s in anthropic["stances"]}[VALIDATION] == "dispute"

    md = render_family_markdown(google)
    assert md.startswith("# google's view:")
    assert "## Where it stood alone (" in md and "## Its stances on other findings (" in md
    # Ballot paths are absolute, so they work from anywhere.
    assert "## Raw ballots" in md and f"`{(sdir / 'round_02' / 'ballots').resolve()}" in md


@pytest.mark.asyncio
async def test_author_family_votes_are_shown_as_not_counted(workspace: Path) -> None:
    claude = _reviewer("claude", "claude-opus-5-5", [], stance=lambda c: "dispute", verdict="APPROVE", reported="claude-opus-5-5")
    codex = _reviewer("codex", "gpt-6-luna", [_finding(DIV_ZERO)], reported="gpt-6-luna")
    agy = _reviewer("antigravity", "gemini-3-pro", [], stance=lambda c: "dispute")
    sdir = await _session(workspace, [claude, codex, agy], author_model="claude-opus-5-5")
    view = build_family_view(sdir, "anthropic")
    (s,) = view["stances"]
    assert s["stance"] == "dispute" and s["uncounted"] == "author_rule"
    assert "wasn't counted (the author family's vote" in _alone(view, s["id"])
    assert view["verdict"]["final"] == "APPROVE" and view["verdict"]["uncounted"] == "author_rule"
    assert all(v["uncounted"] == "author_rule" for v in view["seats"][0]["verdicts"])
    assert "not counted: the author family's vote" in render_family_markdown(view)


@pytest.mark.asyncio
async def test_a_seat_that_failed_in_round_two(workspace: Path) -> None:
    agy = _reviewer(
        "antigravity", "gemini-3-pro", [_finding(VALIDATION, line=8, quote="return name.upper()")], fail_rounds=(2,)
    )
    sdir = await _session(workspace, _panel(agy=agy))
    view = build_family_view(sdir, "google")
    (seat,) = view["seats"]
    assert [v["round"] for v in seat["verdicts"]] == [1]
    assert seat["summary_round"] == 1 and seat["summary"]
    assert [f["claim"] for f in view["raised"]] == [VALIDATION]
    assert view["stances"] == []  # round 1 is blind; its round-2 turn failed
    assert any("failed in round 2" in n for n in view["notes"])


@pytest.mark.asyncio
async def test_without_state_json_stances_come_from_the_ballots(workspace: Path) -> None:
    sdir = await _session(workspace, _panel())
    before = build_family_view(sdir, "anthropic")["stances"]
    for p in sdir.glob("round_*/state.json"):
        p.unlink()
    view = build_family_view(sdir, "anthropic")
    assert [(s["id"], s["stance"]) for s in view["stances"]] == [(s["id"], s["stance"]) for s in before]
    assert any("No state.json" in n for n in view["notes"])


@pytest.mark.asyncio
async def test_a_report_from_before_0_2_0(workspace: Path) -> None:
    sdir = await _session(workspace, _panel())
    path = sdir / "report.json"
    report = json.loads(path.read_text())
    for f in report["findings"]:
        f.pop("label", None)
        f.pop("route", None)
        f["support"].pop("stances", None)
    path.write_text(json.dumps(report))
    view = build_family_view(sdir, "google")
    validation = _by_claim(view["raised"], VALIDATION)
    assert validation["label"] == "" and validation["destination"] == ""
    # Judged from tier and severity, so a lone dismissed major still shows as overruled.
    assert "a serious finding the majority overruled" in _alone(view, validation["id"])
    render_family_markdown(view)


def _write_session(ws: Path, sid: str, report: dict | None, state: dict | None = None) -> Path:
    sdir = ws / ".bigstuff" / "sessions" / sid
    (sdir / "round_02").mkdir(parents=True)
    if report is not None:
        (sdir / "report.json").write_text(json.dumps(report))
    if state is not None:
        (sdir / "round_02" / "state.json").write_text(json.dumps(state))
    return sdir


def _seat(slot: str, family: str) -> dict:
    return {"slot": slot, "label": family, "runtime": "mock", "family": family, "verdicts": {"1": "REVISE", "2": "REVISE"}}


def test_design_question_answers(tmp_path: Path) -> None:
    report = {
        "protocol": "convergence",
        "session_id": "s1",
        "panel": {"families": ["anthropic", "google", "openai"]},
        "seats": [_seat("Reviewer A", "anthropic"), _seat("Reviewer B", "google"), _seat("Reviewer C", "openai")],
        "findings": [],
        "design_questions": [
            {
                "id": "Q1",
                "label": "cache-scope",
                "question": "Per user or global?",
                "tier": "corroborated",
                "members": [{"internal_id": "A-Q1", "family": "anthropic"}],
                "positions": [
                    {"family": "anthropic", "is_open": "yes"},
                    {"family": "openai", "is_open": "yes"},
                    {"family": "google", "is_open": "no"},
                ],
            }
        ],
    }
    state = {
        "findings": [],
        "questions": [{"internal_id": "A-Q1", "slot": "Reviewer A", "family": "anthropic"}],
        "stances": [],
        "question_stances": [
            {"seat": "Reviewer B", "target_id": "A-Q1", "is_open": "no", "preferred_option": "",
             "argument": "The plan settles it in §2.", "round_number": 2},
            {"seat": "Reviewer C", "target_id": "A-Q1", "is_open": "yes", "preferred_option": "per user",
             "argument": "Open.", "round_number": 2},
        ],
    }
    sdir = _write_session(tmp_path, "s1", report, state)
    google = build_family_view(sdir, "google")
    (a,) = google["question_answers"]
    assert a["is_open"] == "no" and a["argument"] == "The plan settles it in §2."
    assert "two or more other families answered `yes`" in _alone(google, "Q1")
    anthropic = build_family_view(sdir, "anthropic")
    assert [q["id"] for q in anthropic["questions_raised"]] == ["Q1"] and anthropic["question_answers"] == []
    assert build_family_view(sdir, "openai")["alone"] == []


def test_refusals(tmp_path: Path) -> None:
    with pytest.raises(FamilyViewError, match="hasn't finished"):
        build_family_view(_write_session(tmp_path, "unfinished", None), "google")
    with pytest.raises(FamilyViewError, match="debate protocol"):
        build_family_view(_write_session(tmp_path, "debate", {"protocol": "debate"}), "google")


def test_cli(tmp_path: Path) -> None:
    report = {
        "protocol": "convergence",
        "session_id": "s2",
        "panel": {"families": ["anthropic", "google"]},
        "seats": [_seat("Reviewer A", "anthropic"), _seat("Reviewer B", "google")],
        "findings": [],
    }
    _write_session(tmp_path, "s2", report, {"stances": []})
    _write_session(tmp_path, "s3", None)
    runner = CliRunner()
    base = ["sessions", "show", "-w", str(tmp_path)]

    res = runner.invoke(app, [*base, "s2", "--family", "xai"])
    assert res.exit_code == 2 and "anthropic, google" in res.output.replace("\n", " ")
    assert runner.invoke(app, [*base, "s3", "--family", "google"]).exit_code == 2
    assert runner.invoke(app, [*base, "s2", "--family", "google", "--round", "1"]).exit_code == 2
    res = runner.invoke(app, [*base, "s2", "--family", "google", "--json"])
    assert res.exit_code == 0 and json.loads(res.output)["family"] == "google"
    res = runner.invoke(app, [*base, "s2", "--family", "google"])
    assert res.exit_code == 0 and res.output.startswith("# google's view:")
