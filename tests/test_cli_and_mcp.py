"""End-to-end tests for the `bigstuff` CLI and MCP server tools."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bigstuff.cli import app
from bigstuff.mcp_server import (
    mcp,
    bigstuff_doctor,
    bigstuff_get_session,
    bigstuff_list_sessions,
    bigstuff_review,
)

runner = CliRunner()


def _install_fake_agent_clis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create executable fake `claude`, `codex` and `agy` binaries and a `bigstuff.toml`.

    Binary paths go through BIGSTUFF_<BACKEND>_BIN: a repo-local bigstuff.toml is not
    allowed to choose which programs run.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    # Round 1 only: claude raises one minor finding nobody else raised, which isn't sent to
    # round 2, so the fake binaries never need to answer a round-2 prompt.
    script_body = """\
#!/usr/bin/env python3
import json, pathlib, sys

mode = "{mode}"
if "--version" in sys.argv:
    print(f"{{mode}} 1.0.0-fake")
    sys.exit(0)

prompt = sys.stdin.read()
if mode == "antigravity":
    settings = json.loads(sys.argv[sys.argv.index("--settings") + 1])
    assert "write_file(*)" in settings["permissions"]["deny"], settings
    prompt = json.loads(prompt.splitlines()[0])["message"]["content"]

findings = []
if mode == "claude":
    findings = [{{
        "kind": "omission",
        "category": "security",
        "severity": "minor",
        "claim": "The public webhook endpoint has no rate limit.",
        "anchor": {{"scope": "section", "path": "plan.md", "start_line": 0, "end_line": 0,
                    "section": "Webhook Ingestion Plan", "quote": ""}},
        "related_paths": [],
        "evidence": "Step 1 exposes POST /webhooks/ingest with no throttling.",
        "proposal": "Enforce a token-bucket rate limit per tenant.",
        "depends_on_intent": False,
    }}]
ballot = {{
    "verdict": "APPROVE_WITH_NITS",
    "scores": {{"correctness": 8, "completeness": 7, "simplicity": 8, "maintainability": 8}},
    "summary": "Mostly sound.",
    "findings": findings,
}}

if mode == "claude":
    print(json.dumps({{"type": "result", "is_error": False, "structured_output": ballot}}))
elif mode == "codex":
    out_idx = sys.argv.index("-o") + 1
    pathlib.Path(sys.argv[out_idx]).write_text(json.dumps(ballot))
elif mode == "antigravity":
    print(json.dumps({{"event": "init", "init": {{}}}}))
    print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "structured_output": ballot}}}}))
"""

    for name in ("claude", "codex", "antigravity"):
        bpath = bin_dir / name
        bpath.write_text(script_body.format(mode=name), encoding="utf-8")
        bpath.chmod(bpath.stat().st_mode | stat.S_IEXEC)

    for name in ("claude", "codex", "antigravity"):
        monkeypatch.setenv(f"BIGSTUFF_{name.upper()}_BIN", str(bin_dir / name))

    toml_content = """\
default_reviewers = ["claude", "codex", "agy:gemini-3-pro"]

[consensus]
turn_retries = 0
"""
    (tmp_path / "bigstuff.toml").write_text(toml_content, encoding="utf-8")
    (tmp_path / "plan.md").write_text(
        "# Webhook Ingestion Plan\n\n1. Expose POST /webhooks/ingest.\n2. Enqueue payload.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_cli_full_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIGSTUFF_CONFIG", str(tmp_path / "isolated_global_config.toml"))
    ws = _install_fake_agent_clis(tmp_path, monkeypatch)

    # 0. config init (global) + config show
    res_cfg_init = runner.invoke(app, ["config", "init"])
    assert res_cfg_init.exit_code == 0, res_cfg_init.output
    assert (tmp_path / "isolated_global_config.toml").is_file()

    res_cfg_show = runner.invoke(app, ["config", "show", "--workspace", str(ws), "--json"])
    assert res_cfg_show.exit_code == 0, res_cfg_show.output
    shown = json.loads(res_cfg_show.stdout)
    assert shown["sources"]["global_exists"] is True
    assert shown["sources"]["workspace_exists"] is True

    # 1. doctor
    res_doc = runner.invoke(app, ["doctor", "--workspace", str(ws), "--json"])
    assert res_doc.exit_code == 0, res_doc.output
    doc_data = json.loads(res_doc.stdout)
    assert all(item["available"] is True for item in doc_data["backends"])

    # 2. review
    out_md = ws / "custom_report.md"
    res_rev = runner.invoke(
        app,
        [
            "review",
            "plan.md",
            "--workspace",
            str(ws),
            "--no-map",
            "--context",
            "Public multi-tenant SaaS",
            "--output",
            str(out_md),
        ],
    )
    assert res_rev.exit_code == 0, res_rev.output
    assert "Needs your attention" in res_rev.stdout
    assert out_md.is_file()

    # 3. sessions list
    res_list = runner.invoke(app, ["sessions", "list", "--workspace", str(ws), "--json"])
    assert res_list.exit_code == 0
    sessions = json.loads(res_list.stdout)
    assert len(sessions) == 1 and sessions[0]["families"] == ["anthropic", "google", "openai"]
    sid = sessions[0]["session_id"]
    assert runner.invoke(app, ["sessions", "list", "--workspace", str(ws)]).exit_code == 0

    # 4. sessions show: one round's state, and the final report
    res_r1 = runner.invoke(app, ["sessions", "show", sid, "--round", "1", "--workspace", str(ws)])
    assert res_r1.exit_code == 0
    assert json.loads(res_r1.stdout)["round_number"] == 1

    res_final = runner.invoke(app, ["sessions", "show", sid, "--workspace", str(ws)])
    assert res_final.exit_code == 0
    assert "Bigstuff convergence report" in res_final.stdout

    # The retired commands are gone.
    assert runner.invoke(app, ["stats", "--workspace", str(ws)]).exit_code != 0
    assert runner.invoke(app, ["sessions", "search", "x", "--workspace", str(ws)]).exit_code != 0


@pytest.mark.asyncio
async def test_mcp_server_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIGSTUFF_CONFIG", str(tmp_path / "isolated_global_config.toml"))
    ws = _install_fake_agent_clis(tmp_path, monkeypatch)

    tools = await mcp.list_tools()
    assert {t.name for t in tools} == {
        "bigstuff_doctor",
        "bigstuff_review",
        "bigstuff_list_sessions",
        "bigstuff_get_session",
    }

    doc = await bigstuff_doctor(workspace_dir=str(ws))
    assert set(doc["available_backends"]) == {"claude", "codex", "antigravity"}
    assert doc["convergence_ready"] is True

    report = await bigstuff_review(
        artifact_text="# Webhook Ingestion Plan\n1. Accept all POST payloads without throttling.",
        title="MCP Draft Plan",
        design_map=False,
        workspace_dir=str(ws),
    )
    assert report["protocol"] == "convergence" and report["outcome"] == "consensus"
    assert report["work"] == [] and "attention" in report
    sid = report["session_id"]

    listed = bigstuff_list_sessions(workspace_dir=str(ws))
    assert listed["count"] == 1

    bundle = bigstuff_get_session(session_id=sid, include_rounds=True, workspace_dir=str(ws))
    assert len(bundle["rounds"]) == 1
    assert len(bundle["session"]["identities"]) == 3


def test_cli_review_with_agy_alias_and_two_families(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIGSTUFF_CONFIG", str(tmp_path / "isolated_global_config.toml"))
    ws = _install_fake_agent_clis(tmp_path, monkeypatch)

    res = runner.invoke(
        app,
        ["review", "plan.md", "--workspace", str(ws), "--backends", "claude,agy:gemini-3-pro", "--no-map", "--json"],
    )
    assert res.exit_code == 0, res.output
    report = json.loads(res.stdout)
    assert report["panel"]["families"] == ["anthropic", "google"] and report["panel"]["reduced"]
    assert {s["runtime"] for s in report["seats"]} == {"claude", "antigravity"}


def test_cli_verify_and_declined_from_the_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The plan-review loop's commands, run from the workspace: -o, then --verify <session ID>
    with a --declined file given as a relative path."""
    monkeypatch.setenv("BIGSTUFF_CONFIG", str(tmp_path / "isolated_global_config.toml"))
    ws = _install_fake_agent_clis(tmp_path, monkeypatch)
    monkeypatch.chdir(ws)
    loop = Path(".bigstuff/loop/plan")
    res = runner.invoke(app, ["review", "plan.md", "--no-map", "--json", "-o", str(loop / "round-1.json")])
    assert res.exit_code == 0, res.output
    first = json.loads((ws / loop / "round-1.json").read_text(encoding="utf-8"))
    (ws / loop / "declined-2.json").write_text(json.dumps([{"id": "F9", "reason": "not needed"}]), encoding="utf-8")
    res = runner.invoke(
        app,
        ["review", "plan.md", "--no-map", "--json", "--verify", first["session_id"], "--declined", str(loop / "declined-2.json")],
    )
    # The session and the file were both found: the error is about the item, not a path.
    assert res.exit_code == 2 and "F9" in res.output and "not among the items" in res.output, res.output


def test_cli_errors_keep_square_brackets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Error text is printed literally: rich would swallow `[backends.antigravity]` as markup."""
    monkeypatch.setenv("BIGSTUFF_CONFIG", str(tmp_path / "isolated_global_config.toml"))
    ws = _install_fake_agent_clis(tmp_path, monkeypatch)
    res = runner.invoke(app, ["review", "plan.md", "--workspace", str(ws), "--backends", "claude,agy"])
    assert res.exit_code == 2
    assert "[backends.antigravity] model" in " ".join(res.output.split()), res.output


def test_cli_lean_prints_only_the_decisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIGSTUFF_CONFIG", str(tmp_path / "isolated_global_config.toml"))
    ws = _install_fake_agent_clis(tmp_path, monkeypatch)
    res = runner.invoke(app, ["review", "plan.md", "--workspace", str(ws), "--no-map", "--lean"])
    assert res.exit_code == 0, res.output
    assert "## Decisions for you" in res.output and "The agent's queue:" in res.output
    assert "# Detail" not in res.output and "## Seats" not in res.output
