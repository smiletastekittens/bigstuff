"""Tests for the CLI backend adapters (claude, codex)."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from bigstuff.backends.base import BackendTurnRequest, extract_json_object
from bigstuff.backends.claude import ClaudeCliBackend, parse_claude_envelope
from bigstuff.backends.codex import CodexCliBackend
from bigstuff.convergence.ballots import Round1Ballot
from bigstuff.schemas import to_strict_json_schema


def _sample_r1_dict(verdict: str = "APPROVE") -> dict:
    return {
        "verdict": verdict,
        "scores": {
            "correctness": 9,
            "completeness": 8,
            "simplicity": 9,
            "maintainability": 9,
        },
        "summary": "Solid design.",
        "findings": [],
    }


def test_extract_json_and_cli_envelopes() -> None:
    ballot = _sample_r1_dict("REVISE")

    # Claude structured_output envelope
    claude_env1 = json.dumps({"type": "result", "is_error": False, "structured_output": ballot})
    assert parse_claude_envelope(claude_env1)["verdict"] == "REVISE"

    # Claude result string with fenced JSON
    claude_env2 = json.dumps(
        {"type": "result", "is_error": False, "result": f"Here is JSON:\n```json\n{json.dumps(ballot)}\n```"}
    )
    assert parse_claude_envelope(claude_env2)["verdict"] == "REVISE"

    # Raw noisy text extraction
    noisy = f"INFO starting\n{json.dumps(ballot)}\nDONE"
    assert extract_json_object(noisy)["verdict"] == "REVISE"


@pytest.mark.asyncio
async def test_cli_adapters_subprocess_execution(tmp_path: Path) -> None:
    """Verify Claude and Codex adapters pass stdin/flags properly using fake CLI binaries."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    ballot_json = json.dumps(_sample_r1_dict("APPROVE"))

    # Fake claude
    fake_claude = bin_dir / "claude"
    fake_claude.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "stdin_data = sys.stdin.read()\n"
        "assert 'Bigstuff Blind Technical Review' in stdin_data\n"
        "assert '--allowedTools' in sys.argv\n"
        f"print(json.dumps({{'type': 'result', 'is_error': False, 'structured_output': {ballot_json}}}))\n",
        encoding="utf-8",
    )
    fake_claude.chmod(fake_claude.stat().st_mode | stat.S_IEXEC)

    # Fake codex (writes to -o file and checks --sandbox read-only)
    fake_codex = bin_dir / "codex"
    fake_codex.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "stdin_data = sys.stdin.read()\n"
        "assert 'Bigstuff Blind Technical Review' in stdin_data\n"
        "assert 'read-only' in sys.argv\n"
        "assert '--skip-git-repo-check' in sys.argv\n"
        "out_idx = sys.argv.index('-o') + 1\n"
        f"pathlib.Path(sys.argv[out_idx]).write_text({ballot_json!r})\n",
        encoding="utf-8",
    )
    fake_codex.chmod(fake_codex.stat().st_mode | stat.S_IEXEC)

    schema = to_strict_json_schema(Round1Ballot)
    scratch = tmp_path / "scratch"

    for backend, embed in [
        (ClaudeCliBackend(binary=str(fake_claude)), False),
        (CodexCliBackend(binary=str(fake_codex)), False),
    ]:
        health = await backend.check_health()
        assert health.available is True
        prompt = "Bigstuff Blind Technical Review\n" + (
            "Required Output JSON Schema" if embed else ""
        )
        req = BackendTurnRequest(
            round_number=1,
            slot="Reviewer A",
            prompt_text=prompt,
            json_schema=schema,
            workspace_dir=tmp_path,
            scratch_dir=scratch,
            timeout_seconds=10,
        )
        resp = await backend.run_turn(req)
        assert resp.parsed_payload["verdict"] == "APPROVE"

    # Codex scratch files should be cleaned up
    assert list(scratch.glob("codex_*")) == []
