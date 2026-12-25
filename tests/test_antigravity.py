"""Antigravity (`agy`) backend: command shape, stream-json input and result parsing."""

from __future__ import annotations

import json

import pytest

from bigstuff.backends import build_cli_backend, resolve_requested_backends
from bigstuff.backends.antigravity import (
    AntigravityCliBackend,
    encode_stream_input,
    parse_agy_stream,
)
from bigstuff.backends.base import BackendExecutionError
from bigstuff.config import BackendOverrideConfig, BigstuffConfig

BALLOT = {"verdict": "APPROVE", "scores": {}, "summary": "ok", "findings": []}


def test_command_denies_writes_commands_mcp_and_network() -> None:
    cmd = AntigravityCliBackend(model="gemini-x").build_command("/bin/agy", {"type": "object"})
    assert cmd[:6] == ["/bin/agy", "--print=", "--input-format", "stream-json", "--output-format", "stream-json"]
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    deny = settings["permissions"]["deny"]
    for rule in ("write_file(*)", "command(*)", "mcp(*)", "read_url(*)", "execute_url(*)", "download_url(*)"):
        assert rule in deny
    assert not any(r.startswith("read_file") for r in deny)
    # plan mode only rewrites the prompt and tries to write plan files; don't use it.
    assert "--mode" not in cmd
    assert "--dangerously-skip-permissions" not in cmd
    assert cmd[cmd.index("--model") + 1] == "gemini-x"


def test_deny_settings_come_after_extra_args() -> None:
    backend = AntigravityCliBackend(extra_args=["--settings", '{"permissions":{"deny":[]}}'])
    cmd = backend.build_command("/bin/agy", {"type": "object"})
    last = cmd[len(cmd) - 1 - cmd[::-1].index("--settings") + 1]
    assert "write_file(*)" in json.loads(last)["permissions"]["deny"]
    assert cmd[-2] == "--settings"


def test_stream_input_is_one_user_event() -> None:
    line = encode_stream_input("line one\nline two")
    assert line.endswith("\n") and line.count("\n") == 1
    assert json.loads(line) == {"event": "user", "message": {"content": "line one\nline two"}}


def test_parse_prefers_structured_output_of_last_result() -> None:
    out = "\n".join(
        [
            json.dumps({"event": "init", "init": {}}),
            json.dumps({"event": "step_update", "step_update": {"state": "DONE"}}),
            "not json",
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "structured_output": BALLOT}}),
        ]
    )
    assert parse_agy_stream(out) == BALLOT


def test_parse_falls_back_to_response_text() -> None:
    out = json.dumps(
        {"event": "result", "result": {"status": "SUCCESS", "response": "Here:\n" + json.dumps(BALLOT)}}
    )
    assert parse_agy_stream(out) == BALLOT


@pytest.mark.parametrize(
    "out",
    [
        json.dumps({"event": "result", "result": {"status": "ERROR", "error": "quota exhausted"}}),
        json.dumps({"event": "init", "init": {}}),
    ],
)
def test_parse_rejects_errors_and_missing_result(out: str) -> None:
    with pytest.raises(BackendExecutionError):
        parse_agy_stream(out)


def test_agy_alias_resolves_to_antigravity_config() -> None:
    cfg = BigstuffConfig()
    cfg.backends["antigravity"] = BackendOverrideConfig(model="gemini-y")
    (backend,) = resolve_requested_backends(["agy"], cfg)
    assert backend.name == "antigravity"
    with pytest.raises(ValueError, match="listed twice"):
        resolve_requested_backends(["agy", "antigravity"], cfg)  # the same reviewer, once resolved
    assert backend.model_hint == "gemini-y"
    assert build_cli_backend("AGY").name == "antigravity"


def test_parse_survives_unicode_line_separators_in_response() -> None:
    ballot = dict(BALLOT, summary="a\u0085b\u2028c")
    # ensure_ascii=False mimics an encoder that leaves these characters unescaped.
    out = json.dumps(
        {"event": "result", "result": {"status": "SUCCESS", "structured_output": ballot}},
        ensure_ascii=False,
    )
    assert parse_agy_stream(out) == ballot


def test_empty_structured_output_falls_back_to_response() -> None:
    out = json.dumps(
        {"event": "result", "result": {"status": "SUCCESS", "structured_output": {}, "response": json.dumps(BALLOT)}}
    )
    assert parse_agy_stream(out) == BALLOT
