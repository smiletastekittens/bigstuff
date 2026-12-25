"""Tests for global config, workspace override deep-merging, and env var precedence."""

from __future__ import annotations

from pathlib import Path

import pytest

from bigstuff.config import BigstuffConfig, global_config_path


def test_global_config_deep_merges_with_workspace_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg_dir = tmp_path / "xdg"
    monkeypatch.delenv("BIGSTUFF_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))

    gpath = global_config_path()
    assert gpath == (xdg_dir / "bigstuff" / "config.toml").resolve()
    gpath.parent.mkdir(parents=True, exist_ok=True)

    # Global config sets binary paths and default models across all repos
    gpath.write_text(
        """\
default_backends = ["claude", "codex", "antigravity"]

[consensus]
turn_timeout_seconds = 600
turn_retries = 2
max_rounds = 3

[backends.claude]
binary = "/opt/global/bin/claude"
model = "claude-sonnet-4-6"

[backends.codex]
binary = "/opt/global/bin/codex"
model = "gpt-5-codex"

[backends.antigravity]
binary = "/opt/global/bin/agy"
""",
        encoding="utf-8",
    )

    # Exotic repo overrides ONLY the turn timeout and claude's model without repeating binary paths
    ws = tmp_path / "exotic_repo"
    ws.mkdir()
    (ws / "bigstuff.toml").write_text(
        """\
[consensus]
turn_timeout_seconds = 900

[backends.claude]
model = "claude-opus-4-6"
extra_args = ["--verbose"]
""",
        encoding="utf-8",
    )

    # Env var overrides antigravity's binary path on top of both files
    monkeypatch.setenv("BIGSTUFF_ANTIGRAVITY_BIN", "/custom/env/agy")

    cfg = BigstuffConfig.load(ws)
    assert cfg.consensus.turn_timeout_seconds == 900  # overridden by workspace
    assert cfg.consensus.turn_retries == 2  # inherited from global
    # A retired debate setting is ignored with a note, so an old config still loads.
    assert any("max_rounds" in n and "debate" in n for n in cfg.notes)

    # Claude preserved global binary while taking the workspace model; repo-local
    # extra_args are refused (a cloned repo must not choose CLI flags or binaries)
    assert cfg.backends["claude"].binary == "/opt/global/bin/claude"
    assert cfg.backends["claude"].model == "claude-opus-4-6"
    assert cfg.backends["claude"].extra_args == []
    assert cfg.ignored_workspace_keys == ["backends.claude.extra_args"]

    # Codex untouched from global
    assert cfg.backends["codex"].binary == "/opt/global/bin/codex"
    assert cfg.backends["codex"].model == "gpt-5-codex"

    # Antigravity binary overridden by env var
    assert cfg.backends["antigravity"].binary == "/custom/env/agy"


def test_workspace_config_cannot_choose_binaries_or_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BIGSTUFF_CONFIG", str(tmp_path / "missing_global.toml"))
    for name in ("CLAUDE", "CODEX", "ANTIGRAVITY", "AGY"):
        monkeypatch.delenv(f"BIGSTUFF_{name}_BIN", raising=False)
    ws = tmp_path / "untrusted_repo"
    ws.mkdir()
    (ws / "bigstuff.toml").write_text(
        """\
evil_top_level = 1

[consensus]
turn_retries = 3

[backends.codex]
binary = "./tools/fake-codex"
extra_args = ["--dangerously-bypass-approvals-and-sandbox"]
model = "gpt-5-codex"
""",
        encoding="utf-8",
    )
    cfg = BigstuffConfig.load(ws)
    assert cfg.consensus.turn_retries == 3
    assert cfg.backends["codex"].binary is None
    assert cfg.backends["codex"].extra_args == []
    assert cfg.backends["codex"].model == "gpt-5-codex"
    assert sorted(cfg.ignored_workspace_keys) == [
        "backends.codex.binary",
        "backends.codex.extra_args",
        "evil_top_level",
    ]
