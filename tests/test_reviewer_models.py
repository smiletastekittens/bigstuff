"""Reviewer models: `runtime:model` reviewers, IDs, labels and precedence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bigstuff.artifacts import load_files_artifact
from test_convergence_engine import _engine, _reviewer
from bigstuff.backends import (
    model_status,
    parse_reviewer_spec,
    resolve_reviewers,
)
from bigstuff.backends.claude import claude_reported_model
from bigstuff.backends.mock import MockReviewerBackend
from bigstuff.cli import app
from bigstuff.config import BigstuffConfig
from bigstuff.convergence.engine import SessionAbortedError, assign_anonymized_slots
from bigstuff.schemas import ReviewerSlotIdentity, reviewer_labels
from bigstuff.storage import SessionArchive









@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No user config and no reviewer env vars leak into a test."""
    gpath = tmp_path / "global.toml"
    monkeypatch.setenv("BIGSTUFF_CONFIG", str(gpath))
    for var in (
        "BIGSTUFF_DEFAULT_BACKENDS",
        "BIGSTUFF_DEFAULT_REVIEWERS",
        "BIGSTUFF_CLAUDE_MODEL",
        "BIGSTUFF_ANTIGRAVITY_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    return gpath




# ---------------------------------------------------------------------------
# Parsing and resolution
# ---------------------------------------------------------------------------


def test_parse_reviewer_spec_lowercases_only_the_runtime() -> None:
    assert parse_reviewer_spec("Claude:Opus-X") == ("claude", "Opus-X", "")
    assert parse_reviewer_spec("agy:gemini-3-pro") == ("antigravity", "gemini-3-pro", "")
    assert parse_reviewer_spec("codex") == ("codex", "", "")
    # Split on the first colon only: model names may contain one.
    assert parse_reviewer_spec("claude:us.anthropic:v1") == ("claude", "us.anthropic:v1", "")
    for bad in ("claude:", "claude:--dangerous", "claude:has space"):
        with pytest.raises(ValueError):
            parse_reviewer_spec(bad)


def test_same_runtime_twice_with_different_models(isolated_config: Path) -> None:
    built, warnings = resolve_reviewers(["claude:opus", "claude:sonnet"], BigstuffConfig.load())
    assert [(b.name, b.model_hint) for b in built] == [("claude", "opus"), ("claude", "sonnet")]
    assert warnings == []


def test_duplicates_are_found_after_aliases_and_configured_models(isolated_config: Path) -> None:
    isolated_config.write_text('[backends.claude]\nmodel = "opus"\n')
    cfg = BigstuffConfig.load()
    with pytest.raises(ValueError, match="listed twice"):
        resolve_reviewers(["claude", "claude:opus"], cfg)
    with pytest.raises(ValueError, match="listed twice"):
        resolve_reviewers(["agy", "antigravity"], cfg)
    # A configured model is part of the reviewer: claude resolves to claude:opus.
    built, _ = resolve_reviewers(["claude", "claude:sonnet"], cfg)
    assert [b.model_hint for b in built] == ["opus", "sonnet"]


def test_duplicate_in_default_list_is_dropped_with_a_warning(isolated_config: Path) -> None:
    isolated_config.write_text('default_reviewers = ["claude:opus", "Claude:opus", "codex"]\n')
    built, warnings = resolve_reviewers(None, BigstuffConfig.load())
    assert [b.name for b in built] == ["claude", "codex"]
    assert len(warnings) == 1 and "claude:opus" in warnings[0]


def test_unknown_runtime_is_refused(isolated_config: Path) -> None:
    with pytest.raises(ValueError):
        resolve_reviewers(["nope:x"], BigstuffConfig.load())


def test_engine_rejects_duplicate_reviewer_ids() -> None:
    with pytest.raises(ValueError, match="distinct"):
        assign_anonymized_slots([MockReviewerBackend("claude"), MockReviewerBackend("claude")])


# ---------------------------------------------------------------------------
# Invalid model names from each source
# ---------------------------------------------------------------------------


def test_invalid_models_are_refused_everywhere(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Repo config: ignored, with a note.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bigstuff.toml").write_text(
        'default_reviewers = ["claude:--evil"]\n[backends.claude]\nmodel = "-x"\n'
    )
    cfg = BigstuffConfig.load(ws)
    assert cfg.default_reviewers == []
    assert not (cfg.backends.get("claude") and cfg.backends["claude"].model)
    assert any("default_reviewers" in k for k in cfg.ignored_workspace_keys)
    assert any("backends.claude.model" in k for k in cfg.ignored_workspace_keys)

    # Env: an error.
    monkeypatch.setenv("BIGSTUFF_CLAUDE_MODEL", "--evil")
    with pytest.raises(ValueError):
        BigstuffConfig.load()
    monkeypatch.delenv("BIGSTUFF_CLAUDE_MODEL")
    monkeypatch.setenv("BIGSTUFF_DEFAULT_REVIEWERS", "claude:")
    with pytest.raises(ValueError):
        BigstuffConfig.load()
    monkeypatch.delenv("BIGSTUFF_DEFAULT_REVIEWERS")

    # Request (CLI -b / MCP backends): an error.
    with pytest.raises(ValueError):
        resolve_reviewers(["claude:-rf"], BigstuffConfig.load())


# ---------------------------------------------------------------------------
# Precedence
# ---------------------------------------------------------------------------


def test_default_reviewer_precedence(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    isolated_config.write_text(
        'default_backends = ["antigravity"]\ndefault_reviewers = ["claude:global"]\n'
    )
    # Within a layer default_reviewers beats default_backends.
    assert BigstuffConfig.load(ws).default_reviewer_specs == ["claude:global"]

    # A workspace layer setting either list beats the global layer.
    (ws / "bigstuff.toml").write_text('default_backends = ["codex"]\n')
    assert BigstuffConfig.load(ws).default_reviewer_specs == ["codex"]
    (ws / "bigstuff.toml").write_text(
        'default_backends = ["codex"]\ndefault_reviewers = ["claude:ws"]\n'
    )
    assert BigstuffConfig.load(ws).default_reviewer_specs == ["claude:ws"]

    # Env backends beat config, env reviewers beat env backends.
    monkeypatch.setenv("BIGSTUFF_DEFAULT_BACKENDS", "agy")
    assert BigstuffConfig.load(ws).default_reviewer_specs == ["agy"]
    monkeypatch.setenv("BIGSTUFF_DEFAULT_REVIEWERS", "claude:Env-Model")
    assert BigstuffConfig.load(ws).default_reviewer_specs == ["claude:Env-Model"]

    # An explicit request beats everything.
    built, _ = resolve_reviewers(["codex:gpt-x"], BigstuffConfig.load(ws))
    assert [(b.name, b.model_hint) for b in built] == [("codex", "gpt-x")]


# ---------------------------------------------------------------------------
# Reported model and labels
# ---------------------------------------------------------------------------


def test_claude_reported_model_ignores_helper_models() -> None:
    stdout = json.dumps(
        {
            "result": "{}",
            "modelUsage": {
                "claude-haiku-5-5": {"inputTokens": 9000, "outputTokens": 40},
                "claude-opus-5-5": {"inputTokens": 3000, "outputTokens": 2500},
            },
        }
    )
    assert claude_reported_model(stdout) == "claude-opus-5-5"
    assert claude_reported_model(json.dumps({"result": "{}"})) == ""
    assert claude_reported_model("not json") == ""


def test_labels_prefer_reported_then_requested_and_disambiguate() -> None:
    idents = [
        ReviewerSlotIdentity(slot="Reviewer A", short_code="A", backend="claude",
                             model_hint="opus", reviewer_id="claude:opus", reported_model="claude-opus-5-5"),
        ReviewerSlotIdentity(slot="Reviewer B", short_code="B", backend="claude",
                             model_hint="claude-opus-5-5", reviewer_id="claude:claude-opus-5-5"),
        ReviewerSlotIdentity(slot="Reviewer C", short_code="C", backend="antigravity"),
        ReviewerSlotIdentity(slot="Reviewer D", short_code="D", backend="codex", model_hint="gpt-x"),
    ]
    labels = reviewer_labels(idents)
    assert labels["claude:opus"] == "claude-opus-5-5 (claude) [claude:opus]"
    assert labels["claude:claude-opus-5-5"] == "claude-opus-5-5 (claude) [claude:claude-opus-5-5]"
    assert labels["antigravity"] == "default model (antigravity)"
    # An old identity (no reviewer_id stored) keeps the runtime as its key.
    assert idents[3].reviewer_id == "codex" and labels["codex"] == "gpt-x (codex)"


async def test_two_models_on_one_runtime_are_separate_reviewers(
    tmp_path: Path, isolated_config: Path
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    backends = [
        _reviewer("claude", "opus", [], reported="claude-opus-5-5"),
        _reviewer("claude", "sonnet", [], reported="claude-sonnet-5-5"),
        _reviewer("codex", "gpt-6-luna", [], reported="gpt-6-luna"),
    ]
    report = await _engine(tmp_path, backends).run_session(load_files_artifact(["src/a.py"], tmp_path))
    sdir = Path(report["session_dir"])
    key = json.loads((sdir / "anonymization_key.json").read_text())
    assert set(key["backend_to_slot"]) == {"claude:opus", "claude:sonnet", "codex:gpt-6-luna"}
    assert len(set(key["backend_to_slot"].values())) == 3
    assert {i["reported_model"] for i in key["identities"]} == {"claude-opus-5-5", "claude-sonnet-5-5", "gpt-6-luna"}
    header = json.loads((sdir / "session.json").read_text())
    assert {i["reported_model"] for i in header["identities"]} == {"claude-opus-5-5", "claude-sonnet-5-5", "gpt-6-luna"}
    md = (sdir / "report.md").read_text()
    assert "claude-opus-5-5" in md and "claude-sonnet-5-5" in md

    listed = SessionArchive(tmp_path).list_sessions()
    assert {"claude-opus-5-5 (claude)", "claude-sonnet-5-5 (claude)"} <= set(listed[0]["models"])
    # Prompts never name a reviewer, and Bigstuff keeps no decision log.
    for b in backends:
        for req in b.received_requests:
            assert not any(n in req.prompt_text.lower() for n in ("claude", "opus", "sonnet", "codex", "gpt")), req.prompt_text[:200]
    assert not (tmp_path / ".bigstuff" / "DECISIONS.md").exists()




# ---------------------------------------------------------------------------
# Search and old archives
# ---------------------------------------------------------------------------






def test_doctor_shows_reviewer_models(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()

    assert model_status("claude", "")[1] == ""  # claude reports its model
    assert "does not report" in model_status("antigravity", "")[1]
    assert model_status("antigravity", "gemini-3-pro") == ("gemini-3-pro", "")
    isolated_config.write_text('[backends.codex]\nmodel = "gpt-x"\n')
    out = runner.invoke(app, ["doctor", "-w", str(tmp_path), "--json"])
    assert out.exit_code == 0, out.output
    payload = json.loads(out.stdout)
    codex = next(b for b in payload["backends"] if b["name"] == "codex")
    # codex names its model in the banner it prints to stderr; antigravity reports nothing.
    assert codex["configured_model"] == "gpt-x" and codex["reports_model"] is True
    agy = next(b for b in payload["backends"] if b["name"] == "antigravity")
    assert agy["reports_model"] is False


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


def test_claude_reported_model_survives_odd_usage() -> None:
    usage = {
        "claude-haiku-5-5": {"outputTokens": None},
        "claude-opus-5-5": {"outputTokens": 10, "inputTokens": "x"},
        "bad|name\n": {"outputTokens": 99999},
        "claude-sonnet-5-5": {"outputTokens": True},
    }
    assert claude_reported_model(json.dumps({"result": "{}", "modelUsage": usage})) == "claude-opus-5-5"
    only_bad = {"x y": {"outputTokens": 5}}
    assert claude_reported_model(json.dumps({"result": "{}", "modelUsage": only_bad})) == ""


def test_model_names_with_a_newline_are_refused(isolated_config: Path) -> None:
    from bigstuff.config import validate_model_name

    for bad in ("opus\n", "x" * 101, "-x"):
        with pytest.raises(ValueError):
            validate_model_name(bad)
    isolated_config.write_text('[backends.claude]\nmodel = "opus\\n"\n')
    with pytest.raises(ValueError):
        BigstuffConfig.load()


def test_repo_default_backends_are_checked_like_reviewers(tmp_path: Path, isolated_config: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "bigstuff.toml").write_text('default_backends = ["claude:--evil", "codex"]\n')
    cfg = BigstuffConfig.load(ws)
    assert any(k.startswith("default_backends") for k in cfg.ignored_workspace_keys)
    assert cfg.default_reviewer_specs == ["claude", "codex"]  # built-in default
    (ws / "bigstuff.toml").write_text('default_backends = ["nope"]\n')
    assert any("nope" in k for k in BigstuffConfig.load(ws).ignored_workspace_keys)


def test_agy_alias_in_config_and_env(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    isolated_config.write_text('[backends.agy]\nmodel = "gemini-3-pro"\n')
    cfg = BigstuffConfig.load()
    assert cfg.backends["antigravity"].model == "gemini-3-pro"
    built, _ = resolve_reviewers(["agy"], cfg)
    assert built[0].model_hint == "gemini-3-pro"

    # Canonical name wins over the alias, in files and in the environment.
    isolated_config.write_text(
        '[backends.agy]\nmodel = "alias-model"\n[backends.antigravity]\nmodel = "canonical-model"\n'
    )
    assert BigstuffConfig.load().backends["antigravity"].model == "canonical-model"
    monkeypatch.setenv("BIGSTUFF_AGY_MODEL", "env-alias")
    assert BigstuffConfig.load().backends["antigravity"].model == "env-alias"
    monkeypatch.setenv("BIGSTUFF_ANTIGRAVITY_MODEL", "env-canonical")
    assert BigstuffConfig.load().backends["antigravity"].model == "env-canonical"


def test_env_default_backends_keep_model_case(isolated_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIGSTUFF_DEFAULT_BACKENDS", "Claude:Opus-X")
    assert BigstuffConfig.load().default_reviewer_specs == ["Claude:Opus-X"]
    built, _ = resolve_reviewers(None, BigstuffConfig.load())
    assert (built[0].name, built[0].model_hint) == ("claude", "Opus-X")
    monkeypatch.setenv("BIGSTUFF_DEFAULT_BACKENDS", "claude:--x")
    with pytest.raises(ValueError):
        BigstuffConfig.load()






class _SlowFailure(MockReviewerBackend):
    async def run_turn(self, request):  # type: ignore[override]
        import asyncio

        from bigstuff.backends.base import BackendExecutionError

        await asyncio.sleep(0.05)
        raise BackendExecutionError("down")


async def test_reported_model_is_kept_when_round_one_fails(tmp_path: Path, isolated_config: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    backends = [
        _reviewer("claude", "opus", [], reported="claude-opus-5-5"),
        _SlowFailure("codex", model_hint="gpt-x"),
    ]
    with pytest.raises(SessionAbortedError) as info:
        await _engine(tmp_path, backends).run_session(load_files_artifact(["src/a.py"], tmp_path))
    sdir = info.value.session_dir
    header = json.loads((sdir / "session.json").read_text())
    key = json.loads((sdir / "anonymization_key.json").read_text())
    for doc in (header, key):
        claude = next(i for i in doc["identities"] if i["backend"] == "claude")
        assert claude["reported_model"] == "claude-opus-5-5"






def test_gemini_runtime_is_removed_with_a_pointer_to_antigravity(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An explicit request fails, naming the replacement.
    with pytest.raises(ValueError, match="antigravity"):
        parse_reviewer_spec("gemini:gemini-2.5-pro")

    # A config written before the removal still loads: the entries are dropped with a note.
    isolated_config.write_text(
        'default_backends = ["claude", "codex", "gemini"]\n'
        '[backends.gemini]\nbinary = "/opt/gemini"\n'
    )
    cfg = BigstuffConfig.load(tmp_path)
    assert cfg.default_reviewer_specs == ["claude", "codex"]
    assert "gemini" not in cfg.backends
    assert len(cfg.notes) == 2 and all("antigravity" in n for n in cfg.notes)
    _, warnings = resolve_reviewers(None, cfg)
    assert warnings == cfg.notes

    # A list holding only gemini falls through to the built-in default.
    isolated_config.write_text('default_reviewers = ["gemini"]\n')
    assert BigstuffConfig.load(tmp_path).default_reviewer_specs == ["claude", "codex"]

    # The same in a repo's bigstuff.toml and in the environment.
    isolated_config.write_text("")
    (tmp_path / "bigstuff.toml").write_text('default_reviewers = ["gemini", "agy:gemini-3-pro"]\n')
    cfg = BigstuffConfig.load(tmp_path)
    assert cfg.default_reviewer_specs == ["agy:gemini-3-pro"]
    assert cfg.ignored_workspace_keys == []
    monkeypatch.setenv("BIGSTUFF_DEFAULT_REVIEWERS", "gemini,codex")
    cfg = BigstuffConfig.load(tmp_path)
    assert cfg.default_reviewer_specs == ["codex"]
    assert any("BIGSTUFF_DEFAULT_REVIEWERS" in n for n in cfg.notes)


def test_the_starter_config_gives_a_panel_that_can_run(tmp_path: Path) -> None:
    from bigstuff.config import STARTER_CONFIG_TOML
    from bigstuff.mcp_server import convergence_readiness

    path = tmp_path / "config.toml"
    path.write_text(STARTER_CONFIG_TOML, encoding="utf-8")
    installed = ["claude", "codex", "antigravity"]
    assert convergence_readiness(BigstuffConfig.load(global_path=path), installed) == []
    assert convergence_readiness(BigstuffConfig.load(global_path=tmp_path / "none.toml"), installed) == []
