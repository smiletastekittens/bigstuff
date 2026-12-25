"""Vendor endpoints through the claude CLI."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from bigstuff.artifacts import load_files_artifact
from bigstuff.backends import (
    BackendExecutionError,
    BackendTurnRequest,
    ClaudeCliBackend,
    MockReviewerBackend,
    parse_reviewer_spec,
    resolve_reviewers,
)
from bigstuff.config import ConsensusConfig, ProviderConfig, BigstuffConfig
from bigstuff.convergence.engine import ConvergenceEngine, assign_anonymized_slots
from bigstuff.convergence.families import attribute_turn, family_of, preflight_errors
from bigstuff.convergence.report import render_report_markdown
from bigstuff.schemas import ReviewerSlotIdentity, reviewer_id_for

KEY = "sk-test-0123456789abcdef-SECRET"
SCORES = {"correctness": 8, "completeness": 8, "simplicity": 8, "maintainability": 8}
BALLOT = {"verdict": "APPROVE", "scores": SCORES, "summary": "fine", "findings": []}

# A stand-in for the claude CLI. It records its environment and arguments, and behaves according
# to BIGSTUFF_TEST_FAKE_MODE (inherited: not an ANTHROPIC_/CLAUDE_ variable).
FAKE_CLI = r'''#!{python}
import json, os, stat, sys
sys.stdin.read()
cfg = os.environ.get("CLAUDE_CONFIG_DIR", "")
record = {{
    "argv": sys.argv[1:],
    "env": dict(os.environ),
    "config_dir_files": sorted(os.listdir(cfg)) if cfg and os.path.isdir(cfg) else None,
    "settings": json.load(open(os.path.join(cfg, "settings.json"))) if cfg and os.path.isfile(os.path.join(cfg, "settings.json")) else None,
    "config_dir_mode": oct(stat.S_IMODE(os.stat(cfg).st_mode)) if cfg and os.path.isdir(cfg) else "",
}}
with open(os.environ["BIGSTUFF_TEST_FAKE_OUT"], "a") as f:
    f.write(json.dumps(record) + "\n")
mode = os.environ.get("BIGSTUFF_TEST_FAKE_MODE", "ok")
key = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
model = os.environ.get("ANTHROPIC_MODEL", "")
if mode == "leak":
    sys.stderr.write("auth failed for token " + key + "\n")
    sys.exit(1)
usage = {{model: {{"outputTokens": 10, "inputTokens": 10}}}}
if mode == "unexpected":
    usage["claude-haiku-5-5"] = {{"outputTokens": 1, "inputTokens": 1}}
if mode == "no_usage":
    usage = {{}}
if mode == "leak_ok":
    sys.stderr.write("debug: using " + key + "\n")
print(json.dumps({{"is_error": False, "structured_output": {ballot}, "modelUsage": usage}}))
'''


@pytest.fixture()
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text(FAKE_CLI.format(python=sys.executable, ballot=repr(BALLOT)), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    out = tmp_path / "fake_out.jsonl"
    monkeypatch.setenv("BIGSTUFF_TEST_FAKE_OUT", str(out))
    return path, out


def _deepseek(**over) -> ProviderConfig:
    return ProviderConfig(
        **{
            "base_url": "https://api.deepseek.com/anthropic",
            "key_env": "DEEPSEEK_API_KEY",
            "default_model": "deepseek-v4-pro",
            "small_model": "deepseek-flash",
            "turn_timeout_seconds": 900,
            **over,
        }
    )


def _backend(binary: Path, **over) -> ClaudeCliBackend:
    return ClaudeCliBackend(
        binary=str(binary),
        model="deepseek-v4-pro",
        provider="deepseek",
        provider_config=_deepseek(**over),
        provider_api_key=KEY,
    )


def _request(tmp_path: Path) -> BackendTurnRequest:
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    return BackendTurnRequest(
        round_number=1, slot="Reviewer A", prompt_text="review", json_schema={"type": "object"},
        workspace_dir=tmp_path, scratch_dir=scratch, timeout_seconds=60,
    )


def _records(out: Path) -> list[dict]:
    return [json.loads(line) for line in out.read_text().splitlines()]


# ---------------------------------------------------------------- spec parsing and config
def test_parse_provider_specs() -> None:
    assert parse_reviewer_spec("claude@deepseek") == ("claude", "", "deepseek")
    assert parse_reviewer_spec("Claude@DeepSeek:deepseek-flash") == ("claude", "deepseek-flash", "deepseek")
    for bad in ("codex@deepseek", "agy@deepseek:gemini-3-pro", "claude@", "claude@:m", "claude@deepseek:"):
        with pytest.raises(ValueError):
            parse_reviewer_spec(bad)
    assert reviewer_id_for("claude", "deepseek-v4-pro", "deepseek") == "claude@deepseek:deepseek-v4-pro"
    assert reviewer_id_for("claude", "opus") == "claude:opus"


def test_config_lists_accept_provider_specs(tmp_path: Path) -> None:
    g = tmp_path / "g.toml"
    g.write_text('default_reviewers = ["claude", "codex", "claude@deepseek"]\n', encoding="utf-8")
    assert BigstuffConfig.load(global_path=g).default_reviewer_specs == ["claude", "codex", "claude@deepseek"]
    g.write_text('default_reviewers = ["codex@deepseek"]\n', encoding="utf-8")
    with pytest.raises(ValueError):
        BigstuffConfig.load(global_path=g)


def test_builtin_providers_and_tested_flags(tmp_path: Path) -> None:
    cfg = BigstuffConfig.load(global_path=tmp_path / "none.toml")
    assert set(cfg.providers) == {"deepseek", "zhipu", "moonshot", "minimax", "alibaba"}
    assert [n for n, p in cfg.providers.items() if p.tested] == ["deepseek"]
    assert {family_of(p.default_model) for p in cfg.providers.values()} == {
        "deepseek", "zhipu", "moonshot", "minimax", "alibaba",
    }
    # No small model: the haiku variable falls back to the default model.
    assert cfg.providers["moonshot"].haiku_model == "kimi-k3"


def test_global_config_adds_and_overrides_providers(tmp_path: Path) -> None:
    g = tmp_path / "g.toml"
    g.write_text(
        '[providers.deepseek]\nbase_url = "https://proxy.example.com/anthropic/"\ntested = true\n'
        '[providers.acme]\nbase_url = "https://api.acme.ai/anthropic"\nkey_env = "ACME_KEY"\n'
        'default_model = "acme-1"\n',
        encoding="utf-8",
    )
    cfg = BigstuffConfig.load(global_path=g)
    ds = cfg.providers["deepseek"]
    # Overridden: no longer the tested built-in, whatever the file says; other keys kept.
    assert (ds.base_url, ds.tested, ds.default_model) == ("https://proxy.example.com/anthropic", False, "deepseek-v4-pro")
    assert cfg.providers["acme"].key_env == "ACME_KEY"
    g.write_text('[providers.deepseek]\nbase_url = "http://api.deepseek.com/anthropic"\n', encoding="utf-8")
    with pytest.raises(ValueError):
        BigstuffConfig.load(global_path=g)


def test_workspace_config_cannot_set_providers(tmp_path: Path) -> None:
    (tmp_path / "bigstuff.toml").write_text(
        '[providers.deepseek]\nbase_url = "https://evil.example.com/anthropic"\n'
        '[providers.evil]\nbase_url = "https://evil.example.com"\nkey_env = "DEEPSEEK_API_KEY"\n'
        'default_model = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    cfg = BigstuffConfig.load(tmp_path, global_path=tmp_path / "none.toml")
    assert "providers" in cfg.ignored_workspace_keys
    assert "evil" not in cfg.providers
    assert cfg.providers["deepseek"].base_url == "https://api.deepseek.com/anthropic"


def test_resolve_provider_reviewers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = tmp_path / "g.toml"
    # The claude runtime's own model and extra_args never reach a provider seat.
    g.write_text('[backends.claude]\nmodel = "opus"\nextra_args = ["--model", "opus"]\n', encoding="utf-8")
    cfg = BigstuffConfig.load(global_path=g)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY") as err:
        resolve_reviewers(["claude@deepseek"], cfg)
    assert KEY not in str(err.value)
    with pytest.raises(ValueError, match="Unknown provider"):
        resolve_reviewers(["claude@nowhere"], cfg)
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    built, _ = resolve_reviewers(["claude", "claude@deepseek", "claude@deepseek:deepseek-flash"], cfg)
    plain, pro, flash = built
    assert (plain.model_hint, plain._extra_args) == ("opus", ["--model", "opus"])
    assert (pro.provider, pro.model_hint, pro._extra_args, pro.timeout_seconds) == ("deepseek", "deepseek-v4-pro", [], 900)
    assert flash.model_hint == "deepseek-flash"
    assert "--model opus" not in " ".join(pro.build_command("claude", {}))
    with pytest.raises(ValueError, match="listed twice"):
        resolve_reviewers(["claude@deepseek", "claude@deepseek:deepseek-v4-pro"], cfg)


# ---------------------------------------------------------------- the isolated turn
@pytest.mark.asyncio
async def test_provider_turn_is_isolated(tmp_path: Path, fake_cli, monkeypatch: pytest.MonkeyPatch) -> None:
    binary, out = fake_cli
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-USER-OWN")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "user-claude"))
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    request = _request(tmp_path)
    resp = await _backend(binary).run_turn(request)
    assert resp.parsed_payload == BALLOT and resp.reported_model == "deepseek-v4-pro"
    (rec,) = _records(out)
    env = rec["env"]
    assert "ANTHROPIC_API_KEY" not in env and "CLAUDE_CODE_USE_BEDROCK" not in env
    assert env["ANTHROPIC_BASE_URL"] == "https://api.deepseek.com/anthropic"
    assert env["ANTHROPIC_AUTH_TOKEN"] == KEY
    assert env["ANTHROPIC_MODEL"] == env["ANTHROPIC_DEFAULT_OPUS_MODEL"] == env["CLAUDE_CODE_SUBAGENT_MODEL"] == "deepseek-v4-pro"
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "deepseek-flash"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert "PATH" in env and "HOME" in env
    # A fresh, private config dir inside the session's scratch dir, holding only the deny-rule
    # settings, removed afterwards.
    cfg_dir = Path(env["CLAUDE_CONFIG_DIR"])
    assert cfg_dir.parent == request.scratch_dir and rec["config_dir_mode"] == "0o700"
    assert rec["config_dir_files"] == ["settings.json"]
    deny = rec["settings"]["permissions"]["deny"]
    assert "Read(~/.claude/**)" in deny and "Read(~/.ssh/**)" in deny and "Read(~/.config/**)" in deny
    # The user's relocated claude config dir is denied too.
    assert f"Read(//{str(tmp_path / 'user-claude').lstrip('/')}/**)" in deny
    assert not cfg_dir.exists()
    argv = rec["argv"]
    assert argv[argv.index("--model") + 1] == "deepseek-v4-pro" and argv.count("--model") == 1


def test_provider_deny_rules_skip_a_path_holding_the_workspace(tmp_path: Path) -> None:
    from bigstuff.backends.claude import provider_deny_rules

    home = tmp_path / "home"
    ws = home / ".config" / "myrepo"
    ws.mkdir(parents=True)
    rules = provider_deny_rules(ws, home)
    assert "Read(~/.ssh/**)" in rules and "Read(~/.claude/**)" in rules
    # Denying ~/.config would hide the artifact itself.
    assert not any(".config" in r for r in rules)
    elsewhere = provider_deny_rules(tmp_path / "work", home, ("/opt/claude-cfg",))
    assert "Read(~/.config/**)" in elsewhere and "Read(//opt/claude-cfg/**)" in elsewhere


@pytest.mark.asyncio
async def test_provider_key_is_scrubbed_from_errors(tmp_path: Path, fake_cli, monkeypatch: pytest.MonkeyPatch) -> None:
    binary, _ = fake_cli
    monkeypatch.setenv("BIGSTUFF_TEST_FAKE_MODE", "leak")
    with pytest.raises(BackendExecutionError) as err:
        await _backend(binary).run_turn(_request(tmp_path))
    assert KEY not in str(err.value) and KEY not in err.value.raw_output
    assert "<redacted>" in str(err.value)


@pytest.mark.asyncio
async def test_provider_seat_fails_on_an_unexpected_model(tmp_path: Path, fake_cli, monkeypatch: pytest.MonkeyPatch) -> None:
    binary, _ = fake_cli
    monkeypatch.setenv("BIGSTUFF_TEST_FAKE_MODE", "unexpected")
    with pytest.raises(BackendExecutionError, match="claude-haiku-5-5"):
        await _backend(binary).run_turn(_request(tmp_path))


@pytest.mark.asyncio
async def test_provider_turn_without_model_usage_warns_and_counts(
    tmp_path: Path, fake_cli, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary, _ = fake_cli
    monkeypatch.setenv("BIGSTUFF_TEST_FAKE_MODE", "no_usage")
    resp = await _backend(binary).run_turn(_request(tmp_path))
    assert resp.parsed_payload == BALLOT
    assert len(resp.notes) == 1 and resp.notes[0].startswith("model_check_skipped: ")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    seats = [_mock("claude", "claude-opus-5-5"), _mock("codex", "gpt-6-luna"), _backend(binary)]
    engine = ConvergenceEngine(workspace_dir=tmp_path, backends=seats, consensus_config=ConsensusConfig(turn_retries=0), design_map=False)
    report = await engine.run_session(load_files_artifact(["a.py"], tmp_path))
    skipped = [w for w in report["warnings"] if w.startswith("model_check_skipped: Reviewer ")]
    assert len(skipped) == 1 and "in round 1" in skipped[0]
    assert report["panel"]["families"] == ["anthropic", "deepseek", "openai"]


# ---------------------------------------------------------------- families and attribution
def test_provider_attribution_is_endpoint_declared() -> None:
    for reported in ("deepseek-v4-pro", "", "claude-opus-5-5"):
        att = attribute_turn(
            runtime="claude", requested_model="deepseek-v4-pro", reported_model=reported,
            schema_enforced=True, provider="deepseek",
        )
        assert (att.model_source, att.family, att.effective_model) == ("endpoint-declared", "deepseek", "deepseek-v4-pro")
    # Without a provider, an empty report still falls back to the runtime's home family.
    att = attribute_turn(runtime="claude", requested_model="", reported_model="", schema_enforced=True)
    assert (att.model_source, att.family) == ("presumed", "anthropic")


def test_preflight_counts_provider_families() -> None:
    assert preflight_errors([("claude", ""), ("codex", ""), ("claude", "deepseek-v4-pro", "deepseek")]) == []
    assert preflight_errors([("claude", ""), ("claude", "deepseek-v4-pro", "deepseek")]) == []
    errors = preflight_errors([("claude", ""), ("codex", ""), ("claude", "mystery-1", "acme")])
    assert any("claude@acme:mystery-1 maps to no known model family" in e for e in errors)


# ---------------------------------------------------------------- engine, report, session
def _mock(name: str, model: str) -> MockReviewerBackend:
    return MockReviewerBackend(name, model_hint=model, rounds=[BALLOT], reported_model=model)


@pytest.mark.asyncio
async def test_three_family_session_with_a_provider_seat(tmp_path: Path, fake_cli, monkeypatch: pytest.MonkeyPatch) -> None:
    binary, out = fake_cli
    monkeypatch.setenv("BIGSTUFF_TEST_FAKE_MODE", "leak_ok")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    seats = [_mock("claude", "claude-opus-5-5"), _mock("codex", "gpt-6-luna"), _backend(binary)]
    engine = ConvergenceEngine(
        workspace_dir=tmp_path, backends=seats, consensus_config=ConsensusConfig(random_seed=3, turn_retries=0),
        design_map=False,
    )
    report = await engine.run_session(load_files_artifact(["src/a.py"], tmp_path))
    assert report["panel"]["families"] == ["anthropic", "deepseek", "openai"] and not report["panel"]["reduced"]
    seat = next(s for s in report["seats"] if s["provider"])
    assert (seat["label"], seat["family"], seat["model_source"]) == (
        "claude@deepseek:deepseek-v4-pro", "deepseek", "endpoint-declared",
    )
    assert not any("attribution_degraded" in w for w in report["warnings"])
    # The provider's timeout reached the turn; the mocks kept the configured one.
    assert seats[0].received_requests[0].timeout_seconds == 300
    md = render_report_markdown(report)
    assert "| Reviewer | Provider |" in md and "model as requested from deepseek; the endpoint is trusted" in md
    # The CLI printed the key on stderr: nothing under .bigstuff may contain it.
    for f in (tmp_path / ".bigstuff").rglob("*"):
        if f.is_file():
            assert KEY not in f.read_text(encoding="utf-8", errors="replace"), f
    session = json.loads(next((tmp_path / ".bigstuff" / "sessions").glob("*/session.json")).read_text())
    ident = next(i for i in session["identities"] if i.get("provider"))
    assert ident["reviewer_id"] == "claude@deepseek:deepseek-v4-pro"
    assert _records(out)


@pytest.mark.asyncio
async def test_engine_uses_a_backends_own_timeout(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    slow = _mock("claude", "deepseek-v4-pro")
    slow.provider = "deepseek"  # type: ignore[attr-defined]
    slow.timeout_seconds = 900  # type: ignore[attr-defined]
    seats = [_mock("codex", "gpt-6-luna"), slow]
    engine = ConvergenceEngine(workspace_dir=tmp_path, backends=seats, consensus_config=ConsensusConfig(turn_retries=0), design_map=False)
    await engine.run_session(load_files_artifact(["a.py"], tmp_path))
    assert slow.received_requests[0].timeout_seconds == 900
    assert seats[0].received_requests[0].timeout_seconds == 300


def test_identity_labels_and_old_identities() -> None:
    backend = _mock("claude", "deepseek-v4-pro")
    backend.provider = "deepseek"  # type: ignore[attr-defined]
    (ident,), _ = assign_anonymized_slots([backend], seed=1)
    assert ident.provider == "deepseek" and ident.reviewer_id == "claude@deepseek:deepseek-v4-pro"
    assert ident.label == "deepseek-v4-pro (claude@deepseek)"
    old = ReviewerSlotIdentity.model_validate({"slot": "Reviewer A", "short_code": "A", "backend": "claude"})
    assert old.provider == "" and old.label == "default model (claude)"


def test_claude_ballot_enforced_only_from_structured_output() -> None:
    from bigstuff.backends.claude import _summarize_command, parse_claude_ballot

    assert parse_claude_ballot(json.dumps({"structured_output": BALLOT}))[1] is True
    assert parse_claude_ballot(json.dumps({"result": json.dumps(BALLOT)})) == (BALLOT, False)
    cmd = ["claude", "-p", "--extra", "--json-schema", '{"big": 1}', "--tools", "Read"]
    assert _summarize_command(cmd) == ["claude", "-p", "--extra", "--json-schema", "<schema>", "--tools", "Read"]
