"""Headless read-only Claude Code CLI (`claude`) reviewer backend."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from bigstuff.backends.base import (
    BackendExecutionError,
    BackendHealth,
    BackendTurnRequest,
    BackendTurnResponse,
    extract_json_object,
    probe_binary_version,
    resolve_cli_binary,
    run_subprocess_stdin,
)
from bigstuff.config import ProviderConfig, is_model_name


def parse_claude_envelope(raw_stdout: str) -> dict[str, Any]:
    """Extract structured ballot dict from `claude -p --output-format json --json-schema`."""
    return parse_claude_ballot(raw_stdout)[0]


def parse_claude_ballot(raw_stdout: str) -> tuple[dict[str, Any], bool]:
    """(ballot, schema_enforced). Enforced only when the ballot is the envelope's
    `structured_output` (written under `--json-schema`); a ballot extracted from free text was
    checked by Pydantic alone."""
    outer = extract_json_object(raw_stdout)
    if outer.get("is_error") is True:
        raise BackendExecutionError(f"Claude CLI reported error: {outer.get('result', outer)}")

    if isinstance(outer.get("structured_output"), dict):
        return outer["structured_output"], True

    if "verdict" in outer and "scores" in outer:
        return outer, False

    result_val = outer.get("result")
    if isinstance(result_val, dict):
        return result_val, False
    if isinstance(result_val, str) and result_val.strip():
        return extract_json_object(result_val), False

    raise BackendExecutionError(
        f"Claude JSON envelope did not contain structured_output or ballot fields: {list(outer.keys())}"
    )


def claude_reported_model(raw_stdout: str) -> str:
    """The main model of a turn: the `modelUsage` entry with the most output tokens (not helpers)."""
    try:
        usage = extract_json_object(raw_stdout).get("modelUsage")
    except BackendExecutionError:
        return ""
    if not isinstance(usage, dict) or not usage:
        return ""

    def tokens(entry: object, key: str) -> float:
        value = entry.get(key) if isinstance(entry, dict) else None
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

    # Only names that are valid model names: the value is shown in reports and tables.
    named = [(name, entry) for name, entry in usage.items() if is_model_name(name)]
    if not named:
        return ""
    best = max(named, key=lambda kv: (tokens(kv[1], "outputTokens"), tokens(kv[1], "inputTokens"), kv[0]))
    return best[0]



def _summarize_command(cmd: list[str]) -> list[str]:
    """The archived command line, with the (large) JSON schema argument elided."""
    out = list(cmd)
    i = out.index("--json-schema")
    out[i + 1] = "<schema>"
    return out


READ_ONLY_TOOLS = "Read,Glob,Grep"
# Removed from a provider seat's environment before the vendor's values are set: the user's own
# Anthropic credentials, base URL, model choices and config dir must never reach a vendor.
PROVIDER_ENV_REMOVE = ("ANTHROPIC_", "CLAUDE_")
# Files a provider seat's Read/Glob/Grep may not open: whatever it reads goes to a third-party
# vendor, and the reviewed repository is untrusted input (prompt injection). Claude Code applies
# Read deny rules to Grep and Glob as well. Paths use its rule syntax: `~/` is the home
# directory, `//` an absolute path.
PROVIDER_DENIED_HOME_PATHS = (
    ".claude", ".ssh", ".aws", ".gnupg", ".config", ".docker", ".kube", ".azure", ".gcloud",
    ".netrc", ".git-credentials", ".npmrc", ".pypirc", ".pgpass",
)


def provider_deny_rules(workspace_dir: Path, home: Path, extra_dirs: tuple[str, ...] = ()) -> list[str]:
    """Deny rules for a provider seat's settings. A protected path that contains the workspace
    is skipped (denying it would hide the artifact itself); every other one is denied."""
    ws = workspace_dir.resolve()
    rules: list[str] = []
    targets = [home / name for name in PROVIDER_DENIED_HOME_PATHS] + [Path(d) for d in extra_dirs if d]
    for target in targets:
        target = target.expanduser()
        if ws == target or target in ws.parents:
            continue
        # Both spellings: `~/x` and the absolute path (a symlinked home could differ).
        for spelling in {f"//{str(target).lstrip('/')}", f"~/{target.relative_to(home)}" if target.is_relative_to(home) else ""}:
            if spelling:
                rules += [f"Read({spelling})", f"Read({spelling}/**)"]
    return sorted(set(rules))


def usage_models(raw_stdout: str) -> list[str]:
    """Every model name in the envelope's `modelUsage` (the main model and any helpers)."""
    try:
        usage = extract_json_object(raw_stdout).get("modelUsage")
    except BackendExecutionError:
        return []
    return [str(name) for name in usage] if isinstance(usage, dict) else []


class ClaudeCliBackend:
    """Wraps `claude -p` with read-only tools (`Read,Glob,Grep`) and `--json-schema`."""

    name = "claude"
    needs_embedded_schema = False

    def __init__(
        self,
        *,
        binary: str | None = None,
        model: str | None = None,
        extra_args: list[str] | None = None,
        provider: str = "",
        provider_config: ProviderConfig | None = None,
        provider_api_key: str = "",
    ) -> None:
        self._binary_override = binary
        self.model_hint = model or ""
        self.provider = provider
        self._provider = provider_config
        self._key = provider_api_key
        if provider and (provider_config is None or not provider_api_key or not self.model_hint):
            raise ValueError("A provider seat needs the provider's config, its API key and a model.")
        # A provider seat ignores extra_args (see build_cli_backend).
        self._extra_args = [] if provider else list(extra_args or [])
        # The user's own claude config dir, if relocated: denied to the seat like ~/.claude.
        self._user_config_dirs = tuple(
            d for d in (os.environ.get("CLAUDE_CONFIG_DIR", "").strip(),) if d
        )
        # Per-seat turn timeout (the engine falls back to [consensus] turn_timeout_seconds).
        self.timeout_seconds = provider_config.turn_timeout_seconds if provider_config else None

    def provider_env(self, config_dir: Path) -> dict[str, str]:
        """The vendor's variables for one turn. Every model variable is set, so the CLI never
        sends one of its own `claude-*` defaults to the vendor."""
        assert self._provider is not None
        model = self.model_hint
        return {
            "CLAUDE_CONFIG_DIR": str(config_dir),
            "ANTHROPIC_BASE_URL": self._provider.base_url,
            "ANTHROPIC_AUTH_TOKEN": self._key,
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": self._provider.haiku_model,
            "CLAUDE_CODE_SUBAGENT_MODEL": model,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "<redacted>") if self._key else text

    def _check_models(self, stdout: str) -> list[str]:
        """A provider seat may only have run the models Bigstuff set. Anything else (say, a
        `claude-*` default) means the endpoint or the environment wasn't what was configured.
        No `modelUsage` at all can't be checked: the turn counts, with a note (decided
        2026-12-23: warn and continue)."""
        assert self._provider is not None
        allowed = {self.model_hint, self._provider.haiku_model}
        used = usage_models(stdout)
        if not used:
            return [
                f"model_check_skipped: the claude CLI reported no modelUsage for {self.provider}, "
                "so the models this turn ran weren't checked"
            ]
        unexpected = sorted(set(used) - allowed)
        if unexpected:
            raise BackendExecutionError(
                f"provider seat {self.provider} ran unexpected model(s) {', '.join(unexpected)} "
                f"(expected {', '.join(sorted(allowed))})",
                raw_output=self._scrub(stdout),
            )
        return []

    async def check_health(self) -> BackendHealth:
        resolved = resolve_cli_binary("claude", self._binary_override)
        if not resolved:
            return BackendHealth(
                name=self.name,
                available=False,
                detail="'claude' binary not found on PATH.",
            )
        ver = await probe_binary_version(resolved)
        via = f" via {self.provider}" if self.provider else ""
        return BackendHealth(
            name=self.name,
            available=True,
            binary_path=resolved,
            version_hint=ver,
            detail=f"Ready (headless print mode with Read,Glob,Grep{via})",
        )

    def build_command(self, binary_path: str, json_schema: dict[str, Any]) -> list[str]:
        compact_schema = json.dumps(json_schema, separators=(",", ":"))
        cmd = [
            binary_path,
            "-p",
            "--output-format",
            "json",
            "--json-schema",
            compact_schema,
            # `--tools` limits which built-in tools exist at all; `--allowedTools` alone only
            # pre-approves them and leaves Bash/Edit/Write reachable through the user's own
            # permission rules.
            "--tools",
            READ_ONLY_TOOLS,
            "--allowedTools",
            READ_ONLY_TOOLS,
            # Ignore the reviewed repository's .claude/settings*.json (hooks, permission
            # rules) and every configured MCP server: the workspace is untrusted input.
            "--setting-sources",
            "user",
            "--strict-mcp-config",
        ]
        if self.model_hint:
            cmd.extend(["--model", self.model_hint])
        cmd.extend(self._extra_args)
        return cmd

    async def run_turn(self, request: BackendTurnRequest) -> BackendTurnResponse:
        resolved = resolve_cli_binary("claude", self._binary_override)
        if not resolved:
            raise BackendExecutionError("Claude CLI ('claude') is not installed or not on PATH.")

        cmd = self.build_command(resolved, request.json_schema)
        t0 = time.monotonic()
        if self.provider:
            rc, stdout, stderr = await self._run_provider(cmd, request)
        else:
            rc, stdout, stderr = await run_subprocess_stdin(
                cmd,
                stdin_text=request.prompt_text,
                cwd=request.workspace_dir,
                timeout_seconds=request.timeout_seconds,
            )
        duration_ms = int((time.monotonic() - t0) * 1000)

        raw_combined = stdout
        if stderr.strip():
            raw_combined = f"{stdout}\n\n--- STDERR ---\n{stderr}"

        if rc != 0 and not stdout.strip():
            raise BackendExecutionError(
                f"claude exited with code {rc}: {stderr.strip()[:500]}",
                raw_output=raw_combined,
            )

        try:
            payload, enforced = parse_claude_ballot(stdout)
        except BackendExecutionError as exc:
            raise BackendExecutionError(self._scrub(str(exc)), raw_output=raw_combined) from exc
        notes = self._check_models(stdout) if self.provider else []
        return BackendTurnResponse(
            parsed_payload=payload,
            raw_output=raw_combined,
            duration_ms=duration_ms,
            command_summary=_summarize_command(cmd),
            schema_enforced=enforced,
            notes=notes,
            reported_model=claude_reported_model(stdout),
        )

    async def _run_provider(self, cmd: list[str], request: BackendTurnRequest) -> tuple[int, str, str]:
        """One turn against the vendor endpoint, isolated from the user's own claude setup: a
        fresh, empty, private config dir (deleted afterwards) and no inherited ANTHROPIC_* or
        CLAUDE_* variables. The key is scrubbed from everything this returns or raises."""
        request.scratch_dir.mkdir(parents=True, exist_ok=True)
        config_dir = Path(tempfile.mkdtemp(prefix="claude-provider-", dir=request.scratch_dir))
        try:
            config_dir.chmod(0o700)
            # Loaded as the user settings (`--setting-sources user` + CLAUDE_CONFIG_DIR).
            deny = provider_deny_rules(request.workspace_dir, Path.home(), self._user_config_dirs)
            (config_dir / "settings.json").write_text(
                json.dumps({"permissions": {"deny": deny}}), encoding="utf-8"
            )
            try:
                rc, stdout, stderr = await run_subprocess_stdin(
                    cmd,
                    stdin_text=request.prompt_text,
                    cwd=request.workspace_dir,
                    timeout_seconds=request.timeout_seconds,
                    env_overrides=self.provider_env(config_dir),
                    env_remove_prefixes=PROVIDER_ENV_REMOVE,
                )
            except BackendExecutionError as exc:
                raise BackendExecutionError(self._scrub(str(exc)), raw_output=self._scrub(exc.raw_output)) from None
        finally:
            shutil.rmtree(config_dir, ignore_errors=True)
        return rc, self._scrub(stdout), self._scrub(stderr)
