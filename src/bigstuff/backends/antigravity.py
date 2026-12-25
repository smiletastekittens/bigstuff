"""Headless read-only Antigravity CLI (`agy`) reviewer backend."""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bigstuff.config import is_model_name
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

# `agy --mode plan` only prefixes the prompt with `/plan`; it does not stop the agent from
# writing files or running commands. Deny rules are enforced in every mode and take
# precedence over any allow rule in the user's settings, so they are the actual read-only
# guarantee. Reads (`read_file`) stay allowed so the reviewer can inspect the workspace.
READ_ONLY_SETTINGS: dict[str, Any] = {
    "permissions": {
        "deny": [
            "write_file(*)",
            "command(*)",
            "mcp(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
        ]
    }
}


def encode_stream_input(prompt_text: str) -> str:
    """`agy` ignores stdin in text mode; stream-json takes one NDJSON user message per turn."""
    return json.dumps({"event": "user", "message": {"content": prompt_text}}) + "\n"


def parse_agy_stream(raw_stdout: str) -> dict[str, Any]:
    """Extract the ballot dict from the final `result` event of `--output-format stream-json`."""
    return parse_agy_stream_detail(raw_stdout)[0]


def parse_agy_stream_detail(raw_stdout: str) -> tuple[dict[str, Any], bool]:
    """(ballot dict, schema_enforced): False when the ballot was extracted from free text."""
    result: dict[str, Any] | None = None
    malformed_result = False
    # Split on "\n" only: str.splitlines() also breaks on U+0085/U+2028/U+2029, which can
    # appear unescaped inside a JSON string in the model's response.
    for line in raw_stdout.split("\n"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "result":
            payload = event.get("result")
            if isinstance(payload, dict):
                result = payload
            else:
                malformed_result = True

    if result is None:
        if malformed_result:
            raise BackendExecutionError("Antigravity 'result' event had no result object.")
        raise BackendExecutionError("Antigravity stream contained no 'result' event.")

    status = result.get("status")
    if status != "SUCCESS":
        raise BackendExecutionError(
            f"Antigravity CLI finished with status {status}: {result.get('error') or ''}".strip()
        )

    structured = result.get("structured_output")
    if isinstance(structured, dict) and structured:
        return structured, True

    response = result.get("response")
    if isinstance(response, str) and response.strip():
        return extract_json_object(response), False

    raise BackendExecutionError(
        f"Antigravity result did not contain structured_output or a JSON response: {list(result.keys())}"
    )


def _summarize_command(cmd: list[str]) -> list[str]:
    """The archived command line, with the (large) JSON schema argument elided."""
    out = list(cmd)
    i = out.index("--json-schema")
    out[i + 1] = "<schema>"
    return out


def parse_agy_models(stdout: str) -> list[tuple[str, str]]:
    """`agy models` prints `<id>\t<display name>` per model (after a "Fetching..." line)."""
    out: list[tuple[str, str]] = []
    for line in stdout.splitlines():
        model_id, sep, label = line.partition("\t")
        model_id = model_id.strip()
        if sep and is_model_name(model_id):
            out.append((model_id, label.strip()))
    return out


def _run_agy_models(binary: str, timeout_seconds: int) -> tuple[list[tuple[str, str]], str]:
    """(models, error). On a timeout, whatever agy printed is used (it can print the list and
    then not exit)."""
    try:
        proc = subprocess.run(
            [binary, "models"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, timeout=timeout_seconds, check=False,
        )
        out, err = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out, err = exc.stdout or b"", f"timed out after {timeout_seconds}s".encode()
    except OSError as exc:
        return [], str(exc)
    text = out.decode("utf-8", errors="replace") if isinstance(out, bytes) else str(out or "")
    models = parse_agy_models(text)
    detail = (err.decode("utf-8", errors="replace") if isinstance(err, bytes) else str(err or "")).strip()
    last = detail.splitlines()[-1] if detail else "no output"
    return models, ("" if models else last[:200])


def _models_cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(base).expanduser() if base else Path.home() / ".cache") / "bigstuff" / "agy-models.json"


def _save_cached_models(models: list[tuple[str, str]]) -> None:
    path = _models_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"fetched": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "models": models}
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass  # a cache that can't be written only costs the fallback


def _load_cached_models() -> tuple[list[tuple[str, str]], str]:
    try:
        payload = json.loads(_models_cache_path().read_text(encoding="utf-8"))
        models = [(str(m), str(n)) for m, n in payload.get("models", []) if is_model_name(str(m))]
        return models, str(payload.get("fetched", "an earlier run"))
    except (OSError, ValueError, TypeError, AttributeError):
        return [], ""


class AntigravityCliBackend:
    """Wraps `agy --print` in stream-json mode with write/command/MCP/network deny rules."""

    name = "antigravity"
    binary_name = "agy"
    needs_embedded_schema = False

    def __init__(
        self,
        *,
        binary: str | None = None,
        model: str | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        self._binary_override = binary
        self.model_hint = model or ""
        self.models_note = ""  # set by list_models
        self._extra_args = list(extra_args or [])

    def list_models(self, timeout_seconds: int = 60, attempts: int = 2) -> list[tuple[str, str]]:
        """(model ID, display name) pairs from `agy models`. Called only by `doctor` and when
        pre-flight refuses a seat without a model, never during a review.

        `agy models` is slow and flaky (2026-12-23: 4-39 s, and sometimes "Error: timed out
        waiting for available models"), so it is retried once, and the last good list is cached
        and used when every attempt fails. `models_note` says where the list came from."""
        self.models_note = ""
        resolved = resolve_cli_binary(self.binary_name, self._binary_override)
        if not resolved:
            self.models_note = "agy isn't installed"
            return []
        error = ""
        for _ in range(max(1, attempts)):
            models, error = _run_agy_models(resolved, timeout_seconds)
            if models:
                _save_cached_models(models)
                return models
        cached, fetched = _load_cached_models()
        if cached:
            self.models_note = f"`agy models` failed ({error}); showing the list cached on {fetched}"
            return cached
        self.models_note = f"`agy models` failed ({error})"
        return []

    async def check_health(self) -> BackendHealth:
        resolved = resolve_cli_binary(self.binary_name, self._binary_override)
        if not resolved:
            return BackendHealth(
                name=self.name,
                available=False,
                detail="'agy' binary not found on PATH.",
            )
        ver = await probe_binary_version(resolved)
        return BackendHealth(
            name=self.name,
            available=True,
            binary_path=resolved,
            version_hint=ver,
            detail="Ready (headless stream-json; writes, commands, MCP and URL fetches denied)",
        )

    def build_command(self, binary_path: str, json_schema: dict[str, Any]) -> list[str]:
        cmd = [
            binary_path,
            # `--print=` with an empty value: the prompt arrives on stdin as stream-json.
            "--print=",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--json-schema",
            json.dumps(json_schema, separators=(",", ":")),
            "--disable-slash-commands",
        ]
        if self.model_hint:
            cmd.extend(["--model", self.model_hint])
        cmd.extend(self._extra_args)
        # Last, so a `--settings` in extra_args cannot replace the deny rules (last flag wins).
        cmd.extend(["--settings", json.dumps(READ_ONLY_SETTINGS, separators=(",", ":"))])
        return cmd

    async def run_turn(self, request: BackendTurnRequest) -> BackendTurnResponse:
        resolved = resolve_cli_binary(self.binary_name, self._binary_override)
        if not resolved:
            raise BackendExecutionError("Antigravity CLI ('agy') is not installed or not on PATH.")

        cmd = self.build_command(resolved, request.json_schema)
        t0 = time.monotonic()
        rc, stdout, stderr = await run_subprocess_stdin(
            cmd,
            stdin_text=encode_stream_input(request.prompt_text),
            cwd=request.workspace_dir,
            timeout_seconds=request.timeout_seconds,
        )
        duration_ms = int((time.monotonic() - t0) * 1000)

        raw_combined = stdout
        if stderr.strip():
            raw_combined = f"{stdout}\n\n--- STDERR ---\n{stderr}"

        if rc != 0 and not stdout.strip():
            raise BackendExecutionError(
                f"agy exited with code {rc}: {stderr.strip()[:500]}",
                raw_output=raw_combined,
            )

        try:
            payload, enforced = parse_agy_stream_detail(stdout)
        except BackendExecutionError as exc:
            msg = str(exc)
            if rc != 0:
                msg = f"agy exited with code {rc}: {exc}"
                if stderr.strip():
                    msg += f" (stderr: {stderr.strip()[:300]})"
            raise BackendExecutionError(msg, raw_output=raw_combined) from exc
        return BackendTurnResponse(
            parsed_payload=payload,
            raw_output=raw_combined,
            duration_ms=duration_ms,
            command_summary=_summarize_command(cmd),
            schema_enforced=enforced,
        )
