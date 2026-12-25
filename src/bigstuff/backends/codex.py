"""Headless read-only OpenAI Codex CLI (`codex exec`) reviewer backend."""

from __future__ import annotations

import json
import re
import secrets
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
from bigstuff.config import is_model_name


_BANNER_SEPARATOR = "--------"
_BANNER_TITLE_RE = re.compile(r"^OpenAI Codex v\S+$")
_BANNER_MAX_START = 20  # lines before the title (codex may print a few warnings first)
_BANNER_MAX_LINES = 30


def parse_codex_banner(stderr: str) -> dict[str, str]:
    """`key: value` pairs from the startup banner `codex exec` prints to stderr.

    Only a banner at the start of stderr counts: an `OpenAI Codex v<version>` title within the
    first lines, directly followed by a `--------` line, and the block up to the next one (at
    most 30 lines). Text echoed later in stderr (tool output, the prompt) can't claim a model.
    The banner is a text format, not a contract, so a missing or changed banner yields {}.
    Model names are validated.
    """
    lines = stderr.split("\n")
    title = next(
        (i for i, ln in enumerate(lines[: _BANNER_MAX_START + 1]) if _BANNER_TITLE_RE.match(ln.strip())),
        None,
    )
    if title is None or title + 1 >= len(lines) or lines[title + 1].strip() != _BANNER_SEPARATOR:
        return {}
    start = title + 1
    end = next(
        (i for i in range(start + 1, min(len(lines), start + 1 + _BANNER_MAX_LINES)) if lines[i].strip() == _BANNER_SEPARATOR),
        None,
    )
    if end is None:
        return {}
    out: dict[str, str] = {}
    for ln in lines[start + 1 : end]:
        key, sep, value = ln.partition(":")
        if sep and key.strip() and key.strip() not in out:
            out[key.strip()] = value.strip()
    if "model" in out and not is_model_name(out["model"]):
        del out["model"]
    return out


class CodexCliBackend:
    """Wraps `codex exec --skip-git-repo-check --sandbox read-only --output-schema <file> -o <file> -`."""

    name = "codex"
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
        self._extra_args = list(extra_args or [])

    async def check_health(self) -> BackendHealth:
        resolved = resolve_cli_binary("codex", self._binary_override)
        if not resolved:
            return BackendHealth(
                name=self.name,
                available=False,
                detail="'codex' binary not found on PATH.",
            )
        ver = await probe_binary_version(resolved)
        return BackendHealth(
            name=self.name,
            available=True,
            binary_path=resolved,
            version_hint=ver,
            detail="Ready (codex exec --sandbox read-only --output-schema)",
        )

    def build_command(
        self, binary_path: str, schema_file: Path, output_file: Path
    ) -> list[str]:
        cmd = [
            binary_path,
            "exec",
            # Reviews may run outside a git repo (or one codex hasn't trusted); the check only
            # gates where codex runs, and the read-only sandbox still applies.
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--output-schema",
            str(schema_file),
            "-o",
            str(output_file),
        ]
        if self.model_hint:
            cmd.extend(["--model", self.model_hint])
        cmd.extend(self._extra_args)
        cmd.append("-")
        return cmd

    async def run_turn(self, request: BackendTurnRequest) -> BackendTurnResponse:
        resolved = resolve_cli_binary("codex", self._binary_override)
        if not resolved:
            raise BackendExecutionError("Codex CLI ('codex') is not installed or not on PATH.")

        request.scratch_dir.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(4)
        schema_file = request.scratch_dir / f"schema_r{request.round_number}_{token}.json"
        out_file = request.scratch_dir / f"out_r{request.round_number}_{token}.json"

        schema_file.write_text(json.dumps(request.json_schema, indent=2), encoding="utf-8")

        cmd = self.build_command(resolved, schema_file, out_file)
        t0 = time.monotonic()
        try:
            rc, stdout, stderr = await run_subprocess_stdin(
                cmd,
                stdin_text=request.prompt_text,
                cwd=request.workspace_dir,
                timeout_seconds=request.timeout_seconds,
            )
            duration_ms = int((time.monotonic() - t0) * 1000)

            file_output = out_file.read_text(encoding="utf-8") if out_file.is_file() else ""
            raw_parts = []
            if file_output:
                raw_parts.append(f"--- OUTPUT FILE ---\n{file_output}")
            if stdout.strip():
                raw_parts.append(f"--- STDOUT ---\n{stdout}")
            if stderr.strip():
                raw_parts.append(f"--- STDERR ---\n{stderr}")
            raw_combined = "\n\n".join(raw_parts)

            if rc != 0 and not file_output.strip() and not stdout.strip():
                raise BackendExecutionError(
                    f"codex exited with code {rc}: {stderr.strip()[:500]}",
                    raw_output=raw_combined,
                )

            target_text = file_output if file_output.strip() else stdout
            try:
                payload: dict[str, Any] = extract_json_object(target_text)
            except BackendExecutionError as exc:
                raise BackendExecutionError(str(exc), raw_output=raw_combined) from exc
            return BackendTurnResponse(
                parsed_payload=payload,
                raw_output=raw_combined,
                duration_ms=duration_ms,
                command_summary=cmd,
                reported_model=parse_codex_banner(stderr).get("model", ""),
            )
        finally:
            schema_file.unlink(missing_ok=True)
            out_file.unlink(missing_ok=True)
