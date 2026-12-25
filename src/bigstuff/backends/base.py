"""Base reviewer backend protocol, binary resolution, subprocess runner, and JSON parser."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel


class BackendExecutionError(RuntimeError):
    """Raised when a reviewer CLI fails, times out, or returns unparseable output.

    `raw_output` carries whatever the CLI printed, so callers can archive it for debugging.
    """

    def __init__(self, message: str, *, raw_output: str = "") -> None:
        super().__init__(message)
        self.raw_output = raw_output


class NoJSONOutput(BackendExecutionError):
    """The CLI finished but its answer contained no JSON object (for example, prose only)."""


NO_JSON_MARKER = "Could not extract valid JSON object from output"


@dataclass(frozen=True)
class BackendHealth:
    name: str
    available: bool
    binary_path: str = ""
    version_hint: str = ""
    detail: str = ""


@dataclass(frozen=True)
class BackendTurnRequest:
    round_number: int
    slot: str
    prompt_text: str
    json_schema: dict[str, Any]
    workspace_dir: Path
    scratch_dir: Path
    timeout_seconds: int = 300


@dataclass(frozen=True)
class BackendTurnResponse:
    parsed_payload: dict[str, Any]
    raw_output: str
    duration_ms: int
    command_summary: list[str] = field(default_factory=list)
    reported_model: str = ""  # the model the runtime says it ran, if it reports one
    # False when the runtime returned free text and the ballot was extracted from it, so the
    # schema was not enforced while the model wrote its answer (only Pydantic checked it).
    schema_enforced: bool = True
    # Problems that didn't fail the turn, as `code: detail`; the engine adds them to the report's
    # warnings with the seat's slot.
    notes: list[str] = field(default_factory=list)


class ReviewerBackend(Protocol):
    name: str
    model_hint: str
    needs_embedded_schema: bool

    async def check_health(self) -> BackendHealth: ...

    async def run_turn(self, request: BackendTurnRequest) -> BackendTurnResponse: ...


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the outermost JSON object from raw text, markdown fences, or noisy CLI stdout."""
    stripped = text.strip()
    if not stripped:
        raise BackendExecutionError("Backend returned empty output.")

    # 1. Direct parse
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown ```json ... ``` fence
    fence_matches = list(_FENCE_RE.finditer(stripped))
    for match in reversed(fence_matches):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # 3. Scan for top-level balanced JSON objects via raw_decode
    decoder = json.JSONDecoder()
    best_dict: dict[str, Any] | None = None
    idx = 0
    while True:
        brace = stripped.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(stripped, brace)
            if isinstance(obj, dict):
                if "verdict" in obj and "scores" in obj:
                    return obj
                best_dict = obj
                idx = end_pos
                continue
        except json.JSONDecodeError:
            pass
        idx = brace + 1

    if best_dict is not None:
        return best_dict

    preview = stripped[:400].replace("\n", "\\n")
    raise NoJSONOutput(f"{NO_JSON_MARKER}: {preview}")


def resolve_cli_binary(binary_name: str, override: str | None = None) -> str | None:
    """Locate a CLI binary on PATH or common user install paths (nvm, ~/.local/bin, ~/.npm-global)."""
    target = override or binary_name
    if os.path.sep in target:
        p = Path(target).expanduser()
        return str(p) if p.is_file() and os.access(p, os.X_OK) else None

    found = shutil.which(target)
    if found:
        return found

    home = Path.home()
    candidate_dirs: list[Path] = [
        home / ".local" / "bin",
        home / ".npm-global" / "bin",
        home / ".local" / "share" / "pnpm",
        home / ".bun" / "bin",
        home / ".cargo" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ]
    nvm_versions = home / ".nvm" / "versions" / "node"
    if nvm_versions.is_dir():
        for vdir in sorted(nvm_versions.iterdir(), reverse=True):
            candidate_dirs.append(vdir / "bin")

    for d in candidate_dirs:
        cand = d / target
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


async def run_subprocess_stdin(
    cmd: list[str],
    *,
    stdin_text: str,
    cwd: Path,
    timeout_seconds: int,
    env_overrides: dict[str, str] | None = None,
    env_remove_prefixes: tuple[str, ...] = (),
) -> tuple[int, str, str]:
    """Execute `cmd` asynchronously without shell interpolation, piping `stdin_text`.

    Inherited variables whose names start with one of `env_remove_prefixes` are dropped before
    `env_overrides` is applied."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(env_remove_prefixes)} if env_remove_prefixes else os.environ.copy()
    # Ensure common user binary dirs are in PATH for node-based wrapper CLIs
    binary_dir = str(Path(cmd[0]).parent)
    current_path = env.get("PATH", "")
    if binary_dir and binary_dir not in current_path.split(os.pathsep):
        env["PATH"] = f"{binary_dir}{os.pathsep}{current_path}"
    if env_overrides:
        env.update(env_overrides)

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(cwd),
        env=env,
    )
    stdout_buf = bytearray()
    stderr_buf = bytearray()

    async def _feed_stdin() -> None:
        assert proc.stdin is not None
        try:
            proc.stdin.write(stdin_text.encode("utf-8"))
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # The CLI exited without reading everything; its output says why.
        finally:
            proc.stdin.close()

    async def _drain(stream: asyncio.StreamReader | None, buf: bytearray) -> None:
        assert stream is not None
        while chunk := await stream.read(65536):
            buf.extend(chunk)

    async def _communicate() -> None:
        # Read incrementally (rather than proc.communicate) so a timeout still leaves the
        # partial output in the buffers for the failure archive.
        await asyncio.gather(
            _feed_stdin(), _drain(proc.stdout, stdout_buf), _drain(proc.stderr, stderr_buf)
        )
        await proc.wait()

    try:
        await asyncio.wait_for(_communicate(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        await _kill_process(proc)
        partial_out = stdout_buf.decode("utf-8", errors="replace")
        partial_err = stderr_buf.decode("utf-8", errors="replace")
        raw = partial_out
        if partial_err.strip():
            raw = f"{partial_out}\n\n--- STDERR ---\n{partial_err}"
        raise BackendExecutionError(
            f"Command '{cmd[0]}' timed out after {timeout_seconds}s.",
            raw_output=raw,
        ) from exc
    except BaseException:
        # Cancellation (Ctrl-C, MCP request cancelled, sibling reviewer failed): never leave
        # an agent CLI running in the background.
        await _kill_process(proc)
        raise

    assert proc.returncode is not None
    return (
        proc.returncode,
        stdout_buf.decode("utf-8", errors="replace"),
        stderr_buf.decode("utf-8", errors="replace"),
    )


async def _kill_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.kill()
    except ProcessLookupError:
        return
    try:
        await asyncio.shield(asyncio.wait_for(proc.wait(), timeout=5))
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass


async def probe_binary_version(binary_path: str) -> str:
    """Quick 5s `--version` check for `bigstuff doctor`."""
    try:
        rc, out, err = await run_subprocess_stdin(
            [binary_path, "--version"],
            stdin_text="",
            cwd=Path.cwd(),
            timeout_seconds=5,
        )
        combined = (out.strip() or err.strip()).splitlines()
        if rc == 0 and combined:
            return combined[0][:120]
    except Exception:
        pass
    return "installed"


def validate_ballot_dict(
    payload: dict[str, Any], model_cls: type[BaseModel]
) -> BaseModel:
    return model_cls.model_validate(payload)
