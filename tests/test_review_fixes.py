"""Regression tests for reliability, anonymity and input-safety fixes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from test_convergence_engine import DIV_ZERO, _engine, _finding, _reviewer, workspace

from bigstuff.artifacts import (
    ArtifactLoadError,
    load_files_artifact,
    load_inline_artifact,
)
from bigstuff.backends.base import BackendExecutionError, BackendTurnRequest, run_subprocess_stdin
from bigstuff.backends.claude import ClaudeCliBackend
from bigstuff.backends.mock import MockReviewerBackend
from bigstuff.convergence.ballots import Round1Ballot, Round2Ballot
from bigstuff.schemas import ReviewerSlotIdentity, to_strict_json_schema
from bigstuff.storage import SessionArchive

__all__ = ["workspace"]  # the shared fixture


def _idents() -> list[ReviewerSlotIdentity]:
    return [
        ReviewerSlotIdentity(slot=f"Reviewer {c}", short_code=c, backend=b)
        for c, b in zip("ABC", ["claude", "codex", "antigravity"], strict=True)
    ]


def _git_init(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=path, check=True)


def _git_commit(path: Path, msg: str) -> None:
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-m", msg], cwd=path, check=True, capture_output=True)


# ---------------------------------------------------------------------------
# Engine reliability (convergence)
# ---------------------------------------------------------------------------

SEATS = (("claude", "claude-opus-5-5"), ("codex", "gpt-6-luna"), ("antigravity", "gemini-3-pro"))
NAMES = ("claude", "codex", "antigravity", "anthropic", "openai", "google", "opus", "gpt-6", "gemini")
START_FILES = {"artifact_ref.json", "artifact.md", "session.json"}


def _wrap(cls, seat: MockReviewerBackend, **extra) -> MockReviewerBackend:
    """Rebuild a scripted seat as a subclass that hooks `run_turn`."""
    out = cls(seat.name, model_hint=seat.model_hint, responder=seat._responder, reported_model=seat._reported_model)
    for k, v in extra.items():
        setattr(out, k, v)
    return out


def _seats(**kw) -> list[MockReviewerBackend]:
    return [_reviewer(n, m, [_finding(DIV_ZERO)], reported=m, **kw) for n, m in SEATS]


@pytest.mark.asyncio
async def test_turn_is_retried_and_failed_attempt_is_archived(workspace: Path) -> None:
    class FlakyOnce(MockReviewerBackend):
        failed = False

        async def run_turn(self, request):  # type: ignore[override]
            if not FlakyOnce.failed:
                FlakyOnce.failed = True
                raise BackendExecutionError("flaky once", raw_output="NOT_A_BALLOT")
            return await super().run_turn(request)

    seats = _seats()
    seats[0] = _wrap(FlakyOnce, seats[0])
    eng = _engine(workspace, seats)
    eng.config = eng.config.model_copy(update={"turn_retries": 1})
    report = await eng.run_session(load_files_artifact(["src/a.py"], workspace))
    failed = list(Path(report["session_dir"]).glob("round_01/ballots/*.attempt1.failed.txt"))
    assert len(failed) == 1 and "NOT_A_BALLOT" in failed[0].read_text(encoding="utf-8")
    assert not report["degraded"]


class _Snoop(MockReviewerBackend):
    """Inspects the running session from inside each turn, as a curious reviewer could."""

    log: dict = {}

    async def run_turn(self, request: BackendTurnRequest):  # type: ignore[override]
        sdir = next((request.workspace_dir / ".bigstuff" / "sessions").iterdir())
        self.log.setdefault("layouts", []).append({str(f.relative_to(sdir)) for f in sdir.rglob("*")})
        for f in sdir.rglob("*"):
            if f.is_file():
                text = f.read_text(encoding="utf-8", errors="replace").lower()
                if any(n in text for n in NAMES):
                    self.log.setdefault("leaks", []).append(f"round {request.round_number}: {f.name}")
        header = json.loads((sdir / "session.json").read_text())
        self.log.setdefault("identities", []).append(header["identities"])
        self.log.setdefault("scratch", []).append(request.scratch_dir)
        return await super().run_turn(request)


@pytest.mark.asyncio
async def test_running_session_files_never_name_a_reviewer(workspace: Path) -> None:
    _Snoop.log = {}
    report = await _engine(workspace, [_wrap(_Snoop, s) for s in _seats()]).run_session(
        load_files_artifact(["src/a.py"], workspace))
    log = _Snoop.log
    # Mid-session: only the start-up files exist, identities are withheld, nothing names a model.
    assert log.get("leaks", []) == []
    assert all(layout <= START_FILES for layout in log["layouts"])
    assert all(ids == [] for ids in log["identities"])
    # Scratch files live outside the workspace and are removed afterwards.
    for scratch in log["scratch"]:
        assert not scratch.is_relative_to(workspace) and not scratch.exists()
    # After the session: everything was written.
    sdir = Path(report["session_dir"])
    key = json.loads((sdir / "anonymization_key.json").read_text())
    assert set(key["backend_to_slot"]) == {f"{n}:{m}" for n, m in SEATS}
    assert len(json.loads((sdir / "session.json").read_text())["identities"]) == 3
    assert len(list((sdir / "round_01" / "ballots").glob("*.raw.txt"))) == 3


def _assert_flushed(sdir: Path, status: str, n_identities: int) -> dict:
    header = json.loads((sdir / "session.json").read_text())
    assert header["status"] == status
    assert len(header["identities"]) == n_identities
    assert (sdir / "anonymization_key.json").is_file()
    return header


@pytest.mark.asyncio
async def test_cancellation_mid_session_flushes_held_files(workspace: Path) -> None:
    round2_started = asyncio.Event()

    class HangsInRound2(MockReviewerBackend):
        async def run_turn(self, request):  # type: ignore[override]
            if request.round_number == 2:
                round2_started.set()
                await asyncio.sleep(60)
            return await super().run_turn(request)

    seats = [_wrap(HangsInRound2, s) for s in _seats()]
    task = asyncio.create_task(_engine(workspace, seats).run_session(load_files_artifact(["src/a.py"], workspace)))
    await asyncio.wait_for(round2_started.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    sdir = next((workspace / ".bigstuff" / "sessions").iterdir())
    _assert_flushed(sdir, "cancelled", 3)
    assert len(list((sdir / "round_01" / "ballots").glob("*.json"))) == 3


@pytest.mark.asyncio
async def test_error_after_the_rounds_still_flushes(workspace: Path, monkeypatch) -> None:
    from bigstuff.convergence import engine as engine_mod

    def explode(*_a, **_k):
        raise RuntimeError("report bug")

    monkeypatch.setattr(engine_mod, "build_report", explode)
    with pytest.raises(RuntimeError, match="report bug"):
        await _engine(workspace, _seats()).run_session(load_files_artifact(["src/a.py"], workspace))
    sdir = next((workspace / ".bigstuff" / "sessions").iterdir())
    header = _assert_flushed(sdir, "failed", 3)
    assert "report bug" in header["error"]
    assert (sdir / "round_01" / "ballots").is_dir()


async def test_cancelled_subprocess_is_killed(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    script = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    task = asyncio.create_task(
        run_subprocess_stdin(["python3", "-c", script], stdin_text="", cwd=tmp_path, timeout_seconds=120)
    )
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text():
            break
        await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    pid = int(pid_file.read_text())
    stat = Path(f"/proc/{pid}/stat")
    # Either gone or a reaped zombie: it must not still be sleeping
    assert not stat.exists() or stat.read_text().split()[2] in ("Z", "X")


async def test_timeout_keeps_partial_output(tmp_path: Path) -> None:
    script = tmp_path / "slow.py"
    script.write_text(
        "import sys, time\n"
        "sys.stdin.read()\n"
        "print('progress-line', flush=True)\n"
        "print('warn-line', file=sys.stderr, flush=True)\n"
        "time.sleep(30)\n"
    )
    with pytest.raises(BackendExecutionError) as info:
        await run_subprocess_stdin(
            [sys.executable, str(script)], stdin_text="x" * 200_000, cwd=tmp_path, timeout_seconds=2
        )
    assert "timed out" in str(info.value)
    assert "progress-line" in info.value.raw_output
    assert "warn-line" in info.value.raw_output


# ---------------------------------------------------------------------------
# Input safety and provenance
# ---------------------------------------------------------------------------


def test_files_outside_workspace_are_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("token", encoding="utf-8")
    for pattern in (str(secret), "../secret.txt", "../*.txt"):
        with pytest.raises(ArtifactLoadError, match="outside the workspace"):
            load_files_artifact([pattern], workspace_dir=ws)


def test_file_pointer_hash_matches_bytes_on_disk(tmp_path: Path) -> None:
    raw = b"line one\r\nline two\r\n"
    (tmp_path / "crlf.md").write_bytes(raw)
    art = load_files_artifact(["crlf.md"], workspace_dir=tmp_path)
    assert art.metadata.file_pointers[0].sha256 == hashlib.sha256(raw).hexdigest()
    # Not a git repo -> nothing a pointer could resolve, so the content is snapshotted
    assert art.metadata.storage_mode == "snapshot"


def test_strict_schema_drops_keywords_strict_validators_reject() -> None:
    for cls in (Round1Ballot, Round2Ballot):
        dumped = json.dumps(to_strict_json_schema(cls))
        for kw in ('"minLength"', '"minimum"', '"maximum"', '"default"'):
            assert kw not in dumped
        # Field names that collide with keywords are untouched
        assert '"title"' in dumped


def test_claude_command_restricts_tools_and_ignores_repo_settings() -> None:
    cmd = ClaudeCliBackend().build_command("/usr/bin/claude", {"type": "object"})
    assert cmd[cmd.index("--tools") + 1] == "Read,Glob,Grep"
    assert cmd[cmd.index("--setting-sources") + 1] == "user"
    assert "--strict-mcp-config" in cmd


def test_flush_write_error_is_recorded_not_raised(tmp_path: Path) -> None:
    archive = SessionArchive(tmp_path)
    sdir = archive.init_session(
        session_id="20261220-000000-flush",
        created_at=datetime.now(timezone.utc),
        artifact=load_inline_artifact("plan", tmp_path),
        identities=_idents(),
        user_context="",
    )
    (sdir / "round_01").write_text("a file where a directory is needed")
    archive.persist_turn_failure(
        session_dir=sdir, round_number=1, slot="Reviewer A", attempt=1, error="e", raw_output=""
    )
    archive.mark_session_failed(session_dir=sdir, status="cancelled", error="Ctrl-C")  # no raise

    header = _assert_flushed(sdir, "cancelled", 3)
    assert header["error"].startswith("Ctrl-C [could not write: Reviewer_A.attempt1.failed.txt")
    listed = archive.list_sessions()
    assert listed[0]["models_hidden"] is False
