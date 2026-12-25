"""The session archive: `.bigstuff/sessions/<session_id>/`, written anonymity-first."""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from bigstuff.artifacts import LoadedArtifact
from bigstuff.paths import WORKSPACE_TOKEN
from bigstuff.schemas import ReviewerSlotIdentity, reviewer_labels

ARCHIVE_FORMAT = 3  # 3: convergence sessions only
GITIGNORE_START = "# >>> bigstuff (managed block: rewritten by bigstuff)"
GITIGNORE_END = "# <<< bigstuff"
GITIGNORE_BLOCK = (
    f"{GITIGNORE_START}\n# Transient subprocess scratch files\ntmp/\n{GITIGNORE_END}\n"
)
CONVERGENCE_PROTOCOL = "convergence"


def _abs_pattern(root: str) -> re.Pattern[str]:
    return re.compile(re.escape(root) + r"(?![\w.\-])")


def portable_text(text: str, root: str) -> str:
    """Replace the absolute workspace path in archived text with `<workspace>`."""
    if not root.startswith("/") or root == "/":
        return text
    return _abs_pattern(root).sub(WORKSPACE_TOKEN, text)


def portable_json(obj: Any, root: str) -> Any:
    """Make every string in a JSON value workspace-relative (`.` for the root itself)."""
    if not root.startswith("/") or root == "/":
        return obj
    if isinstance(obj, str):
        if obj == root:
            return "."
        if obj.startswith(root + "/"):
            return _abs_pattern(root).sub(WORKSPACE_TOKEN, obj[len(root) + 1 :])
        return _abs_pattern(root).sub(WORKSPACE_TOKEN, obj)
    if isinstance(obj, list):
        return [portable_json(v, root) for v in obj]
    if isinstance(obj, dict):
        return {k: portable_json(v, root) for k, v in obj.items()}
    return obj


def _json_text(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


class SessionHeader(BaseModel):
    """Metadata saved immediately when a session starts (`session.json`)."""

    session_id: str
    created_at: datetime
    workspace_dir: str
    user_context: str = ""
    identities: list[ReviewerSlotIdentity]
    artifact: dict[str, Any]
    status: str = "running"
    error: str = ""
    completed_at: datetime | None = None
    protocol: str = CONVERGENCE_PROTOCOL


def generate_session_id(now: datetime | None = None) -> str:
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    suffix = secrets.token_hex(3)
    return f"{ts}-{suffix}"


def _session_labels(identities: list[dict[str, Any]]) -> list[str]:
    """Display labels for a stored session's reviewers."""
    idents = [ReviewerSlotIdentity.model_validate(i) for i in identities]
    labels = reviewer_labels(idents)
    return [labels[i.reviewer_id] for i in idents]


class SessionArchive:
    """Manages `.bigstuff/` immutable per-round artifacts and attribution keys.

    Design invariant: `.bigstuff/sessions/<session_id>/` files are never deleted or truncated. Paths are
    stored relative to the workspace (`<workspace>` in archived prose), so the archive can be
    committed and shared; loaders make them absolute again. Only `.bigstuff/tmp/` is ignored.

    Anonymity invariant: reviewers can read the workspace, so while a session runs its
    directory holds nothing that maps a slot to a model. Only the artifact files and a
    placeholder `session.json` (no identities) are written at start; ballots, raw CLI output,
    failed attempts, round summaries and the anonymization key are held in memory and written
    when the session finishes (`finalize_convergence_session`) or ends early (`mark_session_failed`).
    A hard crash (kill -9, power loss) therefore loses that session's round files.
    """

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.root_dir = self.workspace_dir / ".bigstuff"
        self.sessions_dir = self.root_dir / "sessions"
        self.tmp_dir = self.root_dir / "tmp"
        self._root = str(self.workspace_dir)
        # session_dir -> files to write when the session ends, in order.
        # A held text may be a callable, rendered at flush time (identities learn their
        # reported model during the session).
        self._pending: dict[Path, list[tuple[Path, str | Callable[[], str]]]] = {}

    def _write_or_hold(self, session_dir: Path, path: Path, text: str) -> None:
        held = self._pending.get(session_dir.resolve())
        if held is None:
            # Not a session this archive started (or already ended): write through.
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        else:
            held.append((path, text))

    def _flush_held(self, session_dir: Path) -> list[str]:
        """Write every held file; one failed write does not stop the rest.

        Returns one message per file that could not be written (empty when all succeeded).
        """
        errors: list[str] = []
        for path, text in self._pending.pop(session_dir.resolve(), []):
            try:
                rendered = text() if callable(text) else text
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(rendered, encoding="utf-8")
            except OSError as exc:
                errors.append(f"{path.name}: {exc}")
        return errors

    def ensure_dirs(self) -> None:
        fresh = not self.sessions_dir.exists()
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.sync_gitignore()
        tmp_gitignore = self.tmp_dir / ".gitignore"
        if not tmp_gitignore.exists():
            tmp_gitignore.write_text("*\n", encoding="utf-8")
        marker = self.root_dir / "format.json"
        if fresh and not marker.exists():
            marker.write_text(_json_text({"archive_format": ARCHIVE_FORMAT}), encoding="utf-8")

    def sync_gitignore(self) -> bool:
        """Create or refresh the managed block in `.bigstuff/.gitignore`. Returns True if written."""
        path = self.root_dir / ".gitignore"
        if not path.exists():
            self.root_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(GITIGNORE_BLOCK, encoding="utf-8")
            return True
        text = path.read_text(encoding="utf-8")
        start, end = text.find(GITIGNORE_START), text.find(GITIGNORE_END)
        if start == -1 or end <= start:
            return False
        end_line = text.find("\n", end)
        tail = text[end_line + 1 :] if end_line != -1 else ""
        new = text[:start] + GITIGNORE_BLOCK + tail
        if new == text:
            return False
        path.write_text(new, encoding="utf-8")
        return True

    def init_session(
        self,
        *,
        session_id: str,
        created_at: datetime,
        artifact: LoadedArtifact,
        identities: list[ReviewerSlotIdentity],
        user_context: str,
    ) -> Path:
        self.ensure_dirs()
        sdir = self.sessions_dir / session_id
        sdir.mkdir(parents=True, exist_ok=False)

        # Always save compact pointer/reference manifest (filepaths, commit/blob SHAs)
        (sdir / "artifact_ref.json").write_text(
            _json_text(portable_json(artifact.metadata.model_dump(mode="json"), self._root)),
            encoding="utf-8",
        )
        # Only write full artifact.md when input is ephemeral inline/stdin or explicit snapshot mode
        if artifact.metadata.storage_mode == "snapshot":
            (sdir / "artifact.md").write_text(artifact.content, encoding="utf-8")

        header = SessionHeader(
            session_id=session_id,
            created_at=created_at,
            workspace_dir=str(self.workspace_dir),
            user_context=user_context,
            identities=identities,
            artifact=artifact.metadata.model_dump(mode="json"),
            status="running",
        )
        # Placeholder without identities, so a running session is listed but not unmasked.
        placeholder = header.model_copy(update={"identities": []})
        (sdir / "session.json").write_text(self._header_text(placeholder), encoding="utf-8")

        def _key_text() -> str:
            key = {
                "session_id": session_id,
                "slot_to_backend": {i.slot: i.reviewer_id for i in identities},
                "backend_to_slot": {i.reviewer_id: i.slot for i in identities},
                "identities": [i.model_dump(mode="json") for i in identities],
            }
            return _json_text(portable_json(key, self._root))

        def _session_text() -> str:
            return self._header_text(header.model_copy(update={"identities": list(identities)}))

        self._pending[sdir.resolve()] = [
            (sdir / "session.json", _session_text),
            (sdir / "anonymization_key.json", _key_text),
        ]
        return sdir

    def _header_text(self, header: SessionHeader) -> str:
        return _json_text(portable_json(header.model_dump(mode="json"), self._root))

    def _model_text(self, model: BaseModel) -> str:
        return _json_text(portable_json(model.model_dump(mode="json"), self._root))

    def persist_turn_record(
        self,
        *,
        session_dir: Path,
        round_number: int,
        slot: str,
        prompt_text: str,
        raw_output: str,
        record: BaseModel | dict[str, Any],
        artifact: LoadedArtifact | None = None,
    ) -> None:
        """Prompt, raw output and parsed turn record, held until the session ends (anonymity)."""
        ballots_dir = session_dir / f"round_{round_number:02d}" / "ballots"
        safe_slot = slot.replace(" ", "_")

        archived_prompt = prompt_text
        if artifact is not None:
            needle = artifact.content.strip()
            if needle and needle in archived_prompt:
                meta = artifact.metadata
                if meta.storage_mode == "pointer":
                    ref_detail = (
                        f"commit={meta.git_head_commit[:12] or 'n/a'}, "
                        f"paths={meta.source_paths}, "
                        f"sha256={meta.sha256[:12]}"
                    )
                    placeholder = (
                        f"[Artifact content elided from prompt archive — referenced via "
                        f"../../artifact_ref.json ({ref_detail})]"
                    )
                else:
                    placeholder = (
                        f"[Artifact content elided from prompt archive — stored once in "
                        f"../../artifact.md (sha256={meta.sha256[:12]})]"
                    )
                archived_prompt = archived_prompt.replace(needle, placeholder)

        self._write_or_hold(
            session_dir,
            ballots_dir / f"{safe_slot}.prompt.md",
            portable_text(archived_prompt, self._root),
        )
        # Raw CLI output is kept verbatim; the parsed ballot is stored workspace-relative.
        self._write_or_hold(session_dir, ballots_dir / f"{safe_slot}.raw.txt", raw_output)
        record_text = (
            self._model_text(record)
            if isinstance(record, BaseModel)
            else _json_text(portable_json(record, self._root))
        )
        self._write_or_hold(session_dir, ballots_dir / f"{safe_slot}.json", record_text)

    def persist_session_file(self, *, session_dir: Path, relative_path: str, text: str) -> None:
        """Write a file under the session, held until the session ends like every round file."""
        self._write_or_hold(session_dir, session_dir / relative_path, portable_text(text, self._root))

    def finalize_convergence_session(
        self,
        *,
        session_dir: Path,
        report: dict[str, Any],
        report_markdown: str,
        status: str,
        completed_at: datetime,
    ) -> tuple[Path, Path]:
        """Flush held files, then write a convergence report.json/report.md and close session.json."""
        write_errors = self._flush_held(session_dir)
        if write_errors:
            raise OSError(f"Could not write session files: {'; '.join(write_errors)}")
        report_json_path = session_dir / "report.json"
        report_md_path = session_dir / "report.md"
        report_json_path.write_text(_json_text(portable_json(report, self._root)), encoding="utf-8")
        report_md_path.write_text(portable_text(report_markdown, self._root), encoding="utf-8")
        session_json_path = session_dir / "session.json"
        if session_json_path.exists():
            header_data = json.loads(session_json_path.read_text(encoding="utf-8"))
            header_data["status"] = status
            header_data["completed_at"] = completed_at.isoformat()
            session_json_path.write_text(_json_text(header_data), encoding="utf-8")
        return report_md_path, report_json_path

    def persist_turn_failure(
        self,
        *,
        session_dir: Path,
        round_number: int,
        slot: str,
        attempt: int,
        error: str,
        raw_output: str,
    ) -> Path:
        """Keep the raw output and error of a failed reviewer attempt for debugging."""
        ballots_dir = session_dir / f"round_{round_number:02d}" / "ballots"
        path = ballots_dir / f"{slot.replace(' ', '_')}.attempt{attempt}.failed.txt"
        self._write_or_hold(
            session_dir,
            path,
            f"--- ERROR ---\n{portable_text(error, self._root)}\n\n--- RAW OUTPUT ---\n{raw_output}\n",
        )
        return path

    def mark_session_failed(self, *, session_dir: Path, status: str, error: str) -> None:
        """Record that a session ended without a report (so it never stays 'running').

        Called from exception handlers, so it never raises: write failures are appended to
        the recorded error instead of replacing the exception being handled.
        """
        write_errors = self._flush_held(session_dir)
        if write_errors:
            error = f"{error} [could not write: {'; '.join(write_errors)}]"
        session_json_path = session_dir / "session.json"
        try:
            header_data = json.loads(session_json_path.read_text(encoding="utf-8"))
            header_data["status"] = status
            header_data["error"] = portable_text(error, self._root)
            header_data["completed_at"] = datetime.now(timezone.utc).isoformat()
            session_json_path.write_text(
                json.dumps(header_data, indent=2) + "\n", encoding="utf-8"
            )
        except (OSError, ValueError):
            pass

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Finished and running sessions, newest first. Sessions without a convergence report
        or a session header (older archives) are skipped."""
        if not self.sessions_dir.exists():
            return []
        out: list[dict[str, Any]] = []
        for sdir in sorted(self.sessions_dir.iterdir(), reverse=True):
            if not sdir.is_dir():
                continue
            report_path = sdir / "report.json"
            session_path = sdir / "session.json"
            try:
                if report_path.is_file():
                    data = json.loads(report_path.read_text(encoding="utf-8"))
                    if data.get("protocol") != CONVERGENCE_PROTOCOL:
                        continue
                    header = json.loads(session_path.read_text(encoding="utf-8")) if session_path.is_file() else {}
                    labels = _session_labels(header.get("identities") or [])
                    out.append(
                        {
                            "session_id": data["session_id"],
                            "created_at": data["created_at"],
                            "status": data["outcome"],
                            "verdict": data["verdict"],
                            "rounds_completed": data["rounds_completed"],
                            "artifact_title": data["artifact"]["title"],
                            "families": (data.get("panel") or {}).get("families", []),
                            "models": labels or [s["label"] for s in data.get("seats", [])],
                            "models_hidden": False,
                            "work": len(data.get("work") or []),
                            "attention": data.get("attention_count", 0),
                            "session_dir": str(sdir),
                        }
                    )
                elif session_path.is_file():
                    data = json.loads(session_path.read_text(encoding="utf-8"))
                    if data.get("protocol", CONVERGENCE_PROTOCOL) != CONVERGENCE_PROTOCOL:
                        continue
                    out.append(
                        {
                            "session_id": data["session_id"],
                            "created_at": data["created_at"],
                            "status": data.get("status", "incomplete"),
                            "error": data.get("error", ""),
                            "verdict": "PENDING",
                            "rounds_completed": 0,
                            "artifact_title": data["artifact"]["title"],
                            "families": [],
                            "models": _session_labels(data.get("identities") or []),
                            # A running session withholds identities until it ends. One left
                            # 'running' with no live process means the process was killed.
                            "models_hidden": data.get("status") == "running",
                            "work": 0,
                            "attention": 0,
                            "session_dir": str(sdir),
                        }
                    )
            except (OSError, ValueError, KeyError):
                continue
            if len(out) >= limit:
                break
        return out

    def load_session_bundle(self, session_id: str, include_rounds: bool = True) -> dict[str, Any]:
        """A session's report (as stored: paths are workspace-relative), header and round states."""
        sdir = self.sessions_dir / session_id
        if not sdir.is_dir():
            raise FileNotFoundError(f"Session directory not found: {sdir}")
        bundle: dict[str, Any] = {"session_id": session_id, "session_dir": str(sdir)}
        for name, key in (("report.json", "report"), ("session.json", "session")):
            if (sdir / name).is_file():
                bundle[key] = json.loads((sdir / name).read_text(encoding="utf-8"))
        if include_rounds:
            bundle["rounds"] = [
                {
                    "round_dir": str(rdir),
                    "state_path": str(rdir / "state.json"),
                    "snapshot": json.loads((rdir / "state.json").read_text(encoding="utf-8")),
                }
                for rdir in sorted(sdir.glob("round_*"))
                if (rdir / "state.json").is_file()
            ]
        return bundle
