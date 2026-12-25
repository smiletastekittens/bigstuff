"""Artifact loaders: files or pasted text, with file and git commit/blob pointers."""

from __future__ import annotations

import glob
import hashlib
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from bigstuff.schemas import ArtifactMetadataModel, FilePointer



class ArtifactLoadError(RuntimeError):
    """Raised when an input artifact cannot be resolved or is empty."""


MAX_SOURCE_BYTES = 1024 * 1024
INLINE_SOURCE_PATH = "<artifact>"  # the path anchors use for stdin/inline artifacts



@dataclass(frozen=True)
class LoadedArtifact:
    metadata: ArtifactMetadataModel
    content: str
    # Raw text of every file the artifact shows, captured at load time. Anchors are checked
    # against these buffers, never against a fresh read of the workspace.
    # Repository-relative path -> text, or None when the file can't be checked (binary or
    # over MAX_SOURCE_BYTES).
    sources: dict[str, str | None] = field(default_factory=dict)
    # Artifact files no reviewer could read as text: binary, or over MAX_SOURCE_BYTES.
    skipped: list[str] = field(default_factory=list)


def _source_text(data: bytes | None) -> str | None:
    """Text for an anchor buffer, or None for binary or oversized content."""
    if data is None or len(data) > MAX_SOURCE_BYTES or b"\0" in data:
        return None
    return _decode(data)


def _format_with_line_numbers(text: str) -> str:
    lines = text.splitlines()
    width = max(3, len(str(len(lines))))
    return "\n".join(f"{idx:>{width}} | {line}" for idx, line in enumerate(lines, start=1))


def _run_git(workspace_dir: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(workspace_dir),
        text=True,
        capture_output=True,
        check=False,
    )


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _inspect_git_repo(workspace_dir: Path) -> tuple[bool, str, str]:
    """Return (is_git_repo, branch_name, head_commit_sha)."""
    check = _run_git(workspace_dir, ["rev-parse", "--is-inside-work-tree"])
    if check.returncode != 0:
        return (False, "", "")
    head_proc = _run_git(workspace_dir, ["rev-parse", "--verify", "HEAD"])
    head_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
    branch_proc = _run_git(workspace_dir, ["rev-parse", "--abbrev-ref", "HEAD"])
    branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else ""
    return (True, branch, head_sha)


def _build_file_pointer(
    fpath: Path,
    rel_label: str,
    data: bytes,
    workspace_dir: Path,
    in_git: bool,
) -> FilePointer:
    """Pointer for a working-tree file; hashes the exact bytes on disk."""
    file_sha = hashlib.sha256(data).hexdigest()
    line_count = len(_decode(data).splitlines())
    blob_sha = ""
    dirty = False
    if in_git:
        blob_proc = _run_git(workspace_dir, ["hash-object", "--", str(fpath)])
        if blob_proc.returncode == 0:
            blob_sha = blob_proc.stdout.strip()
        status_proc = _run_git(workspace_dir, ["status", "--porcelain", "--", str(fpath)])
        if status_proc.returncode == 0:
            dirty = bool(status_proc.stdout.strip())
    return FilePointer(
        path=rel_label,
        sha256=file_sha,
        line_count=line_count,
        git_blob_sha=blob_sha,
        git_dirty=dirty,
    )


def _finalize_artifact(
    *,
    content: str,
    source_kind: Literal["files", "inline"],
    storage_mode: Literal["pointer", "snapshot"],
    title: str,
    workspace_dir: Path,
    source_paths: list[str] | None = None,
    file_pointers: list[FilePointer] | None = None,
    git_branch: str = "",
    git_head_commit: str = "",
    git_dirty_worktree: bool = False,
) -> LoadedArtifact:
    stripped = content.strip()
    if not stripped:
        raise ArtifactLoadError("Resolved artifact content is empty.")
    digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
    lines = stripped.splitlines()
    meta = ArtifactMetadataModel(
        source_kind=source_kind,
        storage_mode=storage_mode,
        title=title,
        workspace_dir=str(workspace_dir.resolve()),
        source_paths=source_paths or [],
        file_pointers=file_pointers or [],
        git_branch=git_branch,
        git_head_commit=git_head_commit,
        git_dirty_worktree=git_dirty_worktree,
        char_count=len(stripped),
        line_count=len(lines),
        sha256=digest,
    )
    return LoadedArtifact(metadata=meta, content=stripped + "\n")


def load_files_artifact(
    patterns: list[str],
    workspace_dir: Path,
    title: str = "",
    save_snapshot: bool = False,
) -> LoadedArtifact:
    """Resolve file paths or globs into in-memory review text backed by file/git pointers.

    Every matched file must live inside `workspace_dir`: reviewers can only verify claims
    against the workspace, and the MCP tool must not be usable to read arbitrary files.
    """
    workspace_dir = workspace_dir.resolve()
    resolved_files: list[Path] = []
    seen: set[Path] = set()

    for pattern in patterns:
        candidate = Path(pattern)
        full_pattern = str(workspace_dir / pattern) if not candidate.is_absolute() else pattern
        matches = sorted(Path(p).resolve() for p in glob.glob(full_pattern, recursive=True))
        if not matches and (workspace_dir / pattern).exists():
            matches = [(workspace_dir / pattern).resolve()]
        if not matches:
            raise ArtifactLoadError(f"No files matched path or pattern: {pattern}")

        for match in matches:
            if not match.is_relative_to(workspace_dir):
                raise ArtifactLoadError(
                    f"'{match}' is outside the workspace {workspace_dir}. "
                    "Point the workspace at the repository that contains it."
                )
            if match.is_file() and match not in seen:
                seen.add(match)
                resolved_files.append(match)

    if not resolved_files:
        raise ArtifactLoadError("Matched paths contained no readable regular files.")

    in_git, git_branch, git_head = _inspect_git_repo(workspace_dir)

    sections: list[str] = []
    rel_labels: list[str] = []
    pointers: list[FilePointer] = []
    raw_concat: list[str] = []
    sources_data: dict[str, bytes] = {}

    for fpath in resolved_files:
        rel = str(fpath.relative_to(workspace_dir))
        rel_labels.append(rel)
        data = fpath.read_bytes()
        text = _decode(data)
        raw_concat.append(text)
        sources_data[rel] = data
        pointers.append(_build_file_pointer(fpath, rel, data, workspace_dir, in_git))
        numbered = _format_with_line_numbers(text)
        sections.append(f"### File: `{rel}`\n\n```text\n{numbered}\n```")

    # The same bytes the prompt shows, read once (no window for the file to change between).
    sources: dict[str, str | None] = {rel: _source_text(d) for rel, d in sources_data.items()}
    computed_title = title or (
        rel_labels[0] if len(rel_labels) == 1 else f"{len(rel_labels)} files ({rel_labels[0]}, ...)"
    )
    any_dirty = any(p.git_dirty for p in pointers)
    # A pointer is only reproducible if every file is committed; otherwise keep a copy.
    reproducible = in_git and bool(git_head) and not any_dirty
    loaded = _finalize_artifact(
        content="\n\n".join(sections),
        source_kind="files",
        storage_mode="pointer" if reproducible and not save_snapshot else "snapshot",
        title=computed_title,
        workspace_dir=workspace_dir,
        source_paths=rel_labels,
        file_pointers=pointers,
        git_branch=git_branch,
        git_head_commit=git_head,
        git_dirty_worktree=any_dirty,
    )
    unreadable = sorted(rel for rel, text in sources.items() if text is None)
    return replace(loaded, sources=sources, skipped=unreadable)


def load_inline_artifact(
    text: str,
    workspace_dir: Path,
    title: str = "Inline Artifact",
) -> LoadedArtifact:
    """Wrap raw inline or stdin text (stored as snapshot since no file/commit pointer exists)."""
    workspace_dir = workspace_dir.resolve()
    if not text.strip():
        raise ArtifactLoadError("Inline/stdin artifact text is empty.")
    _, git_branch, git_head = _inspect_git_repo(workspace_dir)
    numbered = _format_with_line_numbers(text)
    body = f"### {title}\n\n```text\n{numbered}\n```"
    loaded = _finalize_artifact(
        content=body,
        source_kind="inline",
        storage_mode="snapshot",
        title=title,
        workspace_dir=workspace_dir,
        git_branch=git_branch,
        git_head_commit=git_head,
    )
    return replace(loaded, sources={INLINE_SOURCE_PATH: text})
