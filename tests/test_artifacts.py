"""Tests for artifact loaders (files/globs, inline) and prompt archiving."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bigstuff.artifacts import ArtifactLoadError, load_files_artifact
from bigstuff.convergence.prompts import build_round1_prompt
from bigstuff.schemas import ReviewerSlotIdentity


def test_load_files_and_glob(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    plan_file = tmp_path / "docs" / "architecture_plan.md"
    plan_file.write_text("# Caching Plan\n\nUse Redis for session tokens.\n", encoding="utf-8")

    loaded = load_files_artifact(["docs/*.md"], workspace_dir=tmp_path)
    assert loaded.metadata.source_paths == ["docs/architecture_plan.md"]
    assert "  1 | # Caching Plan" in loaded.content


def test_file_pointers_in_git_and_snapshot_when_dirty(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)

    plan = tmp_path / "plan.md"
    plan.write_text("# Plan\nShip it.\n", encoding="utf-8")
    subprocess.run(["git", "add", "plan.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    file_art = load_files_artifact(["plan.md"], workspace_dir=tmp_path)
    assert file_art.metadata.storage_mode == "pointer"
    assert file_art.metadata.git_dirty_worktree is False
    assert file_art.metadata.file_pointers[0].git_blob_sha != ""
    assert file_art.metadata.file_pointers[0].git_dirty is False

    # Uncommitted content can't be resolved from a pointer later, so it is snapshotted.
    plan.write_text("# Plan\nShip it later.\n", encoding="utf-8")
    dirty = load_files_artifact(["plan.md"], workspace_dir=tmp_path)
    assert dirty.metadata.storage_mode == "snapshot" and dirty.metadata.file_pointers[0].git_dirty is True

    with pytest.raises(ArtifactLoadError):
        load_files_artifact(["missing.md"], workspace_dir=tmp_path)


def test_pointer_storage_skips_artifact_md_elides_prompts_and_gitignores_index(tmp_path: Path) -> None:
    from bigstuff.storage import SessionArchive

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)

    plan_md = tmp_path / "plan.md"
    unique_secret_line = "UNIQUE_PLAN_BODY_SENTINEL_987654321"
    plan_md.write_text(f"# Plan\n{unique_secret_line}\n", encoding="utf-8")
    subprocess.run(["git", "add", "plan.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "add plan"], cwd=tmp_path, check=True, capture_output=True)

    art = load_files_artifact(["plan.md"], workspace_dir=tmp_path)
    archive = SessionArchive(tmp_path)
    ident = ReviewerSlotIdentity(slot="Reviewer A", short_code="A", backend="claude")
    sdir = archive.init_session(
        session_id="20261219-000000-ptrtest",
        created_at=datetime.now(timezone.utc),
        artifact=art,
        identities=[ident],
        user_context="",
    )

    # .bigstuff/.gitignore ignores only tmp/ (the rest of the archive is committed)
    gi = (tmp_path / ".bigstuff" / ".gitignore").read_text(encoding="utf-8")
    assert "tmp/" in gi
    assert "index.jsonl" not in gi
    assert json.loads((sdir / "artifact_ref.json").read_text())["workspace_dir"] == "."
    assert json.loads((sdir / "session.json").read_text())["workspace_dir"] == "."

    # Pointer mode writes artifact_ref.json, NOT artifact.md
    assert (sdir / "artifact_ref.json").is_file()
    assert not (sdir / "artifact.md").exists()

    # Prompt archive elides the embedded artifact text instead of duplicating it per reviewer/round
    prompt = build_round1_prompt(slot="Reviewer A", artifact=art)
    assert unique_secret_line in prompt  # sent in-memory to CLI
    archive.persist_turn_record(
        session_dir=sdir,
        round_number=1,
        slot="Reviewer A",
        prompt_text=prompt,
        raw_output="{}",
        record={"verdict": "APPROVE", "summary": "LGTM", "findings": []},
        artifact=art,
    )
    prompt_path = sdir / "round_01" / "ballots" / "Reviewer_A.prompt.md"
    assert not prompt_path.exists()  # held in memory until the session ends
    archive.mark_session_failed(session_dir=sdir, status="cancelled", error="test")
    saved_prompt = prompt_path.read_text(encoding="utf-8")
    assert unique_secret_line not in saved_prompt
    assert "artifact_ref.json" in saved_prompt
