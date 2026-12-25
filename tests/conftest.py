"""Shared test setup: keep tests away from the real `agy models` and the user's cache."""

from __future__ import annotations

from pathlib import Path

import pytest

from bigstuff.backends.antigravity import AntigravityCliBackend


@pytest.fixture(autouse=True)
def _no_real_agy_models(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`agy models` takes seconds and needs a signed-in agy; tests that want the real lister
    mark themselves `real_list_models` (and point it at a fake agy binary)."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    if "real_list_models" in request.keywords:
        return

    def fake(self: AntigravityCliBackend, timeout_seconds: int = 60, attempts: int = 2) -> list[tuple[str, str]]:
        self.models_note = ""
        return []

    monkeypatch.setattr(AntigravityCliBackend, "list_models", fake)
