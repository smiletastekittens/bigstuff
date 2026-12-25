"""Discoverable antigravity models: `agy models` listing, its cache, doctor and pre-flight."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from bigstuff.artifacts import load_files_artifact
from bigstuff.backends import MockReviewerBackend
from bigstuff.backends.antigravity import AntigravityCliBackend, parse_agy_models
from bigstuff.config import ConsensusConfig
from bigstuff.convergence.engine import ConvergenceEngine, PreflightError

LISTING = "Fetching available models...\ngemini-4-neon-high\tGemini Neon (High)\nclaude-opus-5-5-high\tClaude Opus 5.5 (High)\n"

# A fake `agy`: `models` behaves per BIGSTUFF_TEST_AGY_MODE; every call is counted.
FAKE_AGY = r'''#!{python}
import os, sys, time
count_file = os.environ["BIGSTUFF_TEST_AGY_COUNT"]
n = int(open(count_file).read()) + 1 if os.path.exists(count_file) else 1
open(count_file, "w").write(str(n))
mode = os.environ.get("BIGSTUFF_TEST_AGY_MODE", "ok")
listing = {listing!r}
if mode == "fail" or (mode == "fail_once" and n == 1):
    sys.stderr.write("Fetching available models...\nError: timed out waiting for available models\n")
    sys.exit(1)
sys.stderr.write(listing.splitlines()[0] + "\n")
sys.stdout.write("\n".join(listing.splitlines()[1:]) + "\n")
sys.stdout.flush()
if mode == "hang":
    time.sleep(60)
'''


@pytest.fixture()
def fake_agy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    path = tmp_path / "bin" / "agy"
    path.parent.mkdir()
    path.write_text(FAKE_AGY.format(python=sys.executable, listing=LISTING), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    count = tmp_path / "agy_calls"
    monkeypatch.setenv("BIGSTUFF_TEST_AGY_COUNT", str(count))
    return path, count


def _calls(count: Path) -> int:
    return int(count.read_text()) if count.exists() else 0


def test_parse_agy_models() -> None:
    assert parse_agy_models(LISTING) == [
        ("gemini-4-neon-high", "Gemini Neon (High)"),
        ("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
    ]
    assert parse_agy_models("Fetching available models...\n\nbad id with spaces\tx\n") == []


@pytest.mark.real_list_models
def test_list_models_caches_and_falls_back(tmp_path: Path, fake_agy, monkeypatch: pytest.MonkeyPatch) -> None:
    binary, count = fake_agy
    agy = AntigravityCliBackend(binary=str(binary))
    assert [m for m, _ in agy.list_models()] == ["gemini-4-neon-high", "claude-opus-5-5-high"]
    assert agy.models_note == "" and _calls(count) == 1
    cache = tmp_path / "xdg-cache" / "bigstuff" / "agy-models.json"
    assert json.loads(cache.read_text())["models"][0] == ["gemini-4-neon-high", "Gemini Neon (High)"]
    # agy fails on every attempt: retried once, then the cached list, labelled.
    monkeypatch.setenv("BIGSTUFF_TEST_AGY_MODE", "fail")
    assert len(agy.list_models()) == 2 and _calls(count) == 3
    assert "timed out waiting for available models" in agy.models_note and "cached on" in agy.models_note
    cache.unlink()
    assert agy.list_models() == [] and "failed" in agy.models_note and "cached" not in agy.models_note


@pytest.mark.real_list_models
def test_list_models_retries_and_tolerates_a_hang(fake_agy, monkeypatch: pytest.MonkeyPatch) -> None:
    binary, count = fake_agy
    monkeypatch.setenv("BIGSTUFF_TEST_AGY_MODE", "fail_once")
    agy = AntigravityCliBackend(binary=str(binary))
    assert len(agy.list_models()) == 2 and _calls(count) == 2 and agy.models_note == ""
    # It prints the list and then doesn't exit: the printed list is used.
    monkeypatch.setenv("BIGSTUFF_TEST_AGY_MODE", "hang")
    assert len(agy.list_models(timeout_seconds=2, attempts=1)) == 2


@pytest.mark.asyncio
async def test_preflight_names_agys_gemini_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AntigravityCliBackend, "list_models", lambda self, **kw: parse_agy_models(LISTING))
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    seats = [MockReviewerBackend("claude", model_hint="claude-opus-5-5"), AntigravityCliBackend()]
    engine = ConvergenceEngine(workspace_dir=tmp_path, backends=seats, consensus_config=ConsensusConfig(), design_map=False)
    with pytest.raises(PreflightError) as err:
        await engine.run_session(load_files_artifact(["a.py"], tmp_path))
    msg = str(err.value)
    assert "Its Gemini models: gemini-4-neon-high." in msg and "claude-opus" not in msg.split("Its Gemini")[1]
    assert "[backends.antigravity] model" in msg
