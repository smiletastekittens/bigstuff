"""Anchor checking: is the quoted text where the reviewer says it is, in what was reviewed?

Artifact anchors are looked up in `LoadedArtifact.sources`, captured at load, never in a
fresh read of the workspace. Context anchors (files the artifact doesn't show) are read from
the workspace after strict path checks. A failed anchor is never a verdict on the finding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from bigstuff.artifacts import INLINE_SOURCE_PATH, MAX_SOURCE_BYTES, LoadedArtifact
from bigstuff.paths import WORKSPACE_TOKEN, clean_path

from .ballots import Anchor

AnchorStatus = Literal[
    "verified",
    "relocated",
    "ambiguous",
    "too_short",
    "not_found",
    "uncheckable",
    "out_of_bounds",
    "not_applicable",
]
# Statuses that may propose a line match and that count as anchor evidence.
CHECKED_STATUSES: frozenset[str] = frozenset({"verified", "relocated", "ambiguous"})

VERIFY_WINDOW = 5  # lines of slack around the stated range
MIN_QUOTE_CHARS = 16  # non-whitespace characters
# A shorter quote still counts when it is the whole stated line (`import math`), down to this.
MIN_WHOLE_LINE_CHARS = 4

_BIGSTUFF_PREFIX_RE = re.compile(r"^\s*\d+ \| ?")
# The same suffixes `clean_path` strips (`:10`, `:10-12`, `:10,12`, `:10–12`, `#L3-L5`).
_LINE_SUFFIX_RE = re.compile(r"(?::|#L)\d[\d,\-–:L ]*$")
_WRAPPER_CHARS = "`'\"()[],;<>"
_WS_RUN_RE = re.compile(r"[ \t\f\v]+")


@dataclass(frozen=True)
class AnchorCheck:
    status: AnchorStatus
    path: str = ""  # cleaned repo-relative path, or "<artifact>"
    source: Literal["artifact", "context", ""] = ""
    # The lines a match proposal uses (stated lines when verified, else where it was found).
    start_line: int = 0
    end_line: int = 0
    # Where the quote was actually found (0 when not found).
    matched_start: int = 0
    matched_end: int = 0
    warning: str = ""

    @property
    def checked(self) -> bool:
        return self.status in CHECKED_STATUSES


def _norm_line(line: str) -> str:
    """Trim trailing whitespace and collapse internal runs; keep leading indentation."""
    line = line.rstrip()
    indent = len(line) - len(line.lstrip())
    return line[:indent] + _WS_RUN_RE.sub(" ", line[indent:])


def _split(text: str) -> list[str]:
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _dedent(lines: list[str]) -> list[str]:
    indents = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
    cut = min(indents) if indents else 0
    return [ln[cut:] if ln.strip() else "" for ln in lines]


def normalize_quote(quote: str) -> list[str]:
    """Quote lines after removing Bigstuff's `N | ` line-number prefix, normalized."""
    lines = [_BIGSTUFF_PREFIX_RE.sub("", raw, count=1) for raw in _split(quote)]
    out = [_norm_line(ln) for ln in lines]
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return out


def find_quote(source: str, quote_lines: list[str]) -> list[int]:
    """1-based start lines where the quote occurs in `source` (whose lines are never stripped)."""
    src = [_norm_line(ln) for ln in _split(source)]
    k = len(quote_lines)
    if k == 0:
        return []
    if k == 1:
        needle = quote_lines[0].strip()
        return [i + 1 for i, ln in enumerate(src) if needle in ln]
    want = _dedent(quote_lines)
    exact = [i + 1 for i in range(len(src) - k + 1) if _dedent(src[i : i + k]) == want]
    if exact:
        return exact
    # A span copied from partway into its first line, or stopping partway through its last:
    # interior lines must still match whole; the first must end, and the last start, the
    # corresponding source line.
    first, last = quote_lines[0].strip(), quote_lines[-1].strip()
    inner = _dedent(quote_lines[1:-1]) if k > 2 else []
    out = []
    for i in range(len(src) - k + 1):
        if not (first and src[i].rstrip().endswith(first) and src[i + k - 1].lstrip().startswith(last)):
            continue
        if k > 2 and _dedent(src[i + 1 : i + k - 1]) != inner:
            continue
        out.append(i + 1)
    return out


def _whole_stated_line(anchor: Anchor, text: str, variants: list[list[str]]) -> int:
    """The stated line, when a one-line quote is that whole line (however short); else 0.

    A short fragment could match almost anywhere, so it can't verify on its own; a whole line
    at the exact stated position is specific enough."""
    if anchor.start_line != anchor.end_line or anchor.start_line < 1:
        return 0
    src = _split(text)
    if anchor.start_line > len(src):
        return 0
    line = _norm_line(src[anchor.start_line - 1]).strip()
    for variant in variants:
        if len(variant) == 1 and variant[0].strip() == line and len("".join(line.split())) >= MIN_WHOLE_LINE_CHARS:
            return anchor.start_line
    return 0


def _locate(anchor: Anchor, text: str, variants: list[list[str]], base: dict) -> AnchorCheck:
    """Check the quote; the first variant that is found wins."""
    quote_lines = variants[0]
    if sum(len("".join(ln.split())) for ln in quote_lines) < MIN_QUOTE_CHARS:
        whole = _whole_stated_line(anchor, text, variants)
        if whole:
            return AnchorCheck(
                status="verified", start_line=whole, end_line=whole, matched_start=whole, matched_end=whole, **base
            )
        return AnchorCheck(status="too_short", **base)
    starts: list[int] = []
    for variant in variants:
        starts = find_quote(text, variant)
        if starts:
            quote_lines = variant
            break
    if not starts:
        return AnchorCheck(status="not_found", **base)
    k = len(quote_lines)
    lo, hi = anchor.start_line - VERIFY_WINDOW, anchor.end_line + VERIFY_WINDOW
    near = [s for s in starts if s <= hi and s + k - 1 >= lo]
    if near:
        s = min(near, key=lambda x: abs(x - anchor.start_line))
        return AnchorCheck(
            status="verified", start_line=anchor.start_line, end_line=anchor.end_line,
            matched_start=s, matched_end=s + k - 1, **base,
        )
    s = min(starts, key=lambda x: (abs(x - anchor.start_line), x))
    return AnchorCheck(
        status="relocated" if len(starts) == 1 else "ambiguous",
        start_line=s, end_line=s + k - 1, matched_start=s, matched_end=s + k - 1, **base,
    )


def _path_violation(raw: str) -> bool:
    """Forms rejected outright, before `clean_path` could silently rewrite them: wrapper
    punctuation, absolute or drive paths, `..`, line suffixes and a workspace prefix."""
    p = raw.strip().replace("\\", "/")
    if p[:1] in _WRAPPER_CHARS or p[-1:] in _WRAPPER_CHARS:
        return True
    return (
        p.startswith("/")
        or bool(re.match(r"^[A-Za-z]:", p))
        or ".." in p.split("/")
        or bool(_LINE_SUFFIX_RE.search(p))
        or p.startswith(WORKSPACE_TOKEN)
    )


def _out_of_bounds(path: str, why: str) -> AnchorCheck:
    return AnchorCheck(
        status="out_of_bounds",
        path=path,
        warning=f"anchor path {path!r} rejected ({why}); a reviewer may have been steered by injected text",
    )


def resolve_anchor_path(anchor: Anchor, artifact: LoadedArtifact) -> str | AnchorCheck:
    """The cleaned path of an artifact or context anchor, or an out_of_bounds result."""
    raw = anchor.path.strip()
    if raw == INLINE_SOURCE_PATH:
        if INLINE_SOURCE_PATH not in artifact.sources:
            return _out_of_bounds(raw, "'<artifact>' names pasted input, and this artifact has none")
        return INLINE_SOURCE_PATH
    if _path_violation(raw):
        return _out_of_bounds(raw, "absolute, '..', a :line suffix or a workspace prefix")
    cleaned = clean_path(raw)
    if cleaned is None:
        return _out_of_bounds(raw, "not a usable repository path")
    return cleaned


def check_anchor(anchor: Anchor, artifact: LoadedArtifact, workspace_dir: Path) -> AnchorCheck:
    if anchor.scope == "global":
        return AnchorCheck(status="not_applicable")
    resolved = resolve_anchor_path(anchor, artifact)
    if isinstance(resolved, AnchorCheck):
        return resolved
    path = resolved
    if anchor.scope == "section":
        return AnchorCheck(status="not_applicable", path=path)

    verbatim = normalize_quote(anchor.quote)
    if path in artifact.sources:
        text = artifact.sources[path]
        base = {"path": path, "source": "artifact"}
        if text is None:
            return AnchorCheck(status="uncheckable", **base)
        return _locate(anchor, text, [verbatim], base)

    # A context anchor: a workspace file the artifact doesn't show.
    ws = workspace_dir.resolve()
    try:
        target = (ws / path).resolve()
    except (OSError, RuntimeError):
        return _out_of_bounds(path, "could not be resolved")
    if not target.is_relative_to(ws):
        return _out_of_bounds(path, "resolves outside the workspace")
    rel_parts = target.relative_to(ws).parts
    if rel_parts and rel_parts[0] in (".git", ".bigstuff"):
        return _out_of_bounds(path, "inside .git or .bigstuff")
    base = {"path": path, "source": "context"}
    if not target.exists():
        return AnchorCheck(status="not_found", **base)
    if not target.is_file():
        return AnchorCheck(status="uncheckable", **base)
    try:
        if target.stat().st_size > MAX_SOURCE_BYTES:
            return AnchorCheck(status="uncheckable", **base)
        data = target.read_bytes()
    except OSError:
        return AnchorCheck(status="uncheckable", **base)
    if b"\0" in data:
        return AnchorCheck(status="uncheckable", **base)
    return _locate(anchor, data.decode("utf-8", errors="replace"), [verbatim], base)
