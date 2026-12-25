"""Repository-relative path normalization shared by the review core."""

from __future__ import annotations

import posixpath
import re

WORKSPACE_TOKEN = "<workspace>"  # stands for the absolute workspace path in archived text

_LINES_SUFFIX_RE = re.compile(r"(?::|#L)\d[\d,\-–L ]*$")
_MULTI_SLASH_RE = re.compile(r"/{2,}")


def clean_path(raw: str, workspace_abs: str = "") -> str | None:
    """Normalize one path to a repo-relative POSIX path, or None if it must not be used.

    Every check runs on the fully normalized path, so `.//x`, `a/../../x` and `//x`
    cannot slip past the absolute-path, `..`, `.bigstuff/` and `.git/` guards.
    """
    p = raw.strip()
    if not p or "|" in p or any(ord(c) < 32 or ord(c) == 127 for c in p):
        return None
    p = p.strip("`'\"()[],;")
    if p.startswith(WORKSPACE_TOKEN + "/"):
        p = p[len(WORKSPACE_TOKEN) + 1 :]
    p = p.strip("<>").replace("\\", "/")
    p = _LINES_SUFFIX_RE.sub("", p).strip()
    p = _MULTI_SLASH_RE.sub("/", p)
    if not p:
        return None
    if p.startswith("/"):
        root = _MULTI_SLASH_RE.sub("/", workspace_abs).rstrip("/")
        if not (root.startswith("/") and p.startswith(root + "/")):
            return None
        p = p[len(root) + 1 :]
    if ".." in p.split("/"):
        return None
    p = posixpath.normpath(p)
    parts = p.split("/")
    if p in ("", ".") or p.startswith("/") or parts[0] in (".bigstuff", ".git"):
        return None
    return p


def sanitize_model_files(files: list[str], workspace_abs: str = "") -> list[str]:
    """Clean the `files` a reviewer supplied for a finding (sorted, de-duplicated)."""
    out = {c for f in files if (c := clean_path(f, workspace_abs))}
    return sorted(out)
