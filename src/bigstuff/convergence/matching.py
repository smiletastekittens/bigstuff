"""Deterministic match proposals, neutral-family confirmation, and hub clusters."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from .anchors import VERIFY_WINDOW, AnchorCheck
from .state import FindingRecord, id_key

SECTION_TOKEN_JACCARD = 0.2  # claim-token overlap for section-anchored pairs
UNVERIFIED_LINE_JACCARD = 0.3  # claim-token overlap when one line anchor's quote wasn't found
# Line anchors this many lines apart still pair: reviewers often point at the line before or
# after the same defect (a call vs. its argument, a guard vs. the line it guards).
LINE_PAIR_GAP = 2

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    "the a an and or of to in on for is are be it this that with as by at from not no can "
    "does do should must when which its into than then there their has have was were will "
    "but if so any all only also".split()
)
# `/` and `::` separate path parts only with spaces around them, so `Input/Output` stays one heading.
_SECTION_SPLIT_RE = re.compile(r"\s*(?:>|»|§)\s*|\s+(?:/|::)\s+")


@dataclass(frozen=True)
class Proposal:
    pair_id: str
    left: str
    right: str
    basis: Literal["line", "section", "question", "item"]
    same_category: bool


def claim_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 3 and t not in _STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def section_parts(section: str) -> list[str]:
    parts = [p.strip().strip("#").strip().lower() for p in _SECTION_SPLIT_RE.split(section)]
    return [re.sub(r"\s+", " ", p) for p in parts if p]


def same_heading(a: str, b: str) -> bool:
    """True when one heading path is a tail of the other ('Protocol > Round 2' ~ 'Round 2')."""
    pa, pb = section_parts(a), section_parts(b)
    if not pa or not pb:
        return False
    n = min(len(pa), len(pb))
    return pa[-n:] == pb[-n:]


_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


def section_heading_found(section: str, text: str | None) -> bool:
    """True when the section path's last part is a Markdown heading in `text`."""
    parts = section_parts(section)
    if not parts or not text:
        return False
    target = parts[-1]
    fence = ""  # the open fence's marker; `# comment` lines inside code blocks aren't headings
    for line in text.splitlines():
        f = _FENCE_RE.match(line)
        if f:
            marker = f.group(1)
            if not fence:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not line.strip()[len(marker):].strip():
                fence = ""
            continue
        if fence:
            continue
        m = _HEADING_RE.match(line)
        if m:
            found = section_parts(m.group(1))
            if found and found[-1] == target:
                return True
    return False


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1] and a[0] > 0 and b[0] > 0


def _near(a: tuple[int, int], b: tuple[int, int], gap: int = LINE_PAIR_GAP) -> bool:
    """Overlapping, or at most `gap` lines apart."""
    return a[0] <= b[1] + gap and b[0] <= a[1] + gap and a[0] > 0 and b[0] > 0


def stated_range(check: AnchorCheck) -> tuple[int, int]:
    """The stated lines, unless they are far wider than the quote: then the matched lines, so a
    1..500 range can't pair with every other anchor in the file."""
    k = check.matched_end - check.matched_start + 1 if check.matched_start else 0
    if k and (check.end_line - check.start_line + 1) > k + 2 * VERIFY_WINDOW:
        return check.matched_start, check.matched_end
    return check.start_line, check.end_line


def line_pair(a: FindingRecord, b: FindingRecord) -> bool:
    ca, cb = a.check, b.check
    if a.scope != "line" or b.scope != "line" or not (ca.checked and cb.checked):
        return False
    if (ca.path, ca.source) != (cb.path, cb.source):
        return False
    return _near(stated_range(ca), stated_range(cb)) or _near(
        (ca.matched_start, ca.matched_end), (cb.matched_start, cb.matched_end)
    )


def unverified_line_pair(a: FindingRecord, b: FindingRecord) -> bool:
    """A line pair where one quote wasn't found in the file (a reviewer misquoted the text): its
    stated lines stand in for the quote, and the claims must share clearly more wording than a
    section pair needs. The other anchor must check out; neutral families still confirm the pair."""
    if a.scope != "line" or b.scope != "line":
        return False
    ca, cb = a.check, b.check
    if not ca.path or (ca.path, ca.source) != (cb.path, cb.source):
        return False
    if {ca.checked, cb.checked} != {True, False}:
        return False
    loose = b if ca.checked else a
    if loose.check.status != "not_found":
        return False
    stated = (loose.draft.anchor.start_line, loose.draft.anchor.end_line)
    if stated[1] - stated[0] + 1 > 2 * VERIFY_WINDOW + 1:
        return False
    firm = a if loose is b else b
    if not _near(stated, stated_range(firm.check)):
        return False
    return jaccard(claim_tokens(a.draft.claim), claim_tokens(b.draft.claim)) >= UNVERIFIED_LINE_JACCARD


def section_pair(a: FindingRecord, b: FindingRecord) -> bool:
    if a.scope != "section" or b.scope != "section":
        return False
    if a.check.status != "not_applicable" or b.check.status != "not_applicable":
        return False
    if not a.check.path or a.check.path != b.check.path:
        return False
    if not same_heading(a.draft.anchor.section, b.draft.anchor.section):
        return False
    return jaccard(claim_tokens(a.draft.claim), claim_tokens(b.draft.claim)) >= SECTION_TOKEN_JACCARD


def propose_pairs(findings: Sequence[FindingRecord]) -> list[Proposal]:
    """Pairs from different seats that may describe the same defect.

    Same-family pairs are proposed too: they can merge, but never raise the family count.
    Same-category pairs come first; IDs are assigned in that order.
    """
    pool = sorted((f for f in findings if f.active and not f.late), key=lambda f: id_key(f.internal_id))
    raw: list[tuple[FindingRecord, FindingRecord, str]] = []
    for i, a in enumerate(pool):
        for b in pool[i + 1 :]:
            if a.slot == b.slot:
                continue
            if line_pair(a, b) or unverified_line_pair(a, b):
                raw.append((a, b, "line"))
            elif section_pair(a, b):
                raw.append((a, b, "section"))
    raw.sort(key=lambda t: (t[0].draft.category != t[1].draft.category, id_key(t[0].internal_id), id_key(t[1].internal_id)))
    return [
        Proposal(
            pair_id=f"P{n}",
            left=a.internal_id,
            right=b.internal_id,
            basis=basis,  # type: ignore[arg-type]
            same_category=a.draft.category == b.draft.category,
        )
        for n, (a, b, basis) in enumerate(raw, start=1)
    ]


def family_decision(decisions: Iterable[str]) -> str | None:
    """One family's decision on a pair: reject wins over confirm; None if it gave none."""
    ds = set(decisions)
    if "reject" in ds:
        return "reject"
    if "confirm" in ds:
        return "confirm"
    return None


def neutral_majority(decisions_by_family: Mapping[str, str | None]) -> bool | None:
    """Merge when confirmations outnumber rejections; a tie rejects. None: no neutral voted."""
    votes = [d for d in decisions_by_family.values() if d is not None]
    if not votes:
        return None
    return votes.count("confirm") > votes.count("reject")


def conflicting_edge(a: str, b: str, family_stances: Mapping[str, Mapping[str, str]]) -> bool:
    """An edge is dropped when one family endorses one end and disputes the other."""
    for stances in family_stances.values():
        if {stances.get(a), stances.get(b)} == {"endorse", "dispute"}:
            return True
    return False


def hub_clusters(nodes: Sequence[str], edges: Iterable[frozenset[str]]) -> list[list[str]]:
    """Clusters by the hub rule.

    The finding with the most confirmed edges (ties: earliest ID) is a hub; its cluster is the
    hub plus every finding with an edge directly to it. Repeat on what is left. A finding
    with no edge is a cluster of its own. Members are listed hub first, then by ID.
    """
    remaining = sorted(set(nodes), key=id_key)
    edge_set = {e for e in edges if len(e) == 2}
    clusters: list[list[str]] = []
    while remaining:
        alive = set(remaining)
        live_edges = [e for e in edge_set if e <= alive]
        degree = {n: 0 for n in remaining}
        for e in live_edges:
            for n in e:
                degree[n] += 1
        top = max(degree.values())
        hub = next(n for n in remaining if degree[n] == top)  # `remaining` is in ID order
        spokes = sorted({m for e in live_edges if hub in e for m in e if m != hub}, key=id_key)
        clusters.append([hub, *spokes])
        taken = {hub, *spokes}
        remaining = [n for n in remaining if n not in taken]
    return clusters
