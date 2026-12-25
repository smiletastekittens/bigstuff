"""One resolution function for every cluster, the severity rule, and the verdict.

All inputs are per *family*: each family's counted stance is its most negative across its
counted seats. The engine decides which votes count (see `counts_for_author_rule`).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from bigstuff.schemas import SEVERITY_RANK, Severity, Verdict

Tier = Literal["withdrawn", "dismissed", "disputed", "converged", "corroborated", "single"]
SingleReason = Literal["", "late", "unreviewed", "unanchored", "unverifiable", "no_response"]
HIGH: frozenset[str] = frozenset({"blocker", "major"})

_STANCE_RANK = {"dispute": 0, "cannot_verify": 1, "endorse": 2}
_VERDICT_RANK = {"REDESIGN": 0, "REVISE": 1, "APPROVE_WITH_NITS": 2, "APPROVE": 3}


def quorum(known_families: int) -> int:
    """Q = ceil(2/3 x the known families on the panel)."""
    return max(1, math.ceil(2 * known_families / 3))


def most_negative_stance(stances: Iterable[str]) -> str | None:
    vals = [s for s in stances if s in _STANCE_RANK]
    return min(vals, key=_STANCE_RANK.__getitem__) if vals else None


def most_negative_verdict(verdicts: Iterable[str]) -> str | None:
    vals = [v for v in verdicts if v in _VERDICT_RANK]
    return min(vals, key=_VERDICT_RANK.__getitem__) if vals else None


def counts_for_author_rule(context: str, value: str, *, is_author_family: bool) -> bool:
    """Under --author-model, the author family's votes that favour its own work don't count.

    `context`: finding | match | question | verify | verdict. Severity opinions are
    handled by `severity_counts_for_author_rule`, because they depend on the stated severity.
    """
    if not is_author_family:
        return True
    favourable = {
        "finding": {"dispute", "cannot_verify"},
        "match": {"reject"},
        "question": {"no", "cannot_verify"},
        "verify": {"fixed", "obsolete"},
        "verdict": {"APPROVE", "APPROVE_WITH_NITS"},
    }[context]
    return value not in favourable


def severity_counts_for_author_rule(opinion: str, stated: str, *, is_author_family: bool) -> bool:
    """The author family's lower severity opinions don't count; higher ones do."""
    if not is_author_family:
        return True
    return SEVERITY_RANK[opinion] > SEVERITY_RANK[stated]  # type: ignore[index]


@dataclass(frozen=True)
class TierInput:
    member_families: frozenset[str]  # O: known families among surviving members
    stances: Mapping[str, str]  # counted family -> endorse | dispute | cannot_verify
    quorum: int
    all_withdrawn: bool = False
    cross_family_edge: bool = False  # a confirmed edge between members of 2+ known families
    line_cluster: bool = False  # any member has a line anchor
    anchor_ok: bool = False  # some member's anchor is verified, relocated or ambiguous
    late: bool = False
    reviewed: bool = True  # sent to the panel for stances


@dataclass(frozen=True)
class TierResult:
    tier: Tier
    single_reason: SingleReason = ""
    endorsed_by: tuple[str, ...] = field(default_factory=tuple)
    disputed_by: tuple[str, ...] = field(default_factory=tuple)
    cannot_verify: tuple[str, ...] = field(default_factory=tuple)


def compute_tier(inp: TierInput) -> TierResult:
    outside = {f: s for f, s in inp.stances.items() if f not in inp.member_families}
    e = tuple(sorted(f for f, s in outside.items() if s == "endorse"))
    d = tuple(sorted(f for f, s in outside.items() if s == "dispute"))
    c = tuple(sorted(f for f, s in outside.items() if s == "cannot_verify"))
    support = len(inp.member_families) + len(e)

    def result(tier: Tier, reason: SingleReason = "") -> TierResult:
        return TierResult(tier, reason, e, d, c)

    if inp.all_withdrawn:
        return result("withdrawn")
    if len(d) >= inp.quorum and len(d) > support:
        return result("dismissed")
    if len(d) >= 1 and len(d) >= support:
        return result("disputed")
    anchor_condition = not inp.line_cluster or inp.anchor_ok
    if inp.cross_family_edge and anchor_condition:
        return result("converged")
    if e:
        return result("corroborated")
    if inp.late:
        return result("single", "late")
    if not inp.reviewed:
        return result("single", "unreviewed")
    if inp.cross_family_edge and not anchor_condition:
        return result("single", "unanchored")
    if c:
        return result("single", "unverifiable")
    return result("single", "no_response")


def family_severity_opinion(opinions: Iterable[str]) -> str | None:
    """A family's opinion when its seats agree; None when they gave none or disagree."""
    vals = {o for o in opinions if o}
    return vals.pop() if len(vals) == 1 else None


def effective_severity(
    member_severities: Iterable[Severity],
    opinions: Mapping[str, str],
    q: int,
) -> tuple[Severity, bool]:
    """(severity, overridden): the members' highest, unless >= Q counted non-author families
    give the same different value. Works upward as well as downward."""
    sevs = list(member_severities)
    start: Severity = max(sevs, key=SEVERITY_RANK.__getitem__) if sevs else "minor"
    counts = Counter(v for v in opinions.values() if v and v != start)
    for value, n in counts.most_common():
        if n >= q:
            return value, True  # type: ignore[return-value]
    return start, False


def synthesize_verdict(
    family_verdicts: Mapping[str, str],
    q: int,
    *,
    accepted_severities: list[str],
    disputed_high: bool,
) -> Verdict:
    """Today's synthesis, counted per family. `accepted` = converged or corroborated clusters."""
    counts = Counter(family_verdicts.values())
    accepted_high = any(s in HIGH for s in accepted_severities)
    change = counts["REVISE"] + counts["REDESIGN"]
    if counts["REDESIGN"] >= q:
        return "REDESIGN"
    if change >= q or accepted_high or disputed_high:
        if counts["REDESIGN"] > counts["REVISE"] and counts["REDESIGN"] > 0:
            return "REDESIGN"
        return "REVISE"
    if counts["APPROVE"] >= q and not accepted_severities:
        return "APPROVE"
    if accepted_severities or counts["APPROVE_WITH_NITS"] > 0:
        return "APPROVE_WITH_NITS"
    return "APPROVE"
