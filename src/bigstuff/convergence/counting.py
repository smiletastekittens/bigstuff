"""Which votes count: one set of rules for the engine and for anything reading a finished session.

Every vote a seat casts is recorded. These functions say whether it counts, and if not, why. The
engine uses them to compute tiers and verdicts; `family_view` uses them to explain one family's
votes afterwards, so the two can't disagree.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from typing import Any, TypeVar

from .tiers import counts_for_author_rule, severity_counts_for_author_rule

UNKNOWN_FAMILY = "unknown"

# Why a vote isn't counted. The first four void the whole vote, severity opinion included.
REASONS = {
    "own_member": "its own finding",
    "unknown_family": "the seat's model family is unknown",
    "outside_panel": "its family isn't on the panel",
    "family_changed": "a different model family answered this round",
    "author_rule": "the author family's vote in favour of its own work (--author-model)",
    "raiser_family": "a family that raised the finding gives no severity opinion",
}
SEAT_REASONS = frozenset({"own_member", "unknown_family", "outside_panel", "family_changed"})

R = TypeVar("R")


def seat_counts_in(family: str, uncounted_from: int, round_number: int) -> bool:
    """Do a seat's votes cast in `round_number` count? Not with an unknown family, and not from
    the round in which a different family answered (`uncounted_from`) onwards."""
    if family == UNKNOWN_FAMILY:
        return False
    return not (uncounted_from and round_number >= uncounted_from)


def current_records(records: Iterable[R], counted_in: Callable[[str, int], bool]) -> list[R]:
    """Per (seat, target): the latest record from a round the seat counts in, else its latest.

    `records` are in round order and have `seat`, `target_id` and `round_number`."""
    current: dict[tuple[str, str], Any] = {}
    for r in records:
        key = (r.seat, r.target_id)  # type: ignore[attr-defined]
        prev = current.get(key)
        if (
            prev is None
            or counted_in(r.seat, r.round_number)  # type: ignore[attr-defined]
            or not counted_in(prev.seat, prev.round_number)
        ):
            current[key] = r
    return list(current.values())


def vote_uncounted_reason(
    *,
    family: str,
    uncounted_from: int,
    round_number: int,
    panel_families: Collection[str],
    author_family: str,
    context: str,
    value: str,
    own_member: bool = False,
) -> str:
    """"" when the vote counts, else a key of REASONS. `context`: finding | question | verdict |
    match | verify (see `counts_for_author_rule`)."""
    if own_member:
        return "own_member"
    if family == UNKNOWN_FAMILY:
        return "unknown_family"
    if family not in panel_families:
        return "outside_panel"
    if not seat_counts_in(family, uncounted_from, round_number):
        return "family_changed"
    if not counts_for_author_rule(context, value, is_author_family=bool(author_family) and family == author_family):
        return "author_rule"
    return ""


def opinion_uncounted_reason(
    *, family: str, opinion: str, stated: str, raiser_families: Collection[str], author_family: str
) -> str:
    """For a severity opinion on a vote that otherwise counts (see SEAT_REASONS): "" when it
    counts, else `raiser_family` or `author_rule` (the author family's lower opinions)."""
    if family in raiser_families:
        return "raiser_family"
    if not severity_counts_for_author_rule(opinion, stated, is_author_family=bool(author_family) and family == author_family):
        return "author_rule"
    return ""
