"""Design questions and the disagreement map (item 7).

Questions are matched by token overlap on their `question` text, confirmed through
`match_decisions` with finding pairs, and never merged with findings. They take the same
resolution function as findings: `is_open: yes` counts as endorse, `no` as dispute.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .matching import Proposal, claim_tokens, jaccard
from .state import QuestionRecord, QuestionStanceRecord, id_key

QUESTION_TOKEN_JACCARD = 0.25


def propose_question_pairs(questions: Sequence[QuestionRecord], *, start: int) -> list[Proposal]:
    """Question pairs from different seats whose texts overlap; IDs continue from `start`."""
    pool = sorted(questions, key=lambda q: id_key(q.internal_id))
    out: list[Proposal] = []
    n = start
    for i, a in enumerate(pool):
        for b in pool[i + 1 :]:
            if a.slot == b.slot:
                continue
            if jaccard(claim_tokens(a.draft.question), claim_tokens(b.draft.question)) >= QUESTION_TOKEN_JACCARD:
                out.append(Proposal(pair_id=f"P{n}", left=a.internal_id, right=b.internal_id, basis="question", same_category=True))
                n += 1
    return out


def _norm(option: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", option.lower()).strip()


def merged_question(members: Sequence[QuestionRecord]) -> dict[str, Any]:
    """The hub's text; the union of options, de-duplicated after normalization; `blocking` if
    any member said so; every member's `settle_by`."""
    hub = members[0]
    options: list[str] = []
    seen: set[str] = set()
    for q in members:
        for o in q.draft.options:
            key = _norm(o)
            if key and key not in seen:
                seen.add(key)
                options.append(o.strip())
    return {
        "question": hub.draft.question,
        "options": options,
        "blocking": any(q.draft.blocking for q in members),
        "settle_by": [q.draft.settle_by for q in members if q.draft.settle_by.strip()],
    }


def question_positions(
    members: Sequence[QuestionRecord],
    stances: Sequence[QuestionStanceRecord],
    *,
    counted_families: set[str],
    family_of_seat: Mapping[str, str],
) -> list[dict[str, Any]]:
    """One position per counted family: the raisers' recommendation, else the family's most
    negative `is_open` across its seats, with that seat's option and argument."""
    rank = {"no": 0, "cannot_verify": 1, "yes": 2}
    positions: dict[str, dict[str, Any]] = {}
    for q in members:
        if q.family in counted_families and q.family not in positions:
            positions[q.family] = {
                "family": q.family,
                "is_open": "yes",
                "preferred_option": q.draft.recommendation,
                "argument": q.draft.argument,
                "raised": True,
            }
    for s in stances:
        fam = family_of_seat.get(s.seat, "")
        if fam not in counted_families:
            continue
        prev = positions.get(fam)
        if prev is not None and (prev.get("raised") or rank[prev["is_open"]] <= rank[s.is_open]):
            continue
        positions[fam] = {
            "family": fam,
            "is_open": s.is_open,
            "preferred_option": s.preferred_option,
            "argument": s.argument,
            "raised": False,
        }
    return [positions[f] for f in sorted(positions)]
