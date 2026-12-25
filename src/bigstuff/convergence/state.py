"""Session state shared by matching, tiers and the engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from bigstuff.schemas import Severity

from .anchors import AnchorCheck
from .ballots import DesignQuestion, FindingDraft

_ID_RE = re.compile(r"^([A-Z])-(Q?)(\d+)$")


def id_key(finding_id: str) -> tuple[str, int, str]:
    """Order internal IDs as A-1 < A-2 < A-10 < B-1, and questions A-Q1 < A-Q2 < B-Q1."""
    m = _ID_RE.match(finding_id)
    if not m:
        return ("~", 0, finding_id)
    return (m.group(1) + m.group(2), int(m.group(3)), "")


@dataclass
class FindingRecord:
    internal_id: str  # "A-1": slot letter, then the seat's running number
    slot: str
    family: str  # the family of the turn that raised it, kept for its lifetime
    draft: FindingDraft
    check: AnchorCheck
    round_raised: int
    severity: Severity  # current, after the author's updates
    proposal: str
    status: Literal["active", "withdrawn", "absorbed"] = "active"  # absorbed: joined a --verify item
    last_action: str = ""  # the author's latest own update: keep | modify | withdraw | ""
    withdrawn_round: int = 0

    @property
    def active(self) -> bool:
        return self.status == "active"

    @property
    def late(self) -> bool:
        return self.round_raised > 1

    @property
    def scope(self) -> str:
        return self.draft.anchor.scope


@dataclass
class QuestionRecord:
    internal_id: str  # "A-Q1"
    slot: str
    family: str
    draft: DesignQuestion
    check: AnchorCheck
    round_raised: int = 1
    status: Literal["active"] = "active"

    @property
    def active(self) -> bool:
        return True

    @property
    def late(self) -> bool:
        return False

    @property
    def scope(self) -> str:
        return self.draft.anchor.scope


@dataclass
class QuestionStanceRecord:
    seat: str
    target_id: str
    is_open: Literal["yes", "no", "cannot_verify"]
    preferred_option: str
    argument: str
    round_number: int

    @property
    def stance(self) -> str:
        return {"yes": "endorse", "no": "dispute"}.get(self.is_open, "cannot_verify")


StanceValue = Literal["endorse", "dispute", "cannot_verify"]


@dataclass
class StanceRecord:
    seat: str  # slot
    target_id: str
    stance: StanceValue
    severity_opinion: str
    evidence: str
    round_number: int
    settle_by: str = ""


@dataclass
class SeatState:
    slot: str
    short_code: str
    runtime: str
    requested_model: str
    reviewer_id: str
    provider: str = ""  # vendor endpoint (claude@deepseek); its family comes from the requested model
    family: str = "unknown"  # round-1 family
    model_source: str = "none"  # round-1 source
    effective_model: str = ""
    failed_round: int = 0  # the round whose turn failed (0: none)
    uncounted_from: int = 0  # round from which its votes are recorded but not counted
    verdicts: dict[int, str] = field(default_factory=dict)
    scores: dict[int, float] = field(default_factory=dict)
    timeline: list[dict] = field(default_factory=list)

    def counted_in(self, round_number: int) -> bool:
        """Do this seat's votes cast in `round_number` count?"""
        if self.family == "unknown":
            return False
        return not (self.uncounted_from and round_number >= self.uncounted_from)

    def latest_verdict(self) -> tuple[int, str] | None:
        if not self.verdicts:
            return None
        r = max(self.verdicts)
        return r, self.verdicts[r]
