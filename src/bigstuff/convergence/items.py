"""Items to assess: `--verify` carries a previous report's findings into the next review.
Reviewers give each item a value; the votes are tallied per family, split items go to round 2,
and each item ends `converged`, `agreed` or `split`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from bigstuff.schemas import SEVERITY_RANK

from .anchors import AnchorCheck
from .ballots import VERIFY_VALUES, Anchor
from .labels import LABEL_RE

ItemsMode = Literal["verify"]
DEFAULT_MAX_ITEMS = 60
MAX_ITEM_TEXT_CHARS = 1500  # per item, in prompts and the report
MAX_ITEMS_TEXT_CHARS = 40_000  # all items together, in one prompt

HIGH = frozenset({"blocker", "major"})
RESOLVED_VERIFY = frozenset({"fixed", "obsolete"})
FAVOURABLE = {"verify": RESOLVED_VERIFY}
VALUES = {"verify": VERIFY_VALUES}
MIXED = "mixed"


class ItemsError(ValueError):
    """The item list can't be built: a bad previous report, duplicate IDs, or too many items (exit 2)."""


@dataclass
class ItemSpec:
    item_id: str
    text: str  # the finding's claim
    origin: Literal["carried", "new_finding"]
    severity: str = ""
    anchor: dict[str, Any] = field(default_factory=dict)  # the previous report's anchor
    detail: dict[str, Any] = field(default_factory=dict)  # evidence, proposal, history …
    check: AnchorCheck | None = None  # the anchor re-checked against the new state
    raised_again_by: list[str] = field(default_factory=list)  # families whose new finding matched
    absorbed: list[str] = field(default_factory=list)  # internal IDs of those findings
    label: str = ""  # the previous report's label, kept so the item keeps its name


@dataclass
class ItemsSetup:
    mode: ItemsMode
    items: list[ItemSpec]
    verify_only: bool = False
    previous_session: str = ""
    next_finding_number: int = 1  # new findings are numbered from here
    next_question_number: int = 1  # and new design questions from here
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- --verify: the previous report
_FID_RE = re.compile(r"^F(\d+)$")
_QID_RE = re.compile(r"^Q(\d+)$")


def _numbering(previous: Mapping[str, Any], key: str) -> int:
    n = (previous.get("numbering") or {}).get(key)
    return n if isinstance(n, int) and n > 0 else 1


def next_question_number(previous: Mapping[str, Any]) -> int:
    """Questions continue from the previous report's numbering, so a Q number names one question
    across every run of a loop."""
    qs = [*(previous.get("design_questions") or []), *(previous.get("decisions_needed") or [])]
    numbers = [int(m.group(1)) for q in qs if (m := _QID_RE.match(str(q.get("id", ""))))]
    return max([_numbering(previous, "next_question"), *(n + 1 for n in numbers)])


def _anchor_model(a: Mapping[str, Any]) -> Anchor:
    keys = ("scope", "path", "start_line", "end_line", "section", "quote")
    return Anchor.model_validate({k: a.get(k, 0 if k.endswith("_line") else "") for k in keys})


MIN_FAMILIES_TO_CLEAR_HARM = 2


def author_harm_cleared(item: Mapping[str, Any]) -> bool:
    """Only the author family reported harm, and at least two counted families checked the fix
    and found none: their check outweighs the author family's. With fewer, its report stands,
    since it speaks against its own work."""
    positions = item.get("positions") or []
    counted = {p.get("family") for p in positions}
    if not item.get("harm_by") or set(item["harm_by"]) & counted:
        return False
    cleared = [p for p in positions if p.get("fix_harm") == "none"]
    return len(cleared) >= MIN_FAMILIES_TO_CLEAR_HARM and len(cleared) == len(positions)


def fix_did_harm(item: Mapping[str, Any]) -> bool:
    """A family said the fix did harm: the item isn't done, whatever the verify value. The
    author family's report (`harm_by`) counts too, unless two or more counted families checked
    the fix and found no harm (`author_harm_cleared`)."""
    if any(p.get("fix_harm") == "harm" for p in item.get("positions") or []):
        return True
    return bool(item.get("harm_by")) and not author_harm_cleared(item)


def verify_item_done(item: Mapping[str, Any]) -> bool:
    """Agreed fixed (or obsolete), and no family said the fix did harm."""
    return (
        item.get("result") in ("converged", "agreed")
        and item.get("value") in RESOLVED_VERIFY
        and not fix_did_harm(item)
    )


def verify_items(previous: Mapping[str, Any], *, verify_all: bool = False) -> tuple[list[ItemSpec], int, str]:
    """(items, next finding number, previous session ID) from a previous convergence report.

    Carried: every unresolved item of the previous `verify.items`, so an unfixed item rides
    through every later iteration; an escalated one (stuck, or declined by the agent) stays
    escalated, so it is never re-queued to the agent. A fix that did harm isn't resolved, so it is
    carried too. An item the previous report archived (a minor split) is dropped, unless
    `verify_all`. New: the previous report's work queue at
    every severity, when it has one (attention-first reports); otherwise, and for older reports,
    its blocker/major findings in converged, corroborated or disputed. `verify_all` adds single
    findings and minors in any of those tiers.
    """
    if previous.get("protocol") != "convergence":
        raise ItemsError("--verify needs a convergence report (protocol: \"convergence\")")
    findings = previous.get("findings")
    if not isinstance(findings, list):
        raise ItemsError("--verify: the report has no findings list")
    prev_items = (previous.get("verify") or {}).get("items") or []
    ids: list[str] = []
    errors: list[str] = []
    for entry in [*findings, *prev_items]:
        fid = str(entry.get("id", ""))
        if not _FID_RE.match(fid):
            errors.append(f"bad report ID {fid!r}")
        ids.append(fid)
        try:
            _anchor_model(entry.get("anchor") or {})
        except ValidationError as exc:
            errors.append(f"{fid}: malformed anchor ({exc.errors()[0]['msg']})")
    dup_ids = sorted({i for i in ids if ids.count(i) > 1})
    if dup_ids:
        errors.append(f"duplicate report IDs: {', '.join(dup_ids)}")
    if errors:
        raise ItemsError("--verify: the previous report is invalid: " + "; ".join(errors[:10]))

    items: list[ItemSpec] = []
    for it in prev_items:
        if verify_item_done(it):
            continue
        if not verify_all and (it.get("route") or {}).get("destination") == "archive" and not fix_did_harm(it):
            continue
        items.append(
            ItemSpec(
                item_id=it["id"],
                text=it.get("claim", ""),
                origin="carried",
                label=str(it.get("label", "")),
                severity=it.get("severity", "major"),
                anchor=dict(it.get("anchor") or {}),
                detail={
                    "evidence": it.get("evidence", ""),
                    "proposal": it.get("proposal", ""),
                    "history": [*it.get("history", []), _history_entry(previous, it)],
                    "escalated": it.get("escalated", ""),
                    "declined": it.get("declined", ""),
                },
            )
        )
    work_ids = {w.get("id") for w in previous.get("work") or [] if w.get("kind") == "finding"}
    has_work = isinstance(previous.get("work"), list)
    tiers = {"converged", "corroborated", "disputed"} | ({"single"} if verify_all else set())
    for f in findings:
        if verify_all and f.get("tier") in tiers:
            pass
        elif has_work:
            if f.get("id") not in work_ids:
                continue
        elif f.get("tier") not in tiers or f.get("severity") not in HIGH:
            continue
        items.append(
            ItemSpec(
                item_id=f["id"],
                text=f.get("claim", ""),
                origin="new_finding",
                label=str(f.get("label", "")),
                severity=f.get("severity", "major"),
                anchor=dict(f.get("anchor") or {}),
                detail={
                    "evidence": f.get("evidence", ""),
                    "proposal": f.get("proposal", ""),
                    "history": [
                        {
                            "session_id": previous.get("session_id", ""),
                            "tier": f.get("tier"),
                            "raised_by": (f.get("support") or {}).get("raised_by", []),
                        }
                    ],
                },
            )
        )
    numbers = [int(m.group(1)) for i in ids if (m := _FID_RE.match(i))]
    items.sort(key=lambda s: (-SEVERITY_RANK.get(s.severity, 0), int(s.item_id[1:])))
    next_n = max([_numbering(previous, "next_finding"), *(n + 1 for n in numbers)])
    return items, next_n, str(previous.get("session_id", ""))


def _history_entry(previous: Mapping[str, Any], item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "session_id": previous.get("session_id", ""),
        "result": item.get("result", ""),
        "value": item.get("value", ""),
        "reason": item.get("reason", ""),
    }


def anchor_for_check(spec: ItemSpec) -> Anchor | None:
    """The item's anchor, for re-checking against the new state."""
    if not spec.anchor:
        return None
    try:
        return _anchor_model(spec.anchor)
    except ValidationError:
        return None


# ---------------------------------------------------------------- the tally
@dataclass(frozen=True)
class ItemVote:
    seat: str
    family: str
    value: str
    rationale: str
    round_number: int
    counted: bool  # the seat counts in this round and the author rule doesn't exclude it
    seat_counted: bool = True  # the seat counts in this round, whatever the value
    fix_harm: str = ""  # --verify: none | harm | unknown | "" (the fix check)


@dataclass(frozen=True)
class ItemResult:
    result: Literal["converged", "agreed", "split"]
    value: str  # the agreed value; "" when split
    reason: Literal["", "dissent", "insufficient_votes"]
    family_values: dict[str, str]  # counted family -> value or "mixed"


def family_values(votes: Iterable[ItemVote]) -> dict[str, str]:
    """Each family's value: the one its counted seats agree on, else `mixed` (a dissent)."""
    per: dict[str, set[str]] = {}
    for v in votes:
        if v.counted:
            per.setdefault(v.family, set()).add(v.value)
    return {fam: (next(iter(vals)) if len(vals) == 1 else MIXED) for fam, vals in per.items()}


def tally(votes: Iterable[ItemVote], *, after_round: int, min_families: int = 2) -> ItemResult:
    """`converged` after round 1 / `agreed` after round 2: at least `min_families` counted
    families give the same value and no counted family gives a different value or `mixed`.
    `min_families` is 1 only when the panel has a single family outside the author's (two
    families under --author-model): that family settles an item unless a counted vote dissents."""
    fv = family_values(votes)
    vals = set(fv.values())
    if len(vals) == 1 and MIXED not in vals and len(fv) >= min_families:
        return ItemResult("converged" if after_round == 1 else "agreed", vals.pop(), "", fv)
    reason: Literal["dissent", "insufficient_votes"] = "dissent" if len(vals) > 1 or MIXED in vals else "insufficient_votes"
    return ItemResult("split", "", reason, fv)


def latest_votes(votes: Sequence[ItemVote]) -> list[ItemVote]:
    """Per seat: its latest vote from a round the seat counts in, else its latest. Eligibility is
    the seat's, not the value's: an author-family seat that moves from `not_fixed` to `fixed`
    supersedes its round-1 vote (the new value is then excluded by the author rule). A seat that
    failed in round 2 keeps its round-1 value because it cast nothing later."""
    current: dict[str, ItemVote] = {}
    for v in sorted(votes, key=lambda v: v.round_number):
        prev = current.get(v.seat)
        if prev is None or v.seat_counted or not prev.seat_counted:
            current[v.seat] = v
    return list(current.values())


def split_matters(spec: ItemSpec, res: ItemResult) -> bool:
    """Split items that go to round 2, and that make the outcome `no_consensus` if still split:
    the blocker/major ones."""
    return res.result == "split" and spec.severity in HIGH


def item_counts_as_major(spec: ItemSpec, res: ItemResult) -> str:
    """The severity an item adds to the verdict, or "" if none."""
    if res.result == "split":
        return ""
    return (spec.severity or "major") if res.value in ("not_fixed", "partial") else ""


# ---------------------------------------------------------------- building the setup (CLI and MCP)
def build_items_setup(
    workspace_dir: Path,
    *,
    verify: str = "",
    verify_all: bool = False,
    verify_only: bool = False,
    max_items: int = DEFAULT_MAX_ITEMS,
    declined: Mapping[str, str] | None = None,
) -> ItemsSetup | None:
    """The item list for --verify, or None. Raises ItemsError (exit 2).

    `declined`: work items the coding agent declined, ID -> its reason (`--declined`). They are
    re-assessed, then go to the human as `agent_declined`; never back to the agent's queue."""
    if declined and not verify:
        raise ItemsError("--declined needs --verify")
    if (verify_all or verify_only) and not verify:
        raise ItemsError("--verify-all and --verify-only need --verify")
    if not verify:
        return None
    path = _resolve(workspace_dir, verify)
    by_id = workspace_dir / ".bigstuff" / "sessions" / verify
    if not path.exists() and "/" not in verify and by_id.is_dir():
        path = by_id  # a session ID
    if path.is_dir():
        path = path / "report.json"
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ItemsError(f"--verify: can't read {path}: {exc}") from exc
    if not isinstance(previous, dict):
        raise ItemsError("--verify: the report is not a JSON object")
    items, next_n, prev_sid = verify_items(previous, verify_all=verify_all)
    if declined:
        by_id = {s.item_id: s for s in items}
        by_label = {s.label: s for s in items if s.label}
        unknown = sorted(k for k in declined if k not in by_id and k not in by_label)
        if unknown:
            raise ItemsError(
                f"--declined: {', '.join(unknown)} not among the items this verify carries "
                f"({', '.join(sorted(by_id, key=lambda i: int(i[1:]))) or 'none'})"
            )
        for key, reason in declined.items():
            (by_id.get(key) or by_label[key]).detail["declined"] = reason.strip() or "(no reason given)"
    _check_budget(len(items), max_items, "--verify")
    warnings = [] if items else ["verify_empty: the previous report has no unresolved items to verify"]
    return ItemsSetup(
        mode="verify",
        items=items,
        verify_only=verify_only,
        previous_session=prev_sid,
        next_finding_number=next_n,
        next_question_number=next_question_number(previous),
        warnings=warnings,
    )


def load_declined(workspace_dir: Path, source: str) -> dict[str, str]:
    """`--declined FILE`: JSON as `[{"id": "F3", "reason": "..."}]`, `{"declined": [...]}` or
    `{"F3": "reason"}`. Raises ItemsError."""
    path = _resolve(workspace_dir, source)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ItemsError(f"--declined: can't read {path}: {exc}") from exc
    return parse_declined(data)


def parse_declined(data: Any) -> dict[str, str]:
    if isinstance(data, dict) and isinstance(data.get("declined"), list):
        data = data["declined"]
    out: dict[str, str] = {}
    if isinstance(data, dict):
        entries = [{"id": k, "reason": v} for k, v in data.items()]
    elif isinstance(data, list):
        entries = data
    else:
        raise ItemsError("--declined: expected a list of {id, reason} objects or an {id: reason} object")
    for e in entries:
        if not isinstance(e, dict) or not isinstance(e.get("id"), str) or not isinstance(e.get("reason", ""), str):
            raise ItemsError(f"--declined: bad entry {e!r}; each needs a string 'id' and 'reason'")
        if not (_FID_RE.match(e["id"]) or LABEL_RE.match(e["id"])):
            raise ItemsError(f"--declined: {e['id']!r} is not a report ID like 'F3' or a label like 'skill-duration'")
        out[e["id"]] = e.get("reason", "")
    return out


def _resolve(workspace_dir: Path, p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else workspace_dir / path


def _check_budget(n: int, max_items: int, flag: str) -> None:
    if n > max_items:
        raise ItemsError(f"{flag}: {n} items is over the cap of {max_items}; raise it with --max-items")
