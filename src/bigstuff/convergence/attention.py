"""Attention-first routing: a projection of the finished report.

Every finding, design question and assessed item goes to exactly one place:
- `work`: settled defects a coding agent can fix without asking anyone;
- `attention`: what a human should look at, ranked, with a reason and a budget;
- the archive: everything else, counted but not shown.

The projection reads only the report (plus the stakes rules and the files the loader skipped),
so it is deterministic and can be re-run on any convergence report.
"""

from __future__ import annotations

import posixpath
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from bigstuff.convergence.items import fix_did_harm
from bigstuff.schemas import SEVERITY_RANK

HIGH = ("blocker", "major")
LOW = ("minor", "nit")
DEFAULT_BUDGET = 5
DEFAULT_STAKES_CAP = 2

# The order of reasons within a blocking group (lower comes first).
REASON_ORDER = (
    "stuck",
    "decision",
    "disputed",
    "agent_declined",
    "deviation",
    "unverifiable",
    "overruled",
    "unsettled",
    "single",
    "high_stakes",
    "uncovered",
)
_REASON_RANK = {r: n for n, r in enumerate(REASON_ORDER)}
_GLANCE = {"high_stakes", "uncovered"}
# Not defects: they never move the verdict. An overruled finding is the losing side of a panel
# decision, shown so the person can check it; the panel's decision stands.
_NOT_DEFECTS = {"high_stakes", "uncovered", "overruled"}

_SETTLE_FALLBACK = {
    "stuck": "The agent couldn't fix it in two runs: look at the item and the last fix attempt.",
    "decision": "The owner decides which behaviour is intended.",
    "disputed": "Read the cited code beside the disputing family's evidence; a test of the claim settles it.",
    "agent_declined": "Read the agent's reason beside the panel's evidence, and decide.",
    "deviation": "Decide whether the departure from the plan was intended; if it was, update the plan.",
    "unverifiable": "Someone who knows the system outside this repository (production, other services) can confirm it.",
    "overruled": "Most families dispute this: read its evidence beside theirs. On a topic where the raiser is the stronger reviewer, the majority may be wrong.",
    "unsettled": "Check the anchor: only one family vouched for this.",
    "single": "Only one family raised this and no other endorsed it: check its evidence and anchor.",
    "high_stakes": "Glance at the change in these paths.",
    "uncovered": "No reviewer saw these files: look at them, or review them separately.",
}

_SETTLE_REDUCED = (
    "Both families back it, but only one found it (two-family panel): check the anchor, then hand it to the agent."
)

# Stakes rules come from the global config's `[stakes] paths`; a repository's bigstuff.toml
# may only add to them. `bigstuff.toml` itself is always a stakes path.
ALWAYS_STAKES_PATHS = ("**/bigstuff.toml",)  # `**/` also matches the repository root


@dataclass(frozen=True)
class AttentionConfig:
    budget: int = DEFAULT_BUDGET
    stakes_paths: tuple[str, ...] = ()
    stakes_cap: int = DEFAULT_STAKES_CAP


# ---------------------------------------------------------------- globs
# Repo-local stakes globs are untrusted input, so matching never uses a backtracking regex: it
# walks path segments with a table (`**`) and matches inside a segment with the two-pointer
# wildcard algorithm (`*`, `?`). Both are polynomial in the lengths, whatever the pattern.
def _segment_match(seg: str, pat: str) -> bool:
    """`*` matches any run inside one segment, `?` one character; everything else is literal."""
    s = p = 0
    star, mark = -1, 0
    while s < len(seg):
        if p < len(pat) and pat[p] != "*" and (pat[p] == "?" or pat[p] == seg[s]):
            s += 1
            p += 1
        elif p < len(pat) and pat[p] == "*":
            star, mark = p, s
            p += 1
        elif star != -1:
            p = star + 1
            mark += 1
            s = mark
        else:
            return False
    while p < len(pat) and pat[p] == "*":
        p += 1
    return p == len(pat)


def _pattern_segments(pattern: str) -> list[str]:
    p = pattern.strip().replace("\\", "/").lstrip("/")
    if p.endswith("/"):
        p += "**"  # `docs/` means everything under docs/
    out: list[str] = []
    for seg in (x for x in p.split("/") if x):
        if seg != "**":
            seg = re.sub(r"\*+", "*", seg)  # `a**b` inside a segment is `a*b`
        if seg == "**" and out and out[-1] == "**":
            continue
        out.append(seg)
    return out


def match_glob(path: str, pattern: str) -> bool:
    """`**` matches any number of whole path segments (a trailing `/**` at least one, so
    `auth/**` is everything under auth/); `*` and `?` stay inside one segment."""
    if not path:
        return False
    norm = posixpath.normpath(path.replace("\\", "/")).lstrip("/")
    if norm in ("", "."):
        return False
    segs = norm.split("/")
    pats = _pattern_segments(pattern)
    if not pats:
        return False
    n = len(segs)
    # after[j]: pats[i+1:] matches segs[j:]; built from the last pattern segment backwards.
    after = [False] * (n + 1)
    after[n] = True
    for i in range(len(pats) - 1, -1, -1):
        pat = pats[i]
        here = [False] * (n + 1)
        for j in range(n, -1, -1):
            if pat == "**":
                zero = i != len(pats) - 1 and after[j]
                here[j] = zero or (j < n and (after[j + 1] or here[j + 1]))
            else:
                here[j] = j < n and after[j + 1] and _segment_match(segs[j], pat)
        after = here
    return after[0]


# ---------------------------------------------------------------- routing
def _checked_anchor(a: Mapping[str, Any]) -> bool:
    if a.get("scope") == "line":
        return a.get("status") in ("verified", "relocated")
    if a.get("scope") == "section":
        return bool(a.get("heading_found"))
    return False


def severity_split(f: Mapping[str, Any], author_family: str = "") -> bool:
    """The families disagree across the blocking line. Under --author-model the author family's
    lower severity doesn't count (its opinions are already filtered by the engine)."""
    sup = f.get("support") or {}
    stated = SEVERITY_RANK.get(f.get("severity", ""), 0)
    by_family = [
        v
        for fam, v in (sup.get("severity_by_family") or {}).items()
        if not (author_family and fam == author_family and SEVERITY_RANK.get(v, 0) < stated)
    ]
    views = by_family + list((sup.get("severity_opinions") or {}).values())
    return any(v in HIGH for v in views) and any(v in LOW for v in views)


def contested_severity(f: Mapping[str, Any]) -> str:
    """The severity routing and ranking use. Once another family disputed a finding or couldn't
    verify it, the panel's severity vote can't hide it: the higher of the effective severity and
    the raisers' own (`stated_severity`). Undoubted findings keep the panel's severity."""
    sev = str(f.get("severity") or "")
    sup = f.get("support") or {}
    if not (sup.get("disputed_by") or sup.get("cannot_verify")):
        return sev
    stated = str(f.get("stated_severity") or sev)
    return max(sev, stated, key=lambda v: SEVERITY_RANK.get(v, -1))


def _overruled_settle(f: Mapping[str, Any]) -> str:
    sup = f.get("support") or {}
    raisers = list(sup.get("raised_by") or [])
    disputers = list(sup.get("disputed_by") or [])
    stated = f.get("stated_severity") or f.get("severity") or "finding"
    who = "the raisers are" if len(raisers) > 1 else "the raiser is"
    return (
        f"{_and(disputers) or 'Most families'} dispute what {_and(raisers) or 'one family'} raised as a {stated}. "
        f"Read its evidence beside theirs: on a topic where {who} the stronger reviewer, the majority may be wrong."
    )


def _and(names: Sequence[str]) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else (", ".join(names[:-1]) + " and " + names[-1] if names else "")


def _unanimous(f: Mapping[str, Any], families: Sequence[str], author_family: str) -> bool:
    sup = f.get("support") or {}
    peers = set(families) - set(sup.get("raised_by") or []) - ({author_family} if author_family else set())
    return bool(peers) and peers <= set(sup.get("endorsed_by") or [])


def route_finding(f: Mapping[str, Any], *, families: Sequence[str], author_family: str) -> tuple[str, str]:
    """(destination, reason) for one finding cluster; the first matching row decides.

    A dismissed blocker/major goes to the human as `overruled` (not blocking, not a defect), so a
    family that knows the topic can't be silently outvoted by families that don't.

    Two families (reduced mode): strict corroboration is off, so only converged findings are
    settled; a corroborated finding goes to the human as `unsettled` at any severity. A
    blocker/major that one family raised and no other endorsed goes to the human as `single`.

    A settled finding whose families split only on severity (one says major, another minor) goes
    to the agent: they agree it's real and the agent fixes it either way. The work entry notes
    the split."""
    sup = f.get("support") or {}
    # After a dispute or a can't-verify, the raisers' severity counts (see contested_severity).
    high = contested_severity(f) in HIGH
    tier = f.get("tier")
    if tier == "withdrawn":
        return "archive", ""
    if tier == "dismissed":  # the majority won: a serious finding is still shown, as the losing side
        return ("attention", "overruled") if high else ("archive", "")
    if sup.get("cannot_verify"):
        return ("attention", "unverifiable") if high else ("archive", "")
    if tier == "disputed" or sup.get("disputed_by"):
        return ("attention", "disputed") if high else ("archive", "")
    # Settled: what the work queue would take. A deviation or an intent question is only the
    # human's when the panel settled it; one reviewer's unreviewed claim falls through to row 8.
    settled = ""
    if tier == "converged":
        settled = "converged"
    elif (
        tier == "corroborated"
        and not reduced_panel(families)
        and _checked_anchor(f.get("anchor") or {})
        and _unanimous(f, families, author_family)
    ):
        settled = "corroborated"
    if settled and f.get("kind") == "deviation":
        return "attention", "deviation"
    if settled and f.get("depends_on_intent"):
        return "attention", "decision"
    if settled:
        return "work", settled
    if tier == "corroborated" and reduced_panel(families):
        return "attention", "unsettled"
    if tier == "single":
        return ("attention", "single") if high else ("archive", "")
    return ("attention", "unsettled") if high else ("archive", "")


def reduced_panel(families: Sequence[str]) -> bool:
    return len(families) == 2


def _resolved(item: Mapping[str, Any], values: Iterable[str]) -> bool:
    return item.get("result") in ("converged", "agreed") and item.get("value") in values


def _stuck(item: Mapping[str, Any]) -> bool:
    if item.get("escalated") == "stuck":
        return True
    if not _resolved(item, ("not_fixed", "partial")):
        return False
    history = [h for h in item.get("history") or [] if "value" in h]
    if not history:
        return False
    last = history[-1]
    return last.get("result") in ("converged", "agreed") and last.get("value") in ("not_fixed", "partial")


def route_verify_item(item: Mapping[str, Any]) -> tuple[str, str]:
    high = item.get("severity") in HIGH
    if _resolved(item, ("fixed", "obsolete")):
        return ("attention", "disputed") if fix_did_harm(item) else ("resolved", "")
    if item.get("declined"):
        return "attention", "agent_declined"
    if _stuck(item):
        return "attention", "stuck"
    if fix_did_harm(item):  # a harmful partial fix, or a split with a harm report
        return "attention", "disputed"
    if _resolved(item, ("not_fixed", "partial")):
        return "work", "not_fixed"
    return ("attention", "disputed") if high else ("archive", "")


# ---------------------------------------------------------------- attention entries
def _finding_positions(f: Mapping[str, Any]) -> list[dict[str, str]]:
    sup = f.get("support") or {}
    opinions = sup.get("severity_opinions") or {}
    by_family = sup.get("severity_by_family") or {}
    out: dict[str, str] = {}
    for fam in sup.get("raised_by") or []:
        out[fam] = f"raised it ({by_family.get(fam, f.get('severity', ''))})"
    for key, label in (("endorsed_by", "endorses"), ("disputed_by", "disputes"), ("cannot_verify", "can't verify")):
        for fam in sup.get(key) or []:
            out.setdefault(fam, label)
    for fam, op in opinions.items():
        out[fam] = f"{out.get(fam, 'says')}; says {op}"
    return [{"family": k, "position": v} for k, v in sorted(out.items())]


def _item_positions(item: Mapping[str, Any]) -> list[dict[str, str]]:
    out = []
    for p in item.get("positions") or []:
        pos = str(p.get("value", ""))
        if p.get("fix_harm") == "harm":
            pos += "; the fix did harm"
        out.append({"family": p.get("family", ""), "position": pos})
    shown = {p["family"] for p in out}
    notes = {h.get("family"): h.get("rationale", "") for h in item.get("harm_notes") or []}
    for fam in item.get("harm_by") or []:
        if fam not in shown:  # the author family: its `fixed` doesn't count, its harm report does
            why = f": {notes[fam]}" if notes.get(fam) else ""
            out.append({"family": fam, "position": f"the fix did harm (author family){why}"})
    return out


MAX_VIEW_CHARS = 320
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def _brief(text: Any) -> str:
    """At most two sentences and 320 characters: one family's view, for a person to skim."""
    flat = " ".join(str(text or "").split())
    out = " ".join(_SENTENCE_END_RE.split(flat)[:2])
    return out if len(out) <= MAX_VIEW_CHARS else out[: MAX_VIEW_CHARS - 1].rsplit(" ", 1)[0] + "…"


def _views(pairs: Iterable[tuple[str, str]]) -> list[dict[str, str]]:
    out: dict[str, str] = {}
    for fam, text in pairs:
        if fam and text and fam not in out:
            out[fam] = _brief(text)
    return [{"family": k, "view": v} for k, v in sorted(out.items())]


def _finding_views(f: Mapping[str, Any], disputes: Mapping[str, Mapping[str, Any]]) -> list[dict[str, str]]:
    """Each family's own words: a raiser's claim, else its stance's argument (endorsers too).

    The stances come from the finding's `support.stances`; `disputes` (`decisions_needed`) is
    only for reports written before that field existed."""
    raised = [(m.get("family", ""), m.get("claim", "")) for m in f.get("members") or [] if m.get("status", "active") == "active"]
    sup = f.get("support") or {}
    if "stances" in sup:
        positions = list(sup.get("stances") or [])
    else:
        positions = list((disputes.get(f.get("id", "")) or {}).get("positions") or [])
    argued = [
        (p.get("family", ""), f"{p.get('stance', '')}: {p.get('argument', '')}")
        for p in positions
        if p.get("stance") != "raised" and p.get("argument")
    ]
    return _views([*raised, *argued])


def _question_views(q: Mapping[str, Any]) -> list[dict[str, str]]:
    return _views(
        (p.get("family", ""), (f"prefers `{p['preferred_option']}`: " if p.get("preferred_option") else "") + str(p.get("argument", "")))
        for p in q.get("positions") or []
    )


def _item_views(i: Mapping[str, Any]) -> list[dict[str, str]]:
    pairs = [(p.get("family", ""), f"{p.get('value', '')}: {p.get('rationale', '')}") for p in i.get("positions") or []]
    if not i.get("harm_cleared"):
        pairs += [(h.get("family", ""), f"the fix did harm: {h.get('rationale', '')}") for h in i.get("harm_notes") or []]
    return _views(pairs)


def _question_positions(q: Mapping[str, Any]) -> list[dict[str, str]]:
    out = []
    for p in q.get("positions") or []:
        pref = p.get("preferred_option") or "-"
        out.append({"family": p.get("family", ""), "position": f"open {p.get('is_open', '')}, prefers `{pref}`"})
    return out


def _entry(
    *,
    eid: str,
    kind: str,
    reason: str,
    blocking: bool,
    severity: str,
    title: str,
    anchor: Mapping[str, Any] | None,
    positions: list[dict[str, str]],
    settle_by: Sequence[str],
    families: int,
    extra: Mapping[str, Any] | None = None,
    label: str = "",
) -> dict[str, Any]:
    settle = [s for s in settle_by if s] or [_SETTLE_FALLBACK[reason]]
    time_cost = "a glance" if reason in _GLANCE else ("a discussion" if reason == "decision" and blocking else "a few minutes")
    rank_key = [0 if blocking else 1, _REASON_RANK[reason], -SEVERITY_RANK.get(severity, 0), -families]
    why = ", ".join(
        x for x in ("blocking" if blocking else "not blocking", reason.replace("_", " "), severity or "", f"{families} families") if x
    )
    return {
        "id": eid,
        "label": label,
        "kind": kind,
        "reason": reason,
        "blocking": blocking,
        "severity": severity,
        "title": title,
        "anchor": dict(anchor) if anchor else None,
        "positions": positions,
        "settle_by": settle,
        "time_cost": time_cost,
        "rank_key": rank_key,
        "rank_why": why,
        **(extra or {}),
    }


def _work_entry(
    eid: str, kind: str, basis: str, src: Mapping[str, Any], *, split: Mapping[str, str] | None = None
) -> dict[str, Any]:
    entry = {
        "id": eid,
        "label": src.get("label", ""),
        "kind": kind,
        "basis": basis,
        "severity": src.get("severity", ""),
        "claim": src.get("claim", ""),
        "anchor": src.get("anchor"),
        "evidence": src.get("evidence", ""),
        "proposal": src.get("proposal", ""),
    }
    if split:
        entry["severity_split"] = dict(split)
    return entry


def _severity_views(f: Mapping[str, Any]) -> dict[str, str]:
    """Each family's severity, for a work entry whose families split on it."""
    sup = f.get("support") or {}
    views = dict(sup.get("severity_by_family") or {})
    views.update(sup.get("severity_opinions") or {})
    return views


def _stakes_entries(
    changed: Sequence[str], rules: Sequence[str]
) -> list[dict[str, Any]]:
    out = []
    for n, rule in enumerate(dict.fromkeys(rules), start=1):
        hits = sorted({p for p in changed if match_glob(p, rule)})
        if not hits:
            continue
        shown = ", ".join(f"`{p}`" for p in hits[:5]) + (f" (+{len(hits) - 5} more)" if len(hits) > 5 else "")
        out.append(
            _entry(
                eid=f"S{len(out) + 1}",
                kind="stakes",
                reason="high_stakes",
                blocking=False,
                severity="",
                title=f"Changes under `{rule}`: {shown}",
                anchor=None,
                positions=[],
                settle_by=[],
                families=0,
                extra={"rule": rule, "paths": hits, "rule_index": n},
                label="high-stakes-paths" if not out else f"high-stakes-paths-{len(out) + 1}",
            )
        )
    return out


# ---------------------------------------------------------------- the projection
def project(
    report: dict[str, Any],
    *,
    config: AttentionConfig | None = None,
    skipped_paths: Sequence[str] = (),
) -> dict[str, Any]:
    """Route everything in `report`; annotate each finding and item with `route`, and add
    `work`, `attention` and the counts to the report (in place). Returns the report."""
    cfg = config or AttentionConfig()
    panel = report.get("panel") or {}
    families = list(panel.get("families") or [])
    author_family = panel.get("author_family", "") if panel.get("author_model") else ""

    work: list[dict[str, Any]] = []
    attention: list[dict[str, Any]] = []
    archived: list[str] = []
    disputes = {d.get("id", ""): d for d in report.get("decisions_needed") or [] if d.get("kind") == "finding"}
    resolved: list[str] = []

    for f in report.get("findings") or []:
        dest, reason = route_finding(f, families=families, author_family=author_family)
        f["route"] = {"destination": dest, "reason": reason}
        if dest == "work":
            split = _severity_views(f) if severity_split(f, author_family) else None
            work.append(_work_entry(f["id"], "finding", reason, f, split=split))
        elif dest == "attention":
            # Blocking follows the panel's severity; rank and display follow the contested one, so
            # a disputed major the panel voted down shows as a major but doesn't block.
            high = f.get("severity") in HIGH
            severity = contested_severity(f)
            # Unsettled, single and overruled inform; but with two families a corroborated high
            # finding has both families behind it (only independence is missing), so it blocks.
            reduced_corroborated = reduced_panel(families) and f.get("tier") == "corroborated"
            blocking = high and (reason not in ("unsettled", "single", "overruled") or reduced_corroborated)
            settle = list(f.get("settle_by") or [])
            if reduced_corroborated and not settle:
                settle = [_SETTLE_REDUCED]
            if reason == "overruled":  # first, ahead of the disputers' own settle_by
                settle = [_overruled_settle(f), *settle]
            extra_f: dict[str, Any] = {"tier": f.get("tier"), "views": _finding_views(f, disputes)}
            if severity != f.get("severity"):
                extra_f["panel_severity"] = f.get("severity", "")
            attention.append(
                _entry(
                    eid=f["id"],
                    kind="finding",
                    reason=reason,
                    blocking=blocking,
                    severity=severity,
                    title=f.get("claim", ""),
                    anchor=f.get("anchor"),
                    positions=_finding_positions(f),
                    settle_by=settle,
                    families=len({p["family"] for p in _finding_positions(f)}),
                    extra=extra_f,
                    label=f.get("label", ""),
                )
            )
        else:
            archived.append(f["id"])

    for q in report.get("design_questions") or []:
        if q.get("tier") in ("dismissed", "withdrawn"):
            q["route"] = {"destination": "archive", "reason": ""}
            archived.append(q["id"])
            continue
        q["route"] = {"destination": "attention", "reason": "decision"}
        blocking = bool(q.get("blocking"))
        attention.append(
            _entry(
                eid=q["id"],
                kind="question",
                reason="decision",
                blocking=blocking,
                severity="major" if blocking else "minor",
                title=q.get("question", ""),
                anchor=q.get("anchor"),
                positions=_question_positions(q),
                settle_by=q.get("settle_by") or [],
                families=len(q.get("positions") or []),
                extra={"options": list(q.get("options") or []), "tier": q.get("tier"), "views": _question_views(q)},
                label=q.get("label", ""),
            )
        )

    for i in (report.get("verify") or {}).get("items") or []:
        dest, reason = route_verify_item(i)
        i["route"] = {"destination": dest, "reason": reason}
        if reason == "stuck":
            i["escalated"] = "stuck"
        if dest == "work":
            work.append(_work_entry(i["id"], "verify_item", reason, i))
        elif dest == "attention":
            # Blocking: stuck now or before (declining a stuck item doesn't unblock it), high, or a
            # fix that did harm at any severity.
            blocking = (
                reason == "stuck" or i.get("escalated") == "stuck" or i.get("severity") in HIGH or fix_did_harm(i)
            )
            extra: dict[str, Any] = {"value": i.get("value", ""), "views": _item_views(i)}
            if reason == "agent_declined":
                extra["agent_reason"] = i.get("declined", "")
            attention.append(
                _entry(
                    eid=i["id"],
                    kind="verify_item",
                    reason=reason,
                    blocking=blocking,
                    severity=i.get("severity", ""),
                    title=i.get("claim", ""),
                    anchor=i.get("anchor"),
                    positions=_item_positions(i),
                    settle_by=[],
                    families=len(i.get("positions") or []),
                    extra=extra,
                    label=i.get("label", ""),
                )
            )
        elif dest == "resolved":
            resolved.append(i["id"])
        else:
            archived.append(i["id"])

    changed = [*((report.get("artifact") or {}).get("source_paths") or []), *skipped_paths]
    stakes = _stakes_entries(changed, [*ALWAYS_STAKES_PATHS, *cfg.stakes_paths])
    uncovered = []
    if skipped_paths:
        shown = ", ".join(f"`{p}`" for p in list(skipped_paths)[:5])
        more = f" (+{len(skipped_paths) - 5} more)" if len(skipped_paths) > 5 else ""
        uncovered.append(
            _entry(
                eid="U1",
                kind="coverage",
                reason="uncovered",
                blocking=False,
                severity="",
                title=f"No reviewer saw these files (binary, or too large to include): {shown}{more}",
                anchor=None,
                positions=[],
                settle_by=[],
                families=0,
                extra={"paths": list(skipped_paths)},
                label="unreviewed-files",
            )
        )

    ranked = sorted([*attention, *stakes, *uncovered], key=lambda e: (e["rank_key"], _id_key(e["id"])))
    shown_items: list[dict[str, Any]] = []
    overflow: list[str] = []
    stakes_shown = 0
    for e in ranked:
        if e["reason"] == "high_stakes":
            if stakes_shown >= cfg.stakes_cap:
                overflow.append(e["id"])
                continue
        if len(shown_items) >= cfg.budget:
            overflow.append(e["id"])
            continue
        if e["reason"] == "high_stakes":
            stakes_shown += 1
        shown_items.append(e)

    work.sort(key=lambda w: (-SEVERITY_RANK.get(w["severity"], 0), _id_key(w["id"])))
    counts = Counter(w["severity"] for w in work)
    report["work"] = work
    report["attention"] = {
        "budget": cfg.budget,
        "header": {
            "work_counts": {s: counts[s] for s in ("blocker", "major", "minor", "nit") if counts[s]},
            "work_high": [
                {"id": w["id"], "label": w.get("label", ""), "severity": w["severity"], "claim": w["claim"]}
                for w in work
                if w["severity"] in HIGH
            ],
            "archived": len(archived),
            "resolved": len(resolved),
        },
        "items": shown_items,
        "more": len(overflow),
        "more_ids": overflow,
        "all_items": ranked,
    }
    report["work_remaining"] = len(work)
    report["attention_count"] = len(ranked)
    return report


def derive_verdict(report: Mapping[str, Any], family_verdicts: Mapping[str, str], verdict_q: int) -> str:
    """REDESIGN from a quorum of family verdicts; otherwise from the two lists."""
    if Counter(family_verdicts.values())["REDESIGN"] >= max(1, verdict_q):
        return "REDESIGN"
    work = report.get("work") or []
    items = (report.get("attention") or {}).get("all_items") or []
    if any(w.get("severity") in HIGH for w in work) or any(e.get("blocking") for e in items):
        return "REVISE"
    if work or any(e.get("reason") not in _NOT_DEFECTS for e in items):
        return "APPROVE_WITH_NITS"
    return "APPROVE"


def _id_key(eid: str) -> tuple[str, int]:
    m = re.match(r"^([A-Z]+)(\d+)$", eid)
    return (m.group(1), int(m.group(2))) if m else (eid, 0)
