"""The convergence report: its own schema (`protocol: "convergence"`), JSON and Markdown."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bigstuff.artifacts import LoadedArtifact
from bigstuff.schemas import SEVERITY_RANK
from bigstuff.storage import CONVERGENCE_PROTOCOL

from .anchors import AnchorCheck
from .ballots import BallotShape
from .items import HIGH, ItemsSetup, author_harm_cleared, family_values, fix_did_harm, verify_item_done
from .labels import LabelBook
from .matching import Proposal, section_heading_found
from .questions import merged_question, question_positions
from .state import FindingRecord, QuestionRecord, QuestionStanceRecord, SeatState, StanceRecord, id_key

if TYPE_CHECKING:
    from .engine import Cluster, ItemOutcome

TIER_ORDER = ("converged", "corroborated", "disputed", "single", "dismissed")


def _anchor_of(cluster_members: Sequence[FindingRecord]) -> FindingRecord:
    """The hub's anchor, unless it isn't a checked line anchor and another member's is."""
    hub = cluster_members[0]
    if hub.scope == "line" and hub.check.checked:
        return hub
    for status in ("verified", "relocated"):
        for f in cluster_members[1:]:
            if f.scope == "line" and f.check.status == status:
                return f
    return hub


def _anchor_json(f: FindingRecord) -> dict[str, Any]:
    a = f.draft.anchor
    return {
        "scope": a.scope,
        "path": f.check.path or a.path,
        "start_line": f.check.start_line or a.start_line,
        "end_line": f.check.end_line or a.end_line,
        "section": a.section,
        "quote": a.quote,
        "source": f.check.source,
        "status": f.check.status,
    }


def _seat_json(seat: SeatState) -> dict[str, Any]:
    return {
        "label": seat.reviewer_id,
        "slot": seat.slot,
        "runtime": seat.runtime,
        "provider": seat.provider,
        "requested_model": seat.requested_model,
        "family": seat.family,
        "model_source": seat.model_source,
        "effective_model": seat.effective_model,
        "failed_round": seat.failed_round,
        "uncounted_from_round": seat.uncounted_from,
        "verdicts": {str(r): v for r, v in sorted(seat.verdicts.items())},
        "timeline": seat.timeline,
    }


def build_report(
    *,
    session_id: str,
    created_at: datetime,
    completed_at: datetime,
    artifact: LoadedArtifact,
    session_dir: Path,
    outcome: str,
    verdict: str,
    family_verdicts: Mapping[str, str],
    degraded: bool,
    rounds_completed: int,
    families: Sequence[str],
    quorum: int,
    author_model: str,
    author_family: str,
    seats: Sequence[SeatState],
    findings: Mapping[str, FindingRecord],
    clusters: Sequence[Cluster],
    stances: Sequence[StanceRecord],
    proposals: Sequence[Proposal],
    edges: Mapping[frozenset[str], str],
    proposed_matches: Sequence[Mapping[str, str]],
    warnings: Sequence[str],
    first_finding_number: int = 1,
    first_question_number: int = 1,
    questions: Mapping[str, QuestionRecord] | None = None,
    question_clusters: Sequence[Cluster] = (),
    question_stances: Sequence[QuestionStanceRecord] = (),
    items_setup: ItemsSetup | None = None,
    item_outcomes: Mapping[str, ItemOutcome] | None = None,
    item_checks: Mapping[tuple[str, str], AnchorCheck] | None = None,
    shape: BallotShape | None = None,
) -> dict[str, Any]:
    questions = questions or {}
    item_outcomes = item_outcomes or {}
    shape = shape or BallotShape()
    ordered = sorted(
        clusters,
        key=lambda c: (-SEVERITY_RANK[c.severity], id_key(c.members[0])),  # type: ignore[index]
    )
    # Labels: carried items keep theirs; new findings and questions take a unique one.
    labels = LabelBook()
    for spec in items_setup.items if items_setup is not None else ():
        spec.label = labels.take(spec.label, spec.text)
    family_of_seat = {s.slot: s.family for s in seats}
    out_findings: list[dict[str, Any]] = []
    for n, c in enumerate(ordered, start=first_finding_number):
        members = [findings[m] for m in c.members]
        hub = members[0]
        label = labels.take(next((f.draft.label for f in members if f.draft.label), ""), hub.draft.claim)
        active = [f for f in members if f.active]
        member_ids = {f.internal_id for f in members}
        severity_by_family: dict[str, str] = {}
        for f in active:
            if f.family in families and SEVERITY_RANK[f.severity] > SEVERITY_RANK.get(severity_by_family.get(f.family, ""), -1):
                severity_by_family[f.family] = f.severity
        settle_by = list(
            dict.fromkeys(
                r.settle_by.strip()
                for r in stances
                if r.target_id in member_ids and r.stance in ("dispute", "cannot_verify") and r.settle_by.strip()
            )
        )
        raised_by = sorted({f.family for f in active})
        others = _family_stances(member_ids, stances, family_of_seat)
        anchor = _anchor_json(_anchor_of(members))
        if anchor["scope"] == "section":
            anchor["heading_found"] = section_heading_found(
                anchor["section"], artifact.sources.get(anchor["path"])
            )
        out_findings.append(
            {
                "id": f"F{n}",
                "label": label,
                "tier": c.tier.tier,
                "severity": c.severity,
                "stated_severity": c.start_severity,
                "severity_overridden": c.severity_overridden,
                "kind": hub.draft.kind,
                "category": hub.draft.category,
                "claim": hub.draft.claim,
                "evidence": hub.draft.evidence,
                "proposal": hub.proposal,
                "support": {
                    "raised_by": raised_by,
                    "independent_families": len({f.family for f in active if f.family in families}),
                    "endorsed_by": list(c.tier.endorsed_by),
                    "disputed_by": list(c.tier.disputed_by),
                    "cannot_verify": list(c.tier.cannot_verify),
                    "match_basis": c.match_basis,
                    "single_reason": c.tier.single_reason,
                    "severity_by_family": severity_by_family,
                    "severity_opinions": dict(sorted(c.opinions.items())),
                    # Each other counted family's stance and its argument.
                    "stances": [others[k] for k in sorted(others) if k not in raised_by],
                },
                "depends_on_intent": any(f.draft.depends_on_intent for f in active),
                "settle_by": settle_by,
                "anchor": anchor,
                "related_paths": sorted({p for f in members for p in f.draft.related_paths}),
                "members": [
                    {
                        "internal_id": f.internal_id,
                        "family": f.family,
                        "status": f.status,
                        "severity": f.severity,
                        "claim": f.draft.claim,
                        "anchor_status": f.check.status,
                        "round_raised": f.round_raised,
                    }
                    for f in members
                ],
            }
        )
    withdrawn = [
        {
            "internal_id": f.internal_id,
            "family": f.family,
            "severity": f.severity,
            "claim": f.draft.claim,
            "withdrawn_round": f.withdrawn_round,
        }
        for f in sorted(findings.values(), key=lambda f: id_key(f.internal_id))
        if f.status == "withdrawn"
    ]
    counted_families = set(families)
    out_questions = _questions_json(
        question_clusters, questions, question_stances, counted_families, family_of_seat, family_verdicts,
        start=first_question_number, labels=labels,
    )
    decisions_needed = _decision_map(out_questions, out_findings, stances, findings, family_of_seat, family_verdicts)
    extra: dict[str, Any] = {}
    if items_setup is not None:
        section = _items_json(items_setup, item_outcomes, item_checks or {}, family_of_seat, findings)
        if items_setup.mode == "verify":
            new_high = any(
                f["severity"] in HIGH and f["tier"] in ("converged", "corroborated", "disputed") for f in out_findings
            )
            # Not done: a high item not agreed fixed, or a fix that did harm at any severity.
            unresolved = [
                i for i in section["items"]
                if (i["severity"] in HIGH or fix_did_harm(i)) and not verify_item_done(i)
            ]
            section["status"] = "not_done" if (unresolved or new_high) else "done"
            section["previous_session"] = items_setup.previous_session
            section["verify_only"] = items_setup.verify_only
        extra[items_setup.mode] = section
    if shape.questions or decisions_needed:
        extra["design_questions"] = out_questions
        extra["decisions_needed"] = decisions_needed
    latest_scores = [s.scores[max(s.scores)] for s in seats if s.scores]
    enforced = Counter(
        bool(t.get("schema_enforced")) for s in seats for t in s.timeline if "schema_enforced" in t
    )
    meta = artifact.metadata.model_dump(mode="json")
    return {
        "protocol": CONVERGENCE_PROTOCOL,
        "session_id": session_id,
        "created_at": created_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "outcome": outcome,
        "verdict": verdict,
        "degraded": degraded,
        "rounds_completed": rounds_completed,
        "max_rounds": 2,
        # Where the next --verify run numbers from, so F and Q numbers never repeat in a loop.
        "numbering": {
            "next_finding": first_finding_number + len(out_findings),
            "next_question": first_question_number + len(out_questions),
        },
        "mean_score": round(sum(latest_scores) / len(latest_scores), 2) if latest_scores else 0.0,
        "score_spread": round(max(latest_scores) - min(latest_scores), 2) if latest_scores else 0.0,
        "panel": {
            "families": list(families),
            "quorum": quorum,
            "author_model": author_model,
            "author_family": author_family,
            # Two families: the reduced mode.
            "reduced": len(families) == 2,
        },
        "verdicts_by_family": dict(family_verdicts),
        "tier_counts": dict(Counter(f["tier"] for f in out_findings)),
        "schema_enforced": {"true": enforced[True], "false": enforced[False]},
        "artifact": meta,
        "findings": out_findings,
        "withdrawn": withdrawn,
        "matching": {
            "proposed_pairs": len(proposals),
            "confirmed_edges": [
                {"pair": sorted(e, key=id_key), "basis": b} for e, b in sorted(edges.items(), key=lambda kv: sorted(kv[0], key=id_key))
            ],
            "proposed_matches": list(proposed_matches),
        },
        **extra,
        "seats": [_seat_json(s) for s in seats],
        "warnings": list(warnings),
        "session_dir": str(session_dir),
        "report_markdown_path": str(session_dir / "report.md"),
        "report_json_path": str(session_dir / "report.json"),
    }


def _questions_json(
    qclusters: Sequence[Cluster],
    questions: Mapping[str, QuestionRecord],
    stances: Sequence[QuestionStanceRecord],
    counted_families: set[str],
    family_of_seat: Mapping[str, str],
    family_verdicts: Mapping[str, str],
    *,
    start: int = 1,
    labels: LabelBook | None = None,
) -> list[dict[str, Any]]:
    labels = labels or LabelBook()
    ordered = sorted(qclusters, key=lambda c: (c.severity != "major", id_key(c.members[0])))
    out: list[dict[str, Any]] = []
    for n, c in enumerate(ordered, start=start):
        members = [questions[m] for m in c.members]
        ids = set(c.members)
        merged = merged_question(members)
        label = labels.take(next((q.draft.label for q in members if q.draft.label), ""), merged["question"])
        out.append(
            {
                "id": f"Q{n}",
                "label": label,
                **merged,
                "positions": question_positions(
                    members,
                    [s for s in stances if s.target_id in ids],
                    counted_families=counted_families,
                    family_of_seat=family_of_seat,
                ),
                "tier": c.tier.tier,
                "support": {
                    "raised_by": sorted({q.family for q in members}),
                    "endorsed_by": list(c.tier.endorsed_by),
                    "disputed_by": list(c.tier.disputed_by),
                    "cannot_verify": list(c.tier.cannot_verify),
                    "single_reason": c.tier.single_reason,
                },
                "anchor": _anchor_json(members[0]),  # type: ignore[arg-type]
                "members": [{"internal_id": q.internal_id, "family": q.family} for q in members],
            }
        )
    return out


_STANCE_RANK = {"dispute": 0, "cannot_verify": 1, "endorse": 2}
_STANCE_VERB = {"dispute": "disputes", "cannot_verify": "can't verify", "endorse": "endorses"}


def _family_stances(
    member_ids: set[str], stances: Sequence[StanceRecord], family_of_seat: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    """Each family's most negative counted stance on a cluster's members, with that stance's
    evidence. `stances` are the counted ones; the caller drops the raisers' own families."""
    out: dict[str, dict[str, Any]] = {}
    for r in stances:
        fam = family_of_seat.get(r.seat, "")
        if r.target_id not in member_ids or not fam:
            continue
        prev = out.get(fam)
        if prev is None or _STANCE_RANK[r.stance] < _STANCE_RANK[prev["stance"]]:
            out[fam] = {"family": fam, "stance": r.stance, "argument": r.evidence}
    return out


def _decision_map(
    out_questions: Sequence[Mapping[str, Any]],
    out_findings: Sequence[Mapping[str, Any]],
    stances: Sequence[StanceRecord],
    findings: Mapping[str, FindingRecord],
    family_of_seat: Mapping[str, str],
    family_verdicts: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Converged questions, then blocking ones, then disputed findings by severity, then the
    remaining open questions, then a verdict split. Questions the panel dismissed as already
    settled are left out. It records no answers."""
    open_qs = [q for q in out_questions if q["tier"] not in ("dismissed", "withdrawn")]
    converged = [q for q in open_qs if q["tier"] == "converged"]
    blocking = [q for q in open_qs if q["blocking"] and q not in converged]
    rest = [q for q in open_qs if q not in converged and q not in blocking]
    entries: list[dict[str, Any]] = [{"kind": "question", **q} for q in [*converged, *blocking]]
    for f in out_findings:  # already ordered by severity
        if f["tier"] != "disputed":
            continue
        member_ids = {m["internal_id"] for m in f["members"]}
        positions: dict[str, dict[str, Any]] = {}
        for fam in f["support"]["raised_by"]:
            positions[fam] = {"family": fam, "stance": "raised", "argument": f["evidence"]}
        for fam, p in _family_stances(member_ids, stances, family_of_seat).items():
            positions.setdefault(fam, p)
        entries.append(
            {
                "kind": "finding",
                "id": f["id"],
                "label": f["label"],
                "question": f["claim"],
                "options": [],
                "blocking": f["severity"] in HIGH,
                "positions": [positions[k] for k in sorted(positions)],
                "settle_by": [],
                "tier": "disputed",
            }
        )
    entries += [{"kind": "question", **q} for q in rest]
    if len(set(family_verdicts.values())) > 1:
        entries.append(
            {
                "kind": "verdict",
                "id": "V",
                "question": "Is the artifact ready?",
                "options": sorted(set(family_verdicts.values())),
                "blocking": False,
                "positions": [{"family": k, "verdict": v} for k, v in sorted(family_verdicts.items())],
                "settle_by": [],
                "tier": "split",
            }
        )
    return entries


def _check_json(c: AnchorCheck | None, fallback: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(fallback)
    if c is not None:
        if c.checked:
            out.update(path=c.path, start_line=c.matched_start or c.start_line, end_line=c.matched_end or c.end_line)
        out["status"] = c.status
    return out


def _items_json(
    setup: ItemsSetup,
    outcomes: Mapping[str, ItemOutcome],
    checks: Mapping[tuple[str, str], AnchorCheck],
    family_of_seat: Mapping[str, str],
    findings: Mapping[str, FindingRecord],
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for spec in setup.items:
        o = outcomes.get(spec.item_id)
        votes = o.votes if o else []
        fv = family_values(votes)
        positions = []
        for fam in sorted(fv):
            seat_votes = [v for v in votes if v.family == fam and v.counted]
            harms = {v.fix_harm for v in seat_votes if v.fix_harm}
            fix_harm = next((h for h in ("harm", "unknown", "none") if h in harms), "")
            positions.append(
                {
                    "family": fam,
                    "value": fv[fam],
                    "seat_values": sorted({v.value for v in seat_votes}),
                    "fix_harm": fix_harm,
                    "rationale": seat_votes[0].rationale if seat_votes else "",
                    "anchor_status": [
                        checks[(v.seat, spec.item_id)].status for v in seat_votes if (v.seat, spec.item_id) in checks
                    ],
                }
            )
        excluded = [
            {"family": v.family, "value": v.value, "rationale": v.rationale} for v in votes if not v.counted
        ]
        # Harm reports from every seat that counts in its round, the author family's included:
        # the author rule drops its `fixed`, not its report that the fix did harm.
        harm_by = sorted({v.family for v in votes if v.seat_counted and v.fix_harm == "harm"})
        harm_notes = [
            {"family": v.family, "rationale": v.rationale}
            for v in votes
            if v.seat_counted and v.fix_harm == "harm"
        ]
        entry: dict[str, Any] = {
            "id": spec.item_id,
            "label": spec.label,
            "origin": spec.origin,
            "result": o.result.result if o else "split",
            "value": o.result.value if o else "",
            "reason": o.result.reason if o else "insufficient_votes",
            "routed_to_round2": bool(o and o.routed),
            "positions": positions,
            "excluded_votes": excluded,
            "harm_by": harm_by,
            "harm_notes": harm_notes,
            "claim": spec.text,
            "severity": spec.severity,
            "evidence": spec.detail.get("evidence", ""),
            "proposal": spec.detail.get("proposal", ""),
            "anchor": _check_json(spec.check, spec.anchor),
            "raised_again_by": list(spec.raised_again_by),
            "absorbed_findings": sorted(spec.absorbed, key=id_key),
            "history": spec.detail.get("history", []),
            "escalated": spec.detail.get("escalated", ""),
            "declined": spec.detail.get("declined", ""),
        }
        # Only the author family reported harm, and two or more families found none: not counted.
        entry["harm_cleared"] = author_harm_cleared(entry)
        items.append(entry)
    return {"items": items}


def _anchor_md(a: Mapping[str, Any]) -> str:
    if a.get("scope") == "global":
        return "global"
    if a.get("scope") == "section":
        return f"`{a.get('path', '')}` § {a.get('section', '')}"
    status = f", anchor {a['status']}" if a.get("status") else ""
    return f"`{a.get('path', '')}:{a.get('start_line', 0)}-{a.get('end_line', 0)}`{status}"


def _name(e: Mapping[str, Any]) -> str:
    """`skill-duration (F4)`, or the bare ID when there is no label."""
    return f"{e['label']} ({e['id']})" if e.get("label") else str(e.get("id", ""))


def _attention_md(report: Mapping[str, Any]) -> list[str]:
    att = report.get("attention")
    if att is None:
        return []
    head = att["header"]
    counts = ", ".join(f"{n} {s}" for s, n in head["work_counts"].items()) or "nothing"
    lines = ["## Needs your attention", ""]
    tail = "".join(f"; {head[k]} {k}" for k in ("resolved", "archived") if head.get(k))
    lines.append(f"- **Agent queue:** {counts}{tail}")
    lines += [f"  - {_name(w)} [{w['severity'].upper()}] {w['claim']}" for w in head["work_high"]]
    if not att["items"]:
        lines += ["", "Nothing needs a person.", ""]
    else:
        lines.append("")
        for n, e in enumerate(att["items"], start=1):
            tag = " [BLOCKING]" if e["blocking"] else ""
            sev = f" [{e['severity'].upper()}]" if e["severity"] else ""
            if e.get("panel_severity"):
                sev += f" (panel: {e['panel_severity']})"
            lines.append(f"### {n}. {_name(e)}{tag}{sev} {e['title']}")
            lines.append("")
            lines.append(f"- **Why you:** {e['reason'].replace('_', ' ')} ({e['time_cost']}; ranked: {e['rank_why']})")
            if e.get("anchor") and e["anchor"].get("scope"):
                lines.append(f"- **Where:** {_anchor_md(e['anchor'])}")
            if e.get("agent_reason"):
                lines.append(f"- **The agent's reason:** {e['agent_reason']}")
            if e.get("options"):
                lines.append("- **Options:** " + "; ".join(f"`{o}`" for o in e["options"]))
            for p in e["positions"]:
                lines.append(f"- {p['family']}: {p['position']}")
            for v in e.get("views") or []:
                lines.append(f"  - *{v['family']}:* {v['view']}")
            lines.append("- **Settle by:** " + "; ".join(e["settle_by"]))
            lines.append("")
    if att["more"]:
        lines += [f"{att['more']} more below the budget of {att['budget']}: {', '.join(att['more_ids'])}.", ""]
    work = report.get("work") or []
    if work:
        lines += [f"## Agent queue ({len(work)})", ""]
        for w in work:
            where = _anchor_md(w["anchor"]) if w.get("anchor") and w["anchor"].get("scope") else "-"
            split = w.get("severity_split")
            note = "; families split on severity: " + ", ".join(f"{k} {v}" for k, v in sorted(split.items())) if split else ""
            lines.append(f"- **{_name(w)}** [{w['severity'].upper()}] {w['claim']} ({where}; {w['basis']}{note})")
            if w.get("proposal"):
                lines.append(f"  - Fix: {w['proposal']}")
        lines.append("")
    return lines


def render_lean_markdown(report: Mapping[str, Any]) -> str:
    """Only what needs the person: each item with every family's view in a sentence or two. The
    agent's queue is one count line; the full report has the rest."""
    panel = report["panel"]
    att = report.get("attention") or {}
    items = list(att.get("all_items") or att.get("items") or [])
    lines = [
        f"# Bigstuff: {report['artifact']['title']}",
        "",
        f"Verdict {report['verdict']} · panel {', '.join(panel['families'])} · session `{report['session_id']}`",
        "",
        f"## Decisions for you ({len(items)})",
        "",
    ]
    if not items:
        lines += ["Nothing needs you.", ""]
    for e in items:
        holds = " (holds up the plan)" if e.get("blocking") else ""
        if e.get("panel_severity"):
            holds += f" (raised as {e['severity']}; the panel says {e['panel_severity']})"
        lines.append(f"- **{_name(e)}**{holds}: {e['title']}")
        if e.get("reason") == "overruled" and e.get("settle_by"):
            # Lean output shows no settle text, except this: the item would look like any other.
            lines.append(f"  - *Overruled:* {e['settle_by'][0]}")
        for v in e.get("views") or []:
            # The title is the first raiser's claim: don't print it twice.
            view = "raised it." if v["view"].strip() == str(e["title"]).strip() else v["view"]
            lines.append(f"  - *{v['family']}:* {view}")
        if not e.get("views"):
            lines += [f"  - *{p['family']}:* {p['position']}" for p in e.get("positions") or []]
        if e.get("agent_reason"):
            lines.append(f"  - *The agent declined it:* {e['agent_reason']}")
        if e.get("options"):
            lines.append("  - Options: " + " · ".join(e["options"]))
    work = report.get("work") or []
    counts = (att.get("header") or {}).get("work_counts") or {}
    handled = ", ".join(f"{n} {k}" for k, n in counts.items())
    lines += [
        "",
        f"The agent's queue: {len(work)} item(s)" + (f" ({handled})" if handled else "") + ". "
        f"Full report: {report.get('report_markdown_path', '')}",
    ]
    return "\n".join(lines).rstrip() + "\n"


def render_report_markdown(report: Mapping[str, Any]) -> str:
    panel = report["panel"]
    lines = [
        f"# Bigstuff convergence report: {report['artifact']['title']}",
        "",
        f"- **Outcome:** {report['outcome']}",
        f"- **Verdict:** {report['verdict']}",
        f"- **Rounds:** {report['rounds_completed']} of {report['max_rounds']}"
        + (" (degraded: a seat failed)" if report["degraded"] else ""),
        f"- **Panel:** {', '.join(panel['families'])} (quorum {panel['quorum']}"
        + ("; two families, reduced mode)" if panel.get("reduced") else ")")
        + (f"; author model {panel['author_model']} ({panel['author_family']})" if panel["author_model"] else ""),
        "- **Verdicts by family:** "
        + (", ".join(f"{k}: {v}" for k, v in sorted(report["verdicts_by_family"].items())) or "none"),
        "- **Tiers:** "
        + (", ".join(f"{t} {report['tier_counts'][t]}" for t in TIER_ORDER if t in report["tier_counts"]) or "no findings"),
        "",
    ]
    lines += _attention_md(report)
    if report.get("findings") or report.get("verify"):
        lines += ["# Detail", ""]
    for tier in TIER_ORDER:
        items = [f for f in report["findings"] if f["tier"] == tier]
        if not items:
            continue
        lines += [f"## {tier.capitalize()} ({len(items)})", ""]
        for f in items:
            sup = f["support"]
            sev = f["severity"].upper()
            if f["severity_overridden"]:
                sev += f" (stated {f['stated_severity']})"
            who = [f"raised by {', '.join(sup['raised_by'])}"]
            if sup["endorsed_by"]:
                who.append(f"endorsed by {', '.join(sup['endorsed_by'])}")
            if sup["disputed_by"]:
                who.append(f"disputed by {', '.join(sup['disputed_by'])}")
            if sup["cannot_verify"]:
                who.append(f"unverifiable for {', '.join(sup['cannot_verify'])}")
            if sup["single_reason"]:
                who.append(f"reason: {sup['single_reason']}")
            if sup["match_basis"]:
                who.append(f"match: {sup['match_basis']}")
            lines += [
                f"### {_name(f)} [{sev}] {f['claim']}",
                "",
                f"- {_anchor_md(f['anchor'])}; {f['kind']}, {f['category']}",
                f"- {'; '.join(who)}",
                f"- **Evidence:** {f['evidence']}",
                f"- **Proposal:** {f['proposal']}",
                *(
                    f"- **{p['family']} {_STANCE_VERB.get(p['stance'], p['stance'])}:** {p['argument']}"
                    for p in sup.get("stances") or []
                    if p.get("argument")
                ),
                "",
            ]
    if "verify" in report:
        v = report["verify"]
        lines += [f"## Verify ({v['status']}; previous session `{v['previous_session']}`)", ""]
        for i in v["items"]:
            value = i["value"] or "split"
            lines.append(
                f"- **{_name(i)}** [{i['severity'].upper()}] {i['claim']}: **{value}** ({i['result']}"
                + (f", {i['reason']}" if i["reason"] else "")
                + ")"
                + (f"; raised again by {', '.join(i['raised_again_by'])}" if i["raised_again_by"] else "")
            )
            lines += [f"  - {p['family']}: {p['value']}: {p['rationale']}" for p in i["positions"]]
            for h in i.get("harm_notes") or []:
                if h["family"] not in {p["family"] for p in i["positions"]}:
                    cleared = "; outweighed by the families that found no harm" if i.get("harm_cleared") else ""
                    lines.append(f"  - {h['family']} (author family): the fix did harm{cleared}: {h['rationale']}")
        lines.append("")
    if report.get("decisions_needed"):
        lines += ["## Decisions needed", ""]
        for d in report["decisions_needed"]:
            tag = " [BLOCKING]" if d.get("blocking") else ""
            lines.append(f"### {_name(d)}{tag} {d['question']} ({d['tier']})")
            lines.append("")
            if d["options"]:
                lines.append("- **Options:** " + "; ".join(f"`{o}`" for o in d["options"]))
            for p in d["positions"]:
                if d["kind"] == "question":
                    lines.append(f"- {p['family']}: open {p['is_open']}, prefers `{p['preferred_option'] or '-'}`: {p['argument']}")
                elif d["kind"] == "finding":
                    lines.append(f"- {p['family']}: {p['stance']}: {p['argument']}")
                else:
                    lines.append(f"- {p['family']}: {p['verdict']}")
            if d.get("settle_by"):
                lines.append("- **Settle by:** " + "; ".join(d["settle_by"]))
            lines.append("")
    if report["withdrawn"]:
        lines += ["## Withdrawn", ""]
        lines += [f"- `{w['internal_id']}` ({w['family']}): {w['claim']}" for w in report["withdrawn"]]
        lines.append("")
    lines += [
        "## Seats",
        "",
        "| Reviewer | Provider | Family | Model | Source | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for s in report["seats"]:
        notes = []
        if s.get("provider"):
            notes.append(f"model as requested from {s['provider']}; the endpoint is trusted")
        if s["failed_round"]:
            notes.append(f"failed in round {s['failed_round']}")
        if s["uncounted_from_round"]:
            notes.append(f"not counted from round {s['uncounted_from_round']}")
        lines.append(
            f"| {s['label']} | {s.get('provider') or '-'} | {s['family']} | {s['effective_model'] or '-'} "
            f"| {s['model_source']} | {'; '.join(notes)} |"
        )
    if report["warnings"]:
        lines += ["", "## Warnings", ""]
        lines += [f"- {w}" for w in report["warnings"]]
    return "\n".join(lines).rstrip() + "\n"
