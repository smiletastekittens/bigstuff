"""One family's view of a finished session: everything it said, and what became of it.

It reads only the session's files: `report.json` (the outcome), the last round's `state.json`
(the engine's checked stances; cumulative across rounds) and the ballots (scores, summary, own
updates; and stances when there is no `state.json`). Which votes counted comes from
`counting.py`, the rules the engine itself uses.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .attention import HIGH, contested_severity
from .items import ItemVote, latest_votes
from .counting import (
    REASONS,
    SEAT_REASONS,
    current_records,
    opinion_uncounted_reason,
    seat_counts_in,
    vote_uncounted_reason,
)
from .tiers import family_severity_opinion, most_negative_stance, most_negative_verdict

_VERB = {"dispute": "disputes", "cannot_verify": "can't verify", "endorse": "endorses"}
_DOUBT = ("dispute", "cannot_verify")


class FamilyViewError(ValueError):
    """The view can't be built: no such family, or the session isn't a finished convergence one."""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _round_dirs(session_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for d in session_dir.glob("round_*"):
        try:
            out.append((int(d.name.split("_", 1)[1]), d))
        except (IndexError, ValueError):
            continue
    return sorted(out)


def _ballot_files(round_dir: Path, slot: str) -> list[Path]:
    """A turn's records: the ballot, then a repair's, then rejected ones (engine `_persist_turn`)."""
    base = slot.replace(" ", "_")
    names = (base, f"{base}_repair", f"{base}_rejected", f"{base}_repair_rejected")
    return [p for n in names if (p := round_dir / "ballots" / f"{n}.json").is_file()]


def _accepted_ballot(round_dir: Path, slot: str) -> dict[str, Any] | None:
    for p in reversed(_ballot_files(round_dir, slot)[:2]):  # a repair supersedes the first answer
        b = _read_json(p)
        if isinstance(b, dict) and b.get("accepted") and isinstance(b.get("ballot"), dict):
            return b["ballot"]
    return None


def _and(names: Iterable[str]) -> str:
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _destination(f: Mapping[str, Any]) -> str:
    route = f.get("route") or {}
    dest, reason = route.get("destination", ""), route.get("reason", "")
    if not dest:
        return ""
    return {"work": "the agent", "attention": "the person", "archive": "the archive"}.get(dest, dest) + (
        f" ({reason})" if reason and dest == "attention" else ""
    )


def build_family_view(session_dir: Path, family: str) -> dict[str, Any]:
    session_dir = Path(session_dir)
    report = _read_json(session_dir / "report.json")
    if not isinstance(report, dict):
        raise FamilyViewError(
            f"No report.json in {session_dir}: the session hasn't finished, and identities stay hidden until it does."
        )
    if report.get("protocol") != "convergence":
        raise FamilyViewError("This session used the retired debate protocol; the family view needs a convergence session.")

    panel = report.get("panel") or {}
    families = list(panel.get("families") or [])
    author = str(panel.get("author_family") or "") if panel.get("author_model") else ""
    seats = [s for s in report.get("seats") or [] if s.get("slot")]
    known = sorted({*families, *(str(s.get("family") or "") for s in seats)} - {""})
    fam = next((f for f in known if f.lower() == family.strip().lower()), None)
    if fam is None:
        raise FamilyViewError(f"No family '{family}' in session {report.get('session_id', '')}. Its families: {', '.join(known)}.")

    seat_by_slot = {s["slot"]: s for s in seats}
    slot_by_letter = {s["slot"].split()[-1]: s["slot"] for s in seats}
    my_seats = [s for s in seats if s.get("family") == fam]
    my_slots = {s["slot"] for s in my_seats}
    notes: list[str] = []

    def seat_family(slot: str) -> str:
        return str((seat_by_slot.get(slot) or {}).get("family") or "unknown")

    def uncounted_from(slot: str) -> int:
        return int((seat_by_slot.get(slot) or {}).get("uncounted_from_round") or 0)

    def counted_in(slot: str, rnd: int) -> bool:
        return slot in seat_by_slot and seat_counts_in(seat_family(slot), uncounted_from(slot), rnd)

    def reason_for(slot: str, rnd: int, context: str, value: str, own: bool = False) -> str:
        return vote_uncounted_reason(
            family=seat_family(slot),
            uncounted_from=uncounted_from(slot),
            round_number=rnd,
            panel_families=families,
            author_family=author,
            context=context,
            value=value,
            own_member=own,
        )

    rounds = _round_dirs(session_dir)
    # The engine's records, from the last round's state.json; else the accepted ballots.
    state = next((s for _, d in reversed(rounds) if isinstance(s := _read_json(d / "state.json"), dict)), None)
    ballots: dict[tuple[int, str], dict[str, Any]] = {}
    for rnd, d in rounds:
        for slot in seat_by_slot:
            if (b := _accepted_ballot(d, slot)) is not None:
                ballots[(rnd, slot)] = b

    member_slot: dict[str, str] = {}
    if state:
        for rec in [*(state.get("findings") or []), *(state.get("questions") or [])]:
            if rec.get("internal_id") and rec.get("slot"):
                member_slot[rec["internal_id"]] = rec["slot"]

    def slot_of(internal_id: str) -> str:
        return member_slot.get(internal_id) or slot_by_letter.get(internal_id.split("-", 1)[0], "")

    if state:
        f_records = [SimpleNamespace(**r) for r in state.get("stances") or []]
        q_records = [SimpleNamespace(**r) for r in state.get("question_stances") or []]
    else:
        notes.append("No state.json: stances come from the accepted ballots.")
        f_records, q_records = [], []
        for (rnd, slot), b in sorted(ballots.items()):
            for r in b.get("peer_stances") or []:
                f_records.append(SimpleNamespace(seat=slot, round_number=rnd, **{k: r.get(k, "") for k in (
                    "target_id", "stance", "severity_opinion", "evidence")}))
            for r in b.get("question_stances") or []:
                q_records.append(SimpleNamespace(seat=slot, round_number=rnd, target_id=r.get("question_id", ""), **{
                    k: r.get(k, "") for k in ("is_open", "preferred_option", "argument")}))
    f_current = current_records(sorted(f_records, key=lambda r: r.round_number), counted_in)
    q_current = current_records(sorted(q_records, key=lambda r: r.round_number), counted_in)

    findings = list(report.get("findings") or [])
    questions = list(report.get("design_questions") or [])
    # Members withdrawn in round 2 leave the clusters but keep the stances cast on them.
    gone = [
        {"id": w["internal_id"], "label": "", "severity": w.get("severity", ""), "claim": w.get("claim", ""),
         "tier": "withdrawn", "support": {"raised_by": [w.get("family", "")]}, "members": [dict(w)]}
        for w in report.get("withdrawn") or [] if w.get("internal_id")
    ]
    targets = [*findings, *gone]
    finding_of = {m["internal_id"]: f for f in targets for m in f.get("members") or [] if m.get("internal_id")}
    question_of = {m["internal_id"]: q for q in questions for m in q.get("members") or [] if m.get("internal_id")}

    # ------------------------------------------------------------ seats, verdicts, summaries
    def final_verdict(seat: Mapping[str, Any]) -> tuple[int, str]:
        verdicts = {int(k): v for k, v in (seat.get("verdicts") or {}).items()}
        counted = [r for r in verdicts if counted_in(seat["slot"], r)]
        r = max(counted or verdicts or [0])
        return r, verdicts.get(r, "")

    def family_final(f: str) -> tuple[str, str]:
        """(verdict, why not counted) from the family's seats, as the engine picks it."""
        picks = [(seat, *final_verdict(seat)) for seat in seats if seat.get("family") == f]
        picks = [(seat, r, v) for seat, r, v in picks if v]
        verdict = most_negative_verdict(v for _, _, v in picks) or ""
        why = next((reason_for(seat["slot"], r, "verdict", v) for seat, r, v in picks if v == verdict), "")
        return verdict, why

    seat_views = []
    for seat in my_seats:
        slot = seat["slot"]
        verdicts = [
            {"round": int(r), "verdict": v, "uncounted": reason_for(slot, int(r), "verdict", v)}
            for r, v in sorted((seat.get("verdicts") or {}).items(), key=lambda kv: int(kv[0]))
        ]
        last = next(((rnd, b) for (rnd, s), b in sorted(ballots.items(), reverse=True) if s == slot), None)
        seat_views.append(
            {
                "slot": slot,
                "label": seat.get("label", ""),
                "runtime": seat.get("runtime", ""),
                "model": seat.get("effective_model") or seat.get("requested_model") or "",
                "failed_round": int(seat.get("failed_round") or 0),
                "uncounted_from_round": uncounted_from(slot),
                "verdicts": verdicts,
                "scores": (last[1].get("scores") if last else None) or {},
                "summary": (last[1].get("summary") if last else "") or "",
                "summary_round": last[0] if last else 0,
                "ballots": [str(p.resolve()) for _, d in rounds for p in _ballot_files(d, slot)],
            }
        )
        if seat_views[-1]["failed_round"]:
            notes.append(f"{slot} failed in round {seat_views[-1]['failed_round']}: its votes from that round are missing.")
        if seat_views[-1]["uncounted_from_round"]:
            notes.append(
                f"{slot}: a different model family answered from round {seat_views[-1]['uncounted_from_round']}; "
                "its later votes are recorded but not counted."
            )

    my_verdict, my_verdict_why = family_final(fam)
    others = {f: family_final(f)[0] for f in families if f != fam}
    others = {f: v for f, v in others.items() if v}
    top = Counter(others.values()).most_common(1)
    majority = top[0][0] if top and top[0][1] > len(others) / 2 else ""

    # ------------------------------------------------------------ findings it raised
    updates: dict[str, dict[str, Any]] = {}
    for (_, slot), b in sorted(ballots.items()):
        if slot in my_slots:
            for u in b.get("own_updates") or []:
                if u.get("finding_id"):
                    updates[u["finding_id"]] = dict(u)

    raised = []
    covered: set[str] = set()
    for f in findings:
        mine = [m for m in f.get("members") or [] if slot_of(m.get("internal_id", "")) in my_slots]
        if not mine:
            continue
        covered.update(m["internal_id"] for m in mine)
        sup = f.get("support") or {}
        raised.append(
            {
                "id": f.get("id", ""),
                "label": f.get("label") or "",
                "severity": f.get("severity", ""),
                "stated_severity": f.get("stated_severity") or f.get("severity", ""),
                "contested_severity": contested_severity(f),
                "claim": f.get("claim", ""),
                "tier": f.get("tier", ""),
                "destination": _destination(f),
                "raised_with": [x for x in sup.get("raised_by") or [] if x != fam],
                "endorsed_by": [x for x in sup.get("endorsed_by") or [] if x != fam],
                "disputed_by": [x for x in sup.get("disputed_by") or [] if x != fam],
                "cannot_verify": [x for x in sup.get("cannot_verify") or [] if x != fam],
                "severity_opinions": dict(sup.get("severity_opinions") or {}),
                "own_updates": [updates[m["internal_id"]] for m in mine if m["internal_id"] in updates],
                "answered_as": sorted({m["family"] for m in mine if m.get("family") and m["family"] != fam}),
            }
        )
    withdrawn = [
        w for w in report.get("withdrawn") or [] if slot_of(w.get("internal_id", "")) in my_slots and w["internal_id"] not in covered
    ]

    # ------------------------------------------------------------ its stances on others' findings
    by_finding: dict[str, list[Any]] = {}
    for r in f_current:
        f = finding_of.get(r.target_id)
        if r.seat not in my_slots or f is None or slot_of(r.target_id) == r.seat:
            continue
        if any(slot_of(m.get("internal_id", "")) in my_slots for m in f.get("members") or []):
            continue  # it raised this finding too: shown under the findings it raised
        by_finding.setdefault(f["id"], []).append(r)
    stances = []
    for f in targets:
        recs = by_finding.get(f.get("id", ""))
        if not recs:
            continue
        sup = f.get("support") or {}
        why = {id(r): reason_for(r.seat, r.round_number, "finding", r.stance) for r in recs}
        counted = [r for r in recs if not why[id(r)]]
        stance = most_negative_stance(r.stance for r in (counted or recs)) or ""
        uncounted = "" if counted else next(why[id(r)] for r in recs if r.stance == stance)
        ops = [r for r in recs if r.severity_opinion]
        opinion = family_severity_opinion(r.severity_opinion for r in ops) or ""
        op_why = ""
        if opinion:
            r0 = next(r for r in ops if r.severity_opinion == opinion)
            op_why = why[id(r0)] if why[id(r0)] in SEAT_REASONS else opinion_uncounted_reason(
                family=fam,
                opinion=opinion,
                stated=f.get("stated_severity") or f.get("severity", ""),
                raiser_families=sup.get("raised_by") or [],
                author_family=author,
            )
        stances.append(
            {
                "id": f.get("id", ""),
                "label": f.get("label") or "",
                "severity": f.get("severity", ""),
                "claim": f.get("claim", ""),
                "raised_by": list(sup.get("raised_by") or []),
                "endorsed_by": [x for x in sup.get("endorsed_by") or [] if x != fam],
                "disputed_by": [x for x in sup.get("disputed_by") or [] if x != fam],
                "tier": f.get("tier", ""),
                "destination": _destination(f),
                "stance": stance,
                "uncounted": uncounted,
                "severity_opinion": opinion,
                "opinion_uncounted": op_why,
                "arguments": list(dict.fromkeys(str(r.evidence).strip() for r in recs if str(r.evidence or "").strip())),
            }
        )

    # ------------------------------------------------------------ questions and verify items
    q_raised = [
        {"id": q.get("id", ""), "label": q.get("label") or "", "question": q.get("question", ""), "tier": q.get("tier", "")}
        for q in questions
        if any(slot_of(m.get("internal_id", "")) in my_slots for m in q.get("members") or [])
    ]
    answers = []
    for q in questions:
        recs = [r for r in q_current if r.seat in my_slots and question_of.get(r.target_id) is q and slot_of(r.target_id) != r.seat]
        if not recs:
            continue
        r = recs[-1]
        answers.append(
            {
                "id": q.get("id", ""),
                "label": q.get("label") or "",
                "question": q.get("question", ""),
                "is_open": r.is_open,
                "preferred_option": getattr(r, "preferred_option", "") or "",
                "argument": getattr(r, "argument", "") or "",
                "uncounted": reason_for(r.seat, r.round_number, "question", r.is_open),
                "others": {p["family"]: p.get("is_open", "") for p in q.get("positions") or [] if p.get("family") not in (fam, None)},
            }
        )
    verify = []
    item_votes = (state or {}).get("item_votes") or {}
    for i in (report.get("verify") or {}).get("items") or []:
        # The engine's votes, uncounted ones included; else the report's counted positions.
        votes = latest_votes([ItemVote(**v) for v in item_votes.get(i.get("id", "")) or []]) if item_votes else []
        if votes:
            mine = [v for v in votes if v.seat in my_slots]
            others_v = {v.family: v.value for v in votes if v.seat not in my_slots and v.counted}
            pick = (
                {"value": mine[-1].value, "fix_harm": mine[-1].fix_harm, "rationale": mine[-1].rationale,
                 "uncounted": "" if mine[-1].counted else reason_for(mine[-1].seat, mine[-1].round_number, "verify", mine[-1].value)}
                if mine else None
            )
        else:
            pos = [p for p in i.get("positions") or [] if p.get("family") == fam]
            others_v = {p["family"]: p.get("value", "") for p in i.get("positions") or [] if p.get("family") != fam}
            pick = ({"value": pos[-1].get("value", ""), "fix_harm": pos[-1].get("fix_harm", ""),
                     "rationale": pos[-1].get("rationale", ""), "uncounted": ""} if pos else None)
        if pick:
            verify.append({"id": i.get("id", ""), "label": i.get("label") or "", "claim": i.get("claim", ""),
                           **pick, "others": others_v})

    view = {
        "session_id": report.get("session_id", ""),
        "artifact_title": (report.get("artifact") or {}).get("title", ""),
        "session_dir": str(session_dir.resolve()),
        "family": fam,
        "families": families,
        "author_family": author,
        "seats": seat_views,
        "verdict": {"final": my_verdict, "uncounted": my_verdict_why, "others": others, "majority": majority},
        "raised": raised,
        "withdrawn": withdrawn,
        "stances": stances,
        "questions_raised": q_raised,
        "question_answers": answers,
        "verify": verify,
        "notes": notes,
    }
    view["alone"] = _stood_alone(view, {f.get("id", ""): f for f in findings})
    return view


def _stood_alone(view: Mapping[str, Any], findings: Mapping[str, Mapping[str, Any]]) -> list[dict[str, str]]:
    """Where the family stood apart from the panel: the point of the view."""
    fam = view["family"]
    out: list[dict[str, str]] = []
    for f in view["raised"]:
        if f["raised_with"] or f["endorsed_by"] or f["tier"] == "withdrawn":
            continue
        report_f = findings.get(f["id"]) or {}
        if f["tier"] == "dismissed":
            what = f"dismissed: {_and(f['disputed_by'])} disputed it"
            if contested_severity(report_f) in HIGH:
                what += "; a serious finding the majority overruled"
        else:
            what = f["tier"] + (f", sent to {f['destination']}" if f["destination"] else "")
        out.append({"id": f["id"], "label": f["label"], "kind": "lone_finding",
                    "text": f"Only {fam} raised it ({f['severity']}), and no other family endorsed it: {what}."})
    for s in view["stances"]:
        backers = sorted(set(s["raised_by"]) | set(s["endorsed_by"]))
        parts = []
        if s["stance"] in _DOUBT and len(backers) >= 2:
            parts.append(f"It {_VERB[s['stance']]} what {_and(backers)} back")
        elif s["stance"] == "endorse" and len(s["disputed_by"]) >= 2:
            parts.append(f"It endorses what {_and(s['disputed_by'])} dispute")
        if s["uncounted"] and s["uncounted"] != "own_member":
            parts.append(f"its {s['stance']} wasn't counted ({REASONS[s['uncounted']]})")
        if parts:
            text = "; ".join(parts)
            out.append({"id": s["id"], "label": s["label"], "kind": "stance",
                        "text": text[0].upper() + text[1:] + f". Outcome: {s['tier']}" + (f", sent to {s['destination']}." if s["destination"] else ".")})
    v = view["verdict"]
    if v["final"] and v["majority"] and v["final"] != v["majority"]:
        out.append({"id": "verdict", "label": "", "kind": "verdict",
                    "text": f"Its verdict is {v['final']}; most other families say {v['majority']}."})
    if v["final"] and v["uncounted"]:
        out.append({"id": "verdict", "label": "", "kind": "verdict",
                    "text": f"Its verdict {v['final']} wasn't counted ({REASONS[v['uncounted']]})."})
    for a in view["question_answers"]:
        differ = Counter(x for x in a["others"].values() if x and x != a["is_open"])
        flagged = [x for x, n in differ.items() if n >= 2]
        if flagged or (a["uncounted"] and a["uncounted"] != "own_member"):
            text = f"It answered `is_open: {a['is_open']}`"
            if flagged:
                text += f"; two or more other families answered `{flagged[0]}`"
            if a["uncounted"] and a["uncounted"] != "own_member":
                text += f"; not counted ({REASONS[a['uncounted']]})"
            out.append({"id": a["id"], "label": a["label"], "kind": "question", "text": text + "."})
    for i in view["verify"]:
        differ = Counter(x for x in i["others"].values() if x and x != i["value"])
        flagged = [x for x, n in differ.items() if n >= 2]
        if flagged or i["uncounted"]:
            text = f"It says `{i['value']}`"
            if flagged:
                text += f"; two or more other families say `{flagged[0]}`"
            if i["uncounted"]:
                text += f"; not counted ({REASONS[i['uncounted']]})"
            out.append({"id": i["id"], "label": i["label"], "kind": "verify", "text": text + "."})
    return out


# ---------------------------------------------------------------- markdown
def _name(e: Mapping[str, Any]) -> str:
    return f"{e['label']} ({e['id']})" if e.get("label") else str(e.get("id", ""))


def _why(reason: str) -> str:
    return f" (not counted: {REASONS.get(reason, reason)})" if reason else ""


def render_family_markdown(view: Mapping[str, Any]) -> str:
    fam = view["family"]
    lines = [
        f"# {fam}'s view: {view['artifact_title']}",
        "",
        f"Session `{view['session_id']}` · panel {', '.join(view['families'])}"
        + (f" · author family {view['author_family']}" if view["author_family"] else ""),
        "",
    ]
    for s in view["seats"]:
        lines.append(f"- **{s['slot']}:** {s['label'] or s['runtime']}" + (f", {s['model']}" if s["model"] else ""))
    lines += ["", f"## Where it stood alone ({len(view['alone'])})", ""]
    if not view["alone"]:
        lines += [f"Nowhere: {fam} agreed with the outcome on everything it voted on.", ""]
    for a in view["alone"]:
        lines.append(f"- **{_name(a)}:** {a['text']}" if a["kind"] != "verdict" else f"- **Verdict:** {a['text']}")
    if view["alone"]:
        lines.append("")

    v = view["verdict"]
    lines += ["## Verdict", ""]
    for s in view["seats"]:
        rounds = "; ".join(f"round {x['round']}: {x['verdict']}{_why(x['uncounted'])}" for x in s["verdicts"]) or "none"
        lines.append(f"- {s['slot']}: {rounds}")
    if v["others"]:
        lines.append("- Other families: " + ", ".join(f"{f} {x}" for f, x in sorted(v["others"].items())))
    for s in view["seats"]:
        if s["scores"]:
            lines.append("- Scores: " + ", ".join(f"{k} {x}" for k, x in s["scores"].items()))
        if s["summary"]:
            lines += ["", f"**Summary** (round {s['summary_round']}): {s['summary']}"]
    lines.append("")

    lines += [f"## Findings it raised ({len(view['raised'])})", ""]
    for f in view["raised"]:
        sev = f["severity"].upper() + (f" (stated {f['stated_severity']})" if f["stated_severity"] != f["severity"] else "")
        lines += [f"### {_name(f)} [{sev}] {f['claim']}", ""]
        who = []
        if f["raised_with"]:
            who.append(f"also raised by {_and(f['raised_with'])}")
        for key, verb in (("endorsed_by", "endorsed by"), ("disputed_by", "disputed by"), ("cannot_verify", "unverifiable for")):
            if f[key]:
                who.append(f"{verb} {_and(f[key])}")
        lines.append(f"- {f['tier']}" + (f", sent to {f['destination']}" if f["destination"] else "") + (f"; {'; '.join(who)}" if who else ""))
        if f["severity_opinions"]:
            lines.append("- Severity opinions: " + ", ".join(f"{k} says {x}" for k, x in sorted(f["severity_opinions"].items())))
        for u in f["own_updates"]:
            lines.append(f"- Its update to {u.get('finding_id', '')}: {u.get('action', '')}" + (f", {u['updated_severity']}" if u.get("updated_severity") else "")
                         + (f": {u['rationale']}" if u.get("rationale") else ""))
        if f["answered_as"]:
            lines.append(f"- Answered as {_and(f['answered_as'])}; not counted.")
        lines.append("")
    if view["withdrawn"]:
        lines += ["Withdrawn: " + "; ".join(f"{w['internal_id']} ({w.get('severity', '')}) {w.get('claim', '')}" for w in view["withdrawn"]), ""]

    lines += [f"## Its stances on other findings ({len(view['stances'])})", ""]
    for s in view["stances"]:
        lines += [f"### {_name(s)} [{s['severity'].upper()}] {s['claim']}", ""]
        op = ""
        if s["severity_opinion"]:
            op = f"; says {s['severity_opinion']}{_why(s['opinion_uncounted'])}"
        lines.append(f"- **{_VERB.get(s['stance'], s['stance'])}**{_why(s['uncounted'])}{op}")
        lines.append(f"- Raised by {_and(s['raised_by'])}; outcome: {s['tier']}" + (f", sent to {s['destination']}" if s["destination"] else ""))
        for arg in s["arguments"]:
            lines.append(f"- Argument: {arg}")
        lines.append("")

    if view["questions_raised"] or view["question_answers"]:
        lines += ["## Design questions", ""]
        for q in view["questions_raised"]:
            lines.append(f"- Raised **{_name(q)}** ({q['tier']}): {q['question']}")
        for a in view["question_answers"]:
            pref = f", prefers `{a['preferred_option']}`" if a["preferred_option"] else ""
            lines.append(f"- **{_name(a)}** {a['question']}: open {a['is_open']}{pref}{_why(a['uncounted'])}. {a['argument']}".rstrip())
        lines.append("")
    if view["verify"]:
        lines += ["## Verify items", ""]
        for i in view["verify"]:
            harm = f", fix_harm {i['fix_harm']}" if i["fix_harm"] else ""
            lines.append(f"- **{_name(i)}** {i['claim']}: {i['value']}{harm}{_why(i['uncounted'])}. {i['rationale']}".rstrip())
        lines.append("")
    if view["notes"]:
        lines += ["## Notes", "", *(f"- {n}" for n in view["notes"]), ""]
    files = [p for s in view["seats"] for p in s["ballots"]]
    if files:
        lines += ["## Raw ballots", "", *(f"- `{p}`" for p in files), ""]
    return "\n".join(lines)


__all__: Sequence[str] = ("FamilyViewError", "build_family_view", "render_family_markdown")
