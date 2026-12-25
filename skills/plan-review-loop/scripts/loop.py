#!/usr/bin/env python3
"""State and summaries for the plan-review loop.

The loop's state lives in one directory per plan (by default `.bigstuff/loop/<plan-stem>/`):
`state.json` lists the rounds, `round-<n>.json` holds each Bigstuff report and
`declined-<n>.json` the work items the agent declined before round n.

Commands:
  record   Record a finished review, print its summary and whether the loop should stop.
  ready    Before another round: has the plan changed since the last review?
  summary  Print a report's summary without recording anything.
  history  Every item of every recorded round, one line each: to spot a problem that keeps
           coming back in new words.

Standard library only, so it runs under any Python 3.9+.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

HIGH = ("blocker", "major")
# Attention entries about files rather than content: they come back every round with the same
# ID, so once the person has seen one it doesn't hold the loop open.
FILE_LEVEL = ("high_stakes", "uncovered")
DEFAULT_CAP = 3
STYLES = ("lean", "full")


# ---------------------------------------------------------------- state


def plan_hash(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.encode() + b"\0")
        h.update(Path(p).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def load_state(d: Path) -> dict[str, Any]:
    f = d / "state.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"rounds": []}


def save_state(d: Path, state: Mapping[str, Any]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- the report


def attention_entries(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    att = report.get("attention") or {}
    return list(att.get("all_items") or att.get("items") or [])


def file_level_key(e: Mapping[str, Any]) -> str:
    return f"{e.get('id')}|{e.get('title')}"


def open_set(report: Mapping[str, Any], seen_file_level: set[str]) -> dict[str, list[str]]:
    work = [w["id"] for w in report.get("work") or []]
    attention = [
        e["id"]
        for e in attention_entries(report)
        if not (e.get("reason") in FILE_LEVEL and file_level_key(e) in seen_file_level)
    ]
    return {"work": work, "attention": attention}


def stop_reason(
    report: Mapping[str, Any], rnd: int, cap: int, opened: Mapping[str, list[str]], previous: Mapping[str, Any] | None
) -> str:
    """'' to go on; else done, stalled or cap (in that order of precedence)."""
    high_work = [w for w in report.get("work") or [] if w.get("severity") in HIGH]
    verify_status = (report.get("verify") or {}).get("status")
    if not high_work and verify_status != "not_done" and not opened["attention"]:
        return "done"
    if previous is not None and previous.get("open") == opened and (opened["work"] or opened["attention"]):
        return "stalled"
    if rnd >= cap:
        return "cap"
    return ""


def _where(a: Mapping[str, Any] | None) -> str:
    if not a:
        return ""
    if a.get("scope") == "global":
        return "the whole plan"
    if a.get("scope") == "section":
        return f"{a.get('path', '')} § {a.get('section', '')}"
    return f"{a.get('path', '')}:{a.get('start_line', 0)}-{a.get('end_line', 0)}"


def _one_line(s: Any) -> str:
    return " ".join(str(s or "").split())


def name(e: Mapping[str, Any]) -> str:
    """`skill-duration (F4)`, or the bare ID for a report without labels."""
    return f"{e['label']} ({e.get('id')})" if e.get("label") else str(e.get("id", ""))


def summarize(report: Mapping[str, Any], *, rnd: int | None = None, cap: int | None = None,
              seen_file_level: set[str] | None = None) -> str:
    seen = seen_file_level or set()
    findings = {f.get("id"): f for f in report.get("findings") or []}
    panel = report.get("panel") or {}
    verify = report.get("verify")
    head = []
    if rnd is not None:
        head.append(f"Round {rnd}" + (f" of {cap}" if cap else ""))
    head.append(f"session {report.get('session_id', '?')}")
    head.append(f"verdict {report.get('verdict', '?')}")
    if verify:
        head.append(f"verify {verify.get('status', '?')} (against {verify.get('previous_session', '?')})")
    out = [" · ".join(head)]
    fams = ", ".join(panel.get("families") or [])
    out.append(f"Panel: {fams}" + (" (reduced mode: 2 families)" if panel.get("reduced") else ""))
    if report.get("degraded"):
        out.append("Degraded: a reviewer failed during the session; see warnings.")

    work = report.get("work") or []
    out += ["", f"## For the agent ({len(work)}): revise the plan or decline; the person needn't see these"]
    for w in work:
        basis = f", {w['basis']}" if w.get("basis") else ""
        out.append(f"- {name(w)} [{w.get('severity', '')}{basis}] {_one_line(w.get('claim'))}")
        if w.get("severity_split"):
            split = ", ".join(f"{k} {v}" for k, v in sorted(w["severity_split"].items()))
            out.append(f"  families split on severity ({split}): fix it either way")
        if w.get("anchor"):
            out.append(f"  where: {_where(w.get('anchor'))}")
        if w.get("evidence"):
            out.append(f"  evidence: {_one_line(w['evidence'])}")
        if w.get("proposal"):
            out.append(f"  proposal: {_one_line(w['proposal'])}")
    if not work:
        out.append("- (empty)")

    entries = attention_entries(report)
    fresh = [e for e in entries if not (e.get("reason") in FILE_LEVEL and file_level_key(e) in seen)]
    repeats = [e["id"] for e in entries if e not in fresh]
    holding = sum(1 for e in fresh if e.get("blocking"))
    out += ["", f"## Needs the person's answer ({len(fresh)}, {holding} holding up the plan), ranked"]
    for e in fresh:
        tag = "holds up the plan" if e.get("blocking") else "doesn't hold it up"
        sev = f", {e['severity']}" if e.get("severity") else ""
        out.append(f"- {name(e)} [{tag}, {e.get('reason', '').replace('_', ' ')}{sev}] {_one_line(e.get('title'))}")
        if e.get("anchor"):
            out.append(f"  where: {_where(e['anchor'])}")
        f = findings.get(e.get("id")) if e.get("kind") == "finding" else None
        if f and f.get("evidence"):
            out.append(f"  evidence: {_one_line(f['evidence'])}")
        if f and f.get("proposal"):
            out.append(f"  proposal: {_one_line(f['proposal'])}")
        if e.get("options"):
            out.append("  options: " + " | ".join(_one_line(o) for o in e["options"]))
        if e.get("agent_reason"):
            out.append(f"  the agent declined it: {_one_line(e['agent_reason'])}")
        for v in e.get("views") or []:
            out.append(f"  {v.get('family', '')}: {_one_line(v.get('view'))}")
        if not e.get("views"):
            for p in e.get("positions") or []:
                out.append(f"  {p.get('family', '')}: {_one_line(p.get('position'))}")
        if e.get("settle_by"):
            out.append("  settle by: " + "; ".join(_one_line(s) for s in e["settle_by"]))
        if e.get("time_cost"):
            out.append(f"  time: {e['time_cost']}")
    if not fresh:
        out.append("- (empty)")
    if repeats:
        out.append(f"(Shown in an earlier round, not repeated: {', '.join(repeats)})")
    resolved = ((report.get("attention") or {}).get("header") or {}).get("resolved")
    if resolved:
        out.append(f"(The panel confirmed {resolved} earlier item(s) fixed.)")

    warnings = report.get("warnings") or []
    if warnings:
        out += ["", "## Warnings"] + [f"- {_one_line(w)}" for w in warnings]
    out += ["", f"Full report: {report.get('report_markdown_path', '')}"]
    return "\n".join(out)


# ---------------------------------------------------------------- commands


def cmd_record(args: argparse.Namespace) -> int:
    d = Path(args.dir)
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    if report.get("protocol") != "convergence":
        print(f"error: {args.report} is not a Bigstuff convergence report", file=sys.stderr)
        return 2
    state = load_state(d)
    rounds = state["rounds"]
    if any(r["session_id"] == report.get("session_id") for r in rounds):
        print(f"error: session {report.get('session_id')} is already recorded", file=sys.stderr)
        return 2
    cap = args.cap or state.get("cap") or DEFAULT_CAP
    state["cap"] = cap
    if args.style:
        state["style"] = args.style
    rnd = len(rounds) + 1
    seen: set[str] = set()
    for r in rounds:
        seen.update(r.get("file_level_seen") or [])
    opened = open_set(report, seen)
    previous = rounds[-1] if rounds else None
    reason = stop_reason(report, rnd, cap, opened, previous)
    file_level_now = [file_level_key(e) for e in attention_entries(report) if e.get("reason") in FILE_LEVEL]
    rounds.append(
        {
            "round": rnd,
            "session_id": report.get("session_id"),
            "report": str(Path(args.report)),
            "plan_sha256": plan_hash(args.plan),
            "plan_paths": list(args.plan),
            "verdict": report.get("verdict"),
            "verify_status": (report.get("verify") or {}).get("status"),
            "open": opened,
            "file_level_seen": file_level_now,
            "stop": reason,
        }
    )
    save_state(d, state)
    print(summarize(report, rnd=rnd, cap=cap, seen_file_level=seen))
    print()
    print(f"STYLE: {state.get('style', 'full')}")
    print("STOP: " + reason if reason else f"CONTINUE: round {rnd + 1} may run after the plan changes")
    return 0


def cmd_ready(args: argparse.Namespace) -> int:
    state = load_state(Path(args.dir))
    rounds = state["rounds"]
    if not rounds:
        print("READY: no round recorded yet")
        return 0
    last = rounds[-1]
    if last.get("stop"):
        print(f"STOPPED: round {last['round']} ended the loop ({last['stop']})")
        return 1
    if plan_hash(args.plan) == last["plan_sha256"]:
        print(f"UNCHANGED: the plan is the same as in round {last['round']}; another review would repeat it")
        return 1
    print(f"READY: round {last['round'] + 1}, verifying session {last['session_id']}")
    return 0


def history_lines(state: Mapping[str, Any], base: Path) -> list[str]:
    out = []
    for r in state.get("rounds") or []:
        path = Path(r["report"])
        if not path.is_absolute() and not path.exists():
            path = base / path.name
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out.append(f"round {r['round']}: report {r['report']} not readable")
            continue
        for w in report.get("work") or []:
            out.append(f"round {r['round']} · agent · {name(w)} · {_where(w.get('anchor'))} · {_one_line(w.get('claim'))}")
        for e in attention_entries(report):
            if e.get("reason") in FILE_LEVEL:
                continue
            out.append(
                f"round {r['round']} · person ({e.get('reason', '')}) · {name(e)} · {_where(e.get('anchor'))} · "
                f"{_one_line(e.get('title'))}"
            )
    return out


def cmd_history(args: argparse.Namespace) -> int:
    d = Path(args.dir)
    lines = history_lines(load_state(d), d)
    print("\n".join(lines) if lines else "No rounds recorded.")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    print(summarize(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record a finished review and decide whether to stop")
    r.add_argument("--dir", required=True, help="the loop's state directory")
    r.add_argument("--report", required=True, help="the review's report JSON")
    r.add_argument("--plan", required=True, nargs="+", help="the plan file(s) as reviewed")
    r.add_argument("--cap", type=int, default=0, help=f"round cap (default {DEFAULT_CAP}; kept in the state)")
    r.add_argument("--style", choices=STYLES, default="", help="how the person wants rounds shown (kept in the state)")
    r.set_defaults(fn=cmd_record)
    q = sub.add_parser("ready", help="exit 0 if another round should run, 1 if not")
    q.add_argument("--dir", required=True)
    q.add_argument("--plan", required=True, nargs="+")
    q.set_defaults(fn=cmd_ready)
    s = sub.add_parser("summary", help="print a report's summary")
    s.add_argument("--report", required=True)
    s.set_defaults(fn=cmd_summary)
    h = sub.add_parser("history", help="list every item of every recorded round")
    h.add_argument("--dir", required=True)
    h.set_defaults(fn=cmd_history)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
