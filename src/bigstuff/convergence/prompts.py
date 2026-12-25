"""Prompts for the convergence protocol. They name anonymized slots only, never a runtime,
model or family, and every seat gets the same instructions (no per-seat lenses)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence

from pydantic import BaseModel

from bigstuff.artifacts import INLINE_SOURCE_PATH, LoadedArtifact
from bigstuff.schemas import to_strict_json_schema

from .anchors import MIN_QUOTE_CHARS
from .ballots import MAX_CLAIM_CHARS, MAX_QUESTIONS, BallotShape, RequiredEntries, ballot_classes
from .items import MAX_ITEMS_TEXT_CHARS, ItemSpec, ItemsSetup, ItemVote
from .matching import Proposal
from .state import FindingRecord, QuestionRecord, id_key

FOCUS = (
    "Architectural soundness, sequencing and dependencies, data and state invariants, failure and "
    "rollback handling, security boundaries, and unnecessary complexity (YAGNI). Where it states "
    "requirements: internal consistency, unambiguous acceptance criteria, missing edge cases or error "
    "states, non-functional constraints (latency, auth, auditability), scope creep and testability. "
    "Check the files it refers to in the workspace, to verify its assumptions match the real codebase."
)

SEVERITY_DEFINITIONS = """\
Severity Definitions:
- `blocker`: Must be fixed before proceeding; causes data loss, security vulnerability, broken core requirement, or fundamental architectural flaw.
- `major`: Significant defect, missing critical edge case, or design hazard that materially degrades reliability or maintainability.
- `minor`: Real improvement opportunity, non-critical edge case, or local clarity/test gap that does not block readiness.
- `nit`: Purely stylistic, naming, or minor polish suggestion.
"""

MAX_REPAIR_ECHO_CHARS = 30_000


def _schema_block(model_cls: type[BaseModel], embed: bool) -> str:
    if not embed:
        return ""
    schema = json.dumps(to_strict_json_schema(model_cls), indent=2)
    return (
        "\n## Required output JSON schema\n"
        "Return ONLY one JSON object matching this schema, with no prose outside it:\n"
        f"```json\n{schema}\n```\n"
    )


def _context_block(user_context: str) -> str:
    return f"\n## Context from the author\n{user_context.strip()}\n" if user_context.strip() else ""


def _anchor_paths(artifact: LoadedArtifact) -> list[str]:
    return sorted(artifact.sources)


def _anchor_rules(artifact: LoadedArtifact) -> str:
    kind = artifact.metadata.source_kind
    paths = _anchor_paths(artifact)
    if kind == "inline":
        where = f'The artifact is pasted input: use `path: "{INLINE_SOURCE_PATH}"` for it.'
    else:
        shown = ", ".join(f"`{p}`" for p in paths[:40]) + (" ..." if len(paths) > 40 else "")
        where = f"Files in the artifact: {shown}. You may also anchor to other repository files you read."
    return f"""\
## Findings and anchors
- **One defect per finding.** `claim` is one sentence (at most {MAX_CLAIM_CHARS} characters)
  naming the single thing that is wrong. Never list several issues in one finding.
- `label`: 2 to 4 lowercase words joined by hyphens that name the topic, such as
  `skill-duration` or `custom-scheme-redirects`. A person sees the label, not the ID, so make it
  specific enough to recognize the item by.
- `kind`: `defect` (something wrong), `omission` (something missing) or `deviation`
  (departs from a stated plan or requirement). Omissions usually take a section or global anchor.
- `depends_on_intent`: `true` when whether it is wrong, or how to fix it, depends on behaviour
  only the owner can say was intended; `false` when the source settles it. A `true` finding goes
  to a person, not to the coding agent, so use it only when the source really can't decide.
- **Every finding has exactly one anchor:**
  - `scope: "line"`: `path` repository-relative, `start_line`..`end_line`, and `quote`
    copied verbatim from the source (at least {MIN_QUOTE_CHARS} non-space characters; the
    `N | ` line-number prefix may be left out). `section` is `""`.
  - `scope: "section"`: `path` and the heading path in `section` (e.g. `Protocol > Round 2`);
    lines 0; `quote` optional.
  - `scope: "global"`: everything empty, lines 0.
- {where}
- Bigstuff checks every quote against the reviewed source. A quote it can't find is
  reported as such; it doesn't dismiss the finding, but it weakens it.
"""


def _fence(text: str) -> str:
    return "````\n" + text.replace("````", "` ` ` `") + "\n````"


def _item_anchor_hint(spec: ItemSpec) -> str:
    a = spec.anchor
    if not a:
        return "no anchor"
    if a.get("scope") == "global":
        where = "global"
    elif a.get("scope") == "section":
        where = f"`{a.get('path')}` § {a.get('section')}"
    else:
        where = f"`{a.get('path')}` lines {a.get('start_line')}-{a.get('end_line')}"
    c = spec.check
    if c is None:
        return where
    if c.status == "verified":
        now = "the quoted text is still at those lines"
    elif c.status in ("relocated", "ambiguous"):
        now = f"the quoted text now appears at lines {c.matched_start}-{c.matched_end}"
    elif c.status == "not_found":
        now = "the quoted text was not found in this version (this alone does not mean it was addressed)"
    else:
        now = f"quote check: {c.status}"
    return f"{where}; {now}"


def _items_block(shape: BallotShape, items: Sequence[ItemSpec], setup: ItemsSetup | None) -> str:
    if not shape.mode:
        return ""
    budget = MAX_ITEMS_TEXT_CHARS
    rendered: list[str] = []
    for spec in items:
        text = spec.text if len(spec.text) <= budget else spec.text[: max(0, budget)] + " …"
        budget -= len(text)
        d = spec.detail
        rendered.append(
            f"- **`{spec.item_id}`** [{spec.severity.upper()}]: {text}\n"
            f"  - Where it was: {_item_anchor_hint(spec)}\n"
            + (f"  - Evidence then: {d.get('evidence', '')}\n" if d.get("evidence") else "")
            + (f"  - Proposed fix: {d.get('proposal', '')}" if d.get("proposal") else "")
        )
    body = "\n".join(rendered)
    return f"""
## Items to verify: `verify_assessments` required for every item
These issues were found in an earlier review of this plan. For each, judge whether this
revision addresses it: `fixed` (addressed: the issue is gone), `partial` (part of it remains),
`not_fixed` (it remains) or `obsolete` (the part of the plan it was about was removed, or no
longer matters). Give a rationale and an anchor: a `line` anchor to the text that addresses it
or still shows it, or `section`/`global` when there is no line to point at. A quote that is no
longer found is not proof that it was addressed.
For `fixed` or `partial`, also answer `fix_harm`: did the revision made for this item break
something the plan needed, or add a new problem? `none`, `harm` (say what in the rationale) or
`unknown`. Use `""` for `not_fixed` and `obsolete`.
{body}
"""


def _questions_rules(shape: BallotShape) -> str:
    if not shape.questions:
        return ""
    return f"""
## Design questions (`design_questions`, at most {MAX_QUESTIONS}; [] if none)
Raise a question only for a decision the artifact leaves open that a person has to make, not
for a defect (report defects as findings). Each question is one sentence with 2 to 5 concrete
`options`, your `recommendation` (one of the options, or `""`), your `argument`, what would
settle it (`settle_by`), and `blocking: true` if the work can't proceed until it is decided.
Give it a `label` like a finding's: 2 to 4 hyphenated words naming the decision.
Anchor it like a finding (`section` or `global` is usual).
"""


def build_round1_prompt(
    *,
    slot: str,
    artifact: LoadedArtifact,
    user_context: str = "",
    embed_json_schema: bool = False,
    shape: BallotShape | None = None,
    items: Sequence[ItemSpec] = (),
    items_setup: ItemsSetup | None = None,
) -> str:
    shape = shape or BallotShape()
    meta = artifact.metadata
    findings_rule = (
        ""
        if shape.findings
        else "\n**Verify only:** don't look for new issues in this review; assess the items below.\n"
    )
    return f"""\
# Bigstuff review: round 1 (blind)
You are **{slot}** on an anonymized review panel. Review this plan
(`{meta.title}`) independently: you see no other reviewer's work in this round.

## Rules
1. **Read-only.** You may read files and search the repository in `{meta.workspace_dir}` to
   verify facts. Do not modify, create or delete files. Do not use the web.
2. **One turn, done by you.** Do the review yourself, in this turn: don't hand it to a subagent
   or end your answer waiting for one. Your answer is the final JSON ballot, nothing else.
3. **Evidence first.** Verify a claim against the source before reporting it.
4. **High signal.** Fewer, well-founded findings with concrete proposals.
5. **Focus:** {FOCUS}

{SEVERITY_DEFINITIONS}
{_anchor_rules(artifact)}{findings_rule}{_items_block(shape, items, items_setup)}{_questions_rules(shape)}{_context_block(user_context)}
## Artifact under review (`{meta.title}`)

{artifact.content}
{_schema_block(ballot_classes(shape)[0], embed_json_schema)}"""


def render_anchor(f: FindingRecord) -> str:
    a = f.draft.anchor
    if a.scope == "global":
        return "global"
    if a.scope == "section":
        return f"`{a.path}` § {a.section}"
    check = f.check
    if check.status == "verified":
        note = "quote found at the stated lines"
    elif check.status in ("relocated", "ambiguous"):
        note = f"quote found at lines {check.matched_start}-{check.matched_end} ({check.status})"
    else:
        note = f"quote check: {check.status}"
    return f"`{a.path}` lines {a.start_line}-{a.end_line} ({note})"


def render_finding(f: FindingRecord, *, required: bool = False) -> str:
    d = f.draft
    tag = " **(stance required)**" if required else ""
    quote = ""
    if d.anchor.quote.strip():
        q = d.anchor.quote.strip()
        quote = f"\n  - Quote:\n    ```\n    {q.replace(chr(10), chr(10) + '    ')}\n    ```"
    return (
        f"- **`{f.internal_id}`** [{f.severity.upper()} · {d.kind} · {d.category}]{tag}: {d.claim}\n"
        f"  - Anchor: {render_anchor(f)}{quote}\n"
        f"  - Evidence: {d.evidence}\n"
        f"  - Proposal: {f.proposal}"
    )


def _ids(ids: Iterable[str]) -> str:
    s = sorted(ids, key=id_key)
    return ", ".join(f"`{i}`" for i in s) if s else "(none)"


def build_round2_prompt(
    *,
    slot: str,
    artifact: LoadedArtifact,
    own: Sequence[FindingRecord],
    peers: Sequence[FindingRecord],
    proposals: Sequence[Proposal],
    required: RequiredEntries,
    user_context: str = "",
    embed_json_schema: bool = False,
    shape: BallotShape | None = None,
    questions: Sequence[QuestionRecord] = (),
    items: Sequence[ItemSpec] = (),
    item_votes: Mapping[str, Sequence[ItemVote]] | None = None,
    items_setup: ItemsSetup | None = None,
) -> str:
    shape = shape or BallotShape()
    item_specs = {i.item_id: i for i in (items_setup.items if items_setup else [])}
    own_block = "\n".join(render_finding(f) for f in own) or "- (You raised no findings.)"
    peer_block = (
        "\n".join(render_finding(f, required=f.internal_id in required.stances) for f in peers)
        or "- (No peer findings.)"
    )
    pair_lines = []
    basis_text = {
        "line": "both anchor the same lines",
        "section": "both anchor the same section",
        "question": "both ask a similar design question",
        "item": "the finding's anchor overlaps the earlier item's",
    }
    for p in proposals:
        must = p.pair_id in required.pairs
        right = f"`{p.right}`"
        if p.basis == "item" and p.right in item_specs:
            spec = item_specs[p.right]
            right = (
                f"earlier item `{p.right}` [{spec.severity.upper()}]: \"{' '.join(spec.text.split())[:300]}\" "
                f"(where it was: {_item_anchor_hint(spec)})"
            )
        pair_lines.append(
            f"- **`{p.pair_id}`**: `{p.left}` and {right} ({basis_text.get(p.basis, p.basis)})"
            + (" **(decision required)**" if must else " (involves your finding or question; no decision needed)")
        )
    pairs_block = "\n".join(pair_lines) or "- (No pairs were proposed.)"
    return f"""\
# Bigstuff review: round 2 (cross-examination)
You are **{slot}**. Round 1 was blind. Below are your findings and every other reviewer's,
anonymized. Judge each on the evidence, reading the repository (read-only) to check it.

## Your round-1 findings: `own_updates` required for each
`keep`, `modify` (change severity or proposal) or `withdraw` (if the evidence convinced you).
{own_block}

## Peer findings
For each, `peer_stances` takes `endorse` (you checked: it holds), `dispute` (it is wrong) or
`cannot_verify` (the evidence available to you can't settle it), with your evidence. Add a
`severity_opinion` when you think the severity is wrong, else `""`. With `dispute` or
`cannot_verify`, say in `settle_by` what would settle it (a check, a test, a person), else `""`.
Stances on findings not marked required are welcome but optional.
{peer_block}

## Proposed pairs: do two findings describe the same issue?
Bigstuff proposed these pairs because their anchors overlap. `confirm` only if resolving one
resolves the other; `reject` otherwise. List pairs it missed in `extra_matches`.
{pairs_block}

{_round2_extra_blocks(slot, shape, questions, items, item_votes or {}, required)}
## Required entries (a missing one is treated as no answer)
- `peer_stances`: {_ids(required.stances)}
- `match_decisions`: {_ids(required.pairs) if required.pairs else "(none)"}
- `own_updates`: {_ids(required.own)}{_extra_required(shape, required)}

`late_findings`: only issues that no finding above already covers, in any wording (at most a few);
they are reported separately and never matched. If a peer already raised it, endorse theirs instead.
Also give your updated `verdict`, `scores` and `summary`.
{_anchor_rules(artifact)}{_context_block(user_context)}
## Artifact under review (`{artifact.metadata.title}`)

{artifact.content}
{_schema_block(ballot_classes(shape)[1], embed_json_schema)}"""


def render_question(q: QuestionRecord, *, required: bool = False) -> str:
    d = q.draft
    tag = " **(stance required)**" if required else ""
    opts = "; ".join(f"`{o}`" for o in d.options)
    rec = f" Recommended: `{d.recommendation}`." if d.recommendation else ""
    return (
        f"- **`{q.internal_id}`**{' [BLOCKING]' if d.blocking else ''}{tag}: {d.question}\n"
        f"  - Options: {opts}.{rec}\n"
        f"  - Argument: {d.argument}\n"
        f"  - Settle by: {d.settle_by or '(not stated)'}"
    )


def _round2_extra_blocks(
    slot: str,
    shape: BallotShape,
    questions: Sequence[QuestionRecord],
    items: Sequence[ItemSpec],
    item_votes: Mapping[str, Sequence[ItemVote]],
    required: RequiredEntries,
) -> str:
    out = ""
    if shape.questions:
        mine = [q for q in questions if q.slot == slot]
        peers = [q for q in questions if q.slot != slot]
        out += (
            "\n## Design questions\n"
            "For each peer question, `question_stances` takes `is_open`: `yes` (it really is undecided "
            "and needs a decision), `no` (the artifact or repository already settles it) or "
            "`cannot_verify`, your `preferred_option` (one of its options, or `\"\"`) and an argument.\n"
            + ("\n".join(render_question(q, required=q.internal_id in required.questions) for q in peers) or "- (No peer questions.)")
            + ("\n\nYour own questions (no stance needed):\n" + "\n".join(render_question(q) for q in mine) if mine else "")
            + "\n\nIf two design questions ask for the same decision, in any wording, list them as a pair in "
            "`extra_matches` (question IDs, e.g. `A-Q1` and `C-Q2`), so the person deciding sees it once.\n"
        )
    if items:
        lines = [
            "\n## Items to verify still split after round 1: `item_updates` required for each",
            "Restate or change your value, with a rationale, after reading the other assessments"
            " (and `fix_harm` for `fixed` or `partial`).",
        ]
        for spec in items:
            lines.append(f"- **`{spec.item_id}`**: {' '.join(spec.text.split())[:400]}")
            for v in item_votes.get(spec.item_id, []):
                if v.round_number != 1:
                    continue
                who = "you" if v.seat == slot else v.seat
                lines.append(f"  - {who}: **{v.value}**: {v.rationale}")
        out += "\n".join(lines) + "\n"
    return out


def _extra_required(shape: BallotShape, required: RequiredEntries) -> str:
    out = ""
    if shape.questions:
        out += f"\n- `question_stances`: {_ids(required.questions)}"
    if shape.mode:
        out += f"\n- `item_updates`: {_ids(required.items)}"
    return out


def build_repair_prompt(*, original_prompt: str, rejected_output: str, errors: Sequence[str]) -> str:
    echo = rejected_output.strip()
    if len(echo) > MAX_REPAIR_ECHO_CHARS:
        echo = echo[:MAX_REPAIR_ECHO_CHARS] + "\n... (truncated)"
    problems = "\n".join(f"- {e}" for e in errors)
    return f"""\
{original_prompt}

# Your previous answer was rejected
Bigstuff could not accept the JSON you returned for this task, for these reasons:
{problems}

Your previous output:
```
{echo}
```

Return the complete corrected JSON object for the same task, fixing every problem above.
Keep everything that was valid.
"""
