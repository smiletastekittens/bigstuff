---
name: plan-review-loop
description: Review a plan or design with Bigstuff in rounds until it is ready to code. Each round, Bigstuff's blind multi-family panel reviews the plan; the agent revises it for the work queue or declines items with a reason; the person answers the attention list, and the agent writes the answers into the plan as decisions. Stops when nothing serious is left and nothing awaits the person, when two rounds change nothing, at the round cap (default 3), or when the person says stop. Use when the user asks to review, validate, harden or loop on a plan, design or proposal with Bigstuff before coding.
argument-hint: <plan file> [notes or context files] [cap N] [lean|full]
---

# Plan review loop

Drives Bigstuff over a plan until it's ready to hand to coding. Bigstuff
does the reviewing and routing; this skill does the rounds: it runs a review, does the agent's part,
brings the person what only they can settle, writes their answers into the plan and decides when to
stop. Bigstuff records no decisions: **the plan is the record**.

## Setup for this run

- **The plan**: the first argument. Any further files (rough notes, a spec, relevant code) are
  reviewed with it. If no plan was named, ask for it.
- **Cap**: `cap N` in the arguments, else 3 rounds.
- **Style**: `lean` or `full` in the arguments; otherwise ask with the quota question below.
  - **Lean**: each round shows only the decisions that need the person. What you handled goes to
    a file, and they see it when they ask.
  - **Full**: the decisions first, then what you handled.

  Pass it to the first `record` (`--style`); the state keeps it, and `record` prints it as
  `STYLE: …` each round.
- **The state directory**: `LOOP=.bigstuff/loop/<plan file stem>` in the workspace (the git root,
  or the current directory). Run every command from there: Bigstuff resolves relative paths
  against it. If `$LOOP/state.json` exists, the loop is resuming: show the last round's summary
  (`python3 "$LOOP_PY" summary --report <its report>`), say where it stands, and ask whether to
  pick up there or start over (by moving the directory aside).
- **The script**: `LOOP_PY=~/.claude/skills/plan-review-loop/scripts/loop.py` (standard library
  Python 3).
- **Check the panel once**: `bigstuff doctor` must show reviewers from at least 2 model families.
  If it doesn't, stop and show its output.

**Quota.** Every round runs a full panel session on the person's subscriptions. Before round 1,
say which reviewers will run (from `doctor`, or the `-b` list the person gave) and the cap, and
**ask before starting**, and whether they want lean or full if they didn't say. Later rounds
start once the person has answered the attention list; say which round is starting.

## Each round

### 1. Review

Round 1, a fresh review:

```bash
mkdir -p "$LOOP"
bigstuff review PLAN [EXTRA FILES] --json -o "$LOOP/round-1.json" \
  [--context "GOALS AND CONSTRAINTS"] [--author-model MODEL] [-b REVIEWERS] \
  > /dev/null 2> "$LOOP/round-1.log"
```

Round n > 1, verifying the previous round's session:

```bash
bigstuff review PLAN [EXTRA FILES] --json -o "$LOOP/round-$n.json" \
  --verify PREVIOUS_SESSION_ID [--declined "$LOOP/declined-$n.json"] \
  [--context ...] [--author-model MODEL] [-b REVIEWERS] \
  > /dev/null 2> "$LOOP/round-$n.log"
```

- A review takes several minutes: run it in the background and wait for it to finish; don't poll.
- `--context`: one or two sentences of goals and hard constraints, if the person gave any. Keep
  it the same every round.
- `--author-model`: your own model ID when you wrote or revised any of the plan, which from round 2
  is always. Your family's favourable votes then don't count, so the panel isn't grading your work.
- Pass the same files and the same `-b` every round.
- Exit code 2 (bad arguments, panel not ready) or 5 (the session aborted): stop the loop and show
  the person the end of the log. Don't retry on your own; a retry costs quota.

Then record it:

```bash
python3 "$LOOP_PY" record --dir "$LOOP" --report "$LOOP/round-$n.json" --plan PLAN [EXTRA FILES] [--cap N] [--style lean|full]
```

It prints the round's summary in two parts, **For the agent** (the work queue) and **Needs the
person's answer** (the attention list, with each family's view and what would settle it), then
warnings, `STYLE: …` and a last line, `STOP: <reason>` or `CONTINUE`. The full report is at the
path the summary ends with; read it when an item needs more context.

**Name items by their label** (`skill-duration`), never by a bare ID: labels are what the person
remembers. IDs (`F4`, `Q2`) are for files and commands; add one in parentheses only where the
person might need it to find the item in a report. Labels stay the same across rounds.

### 2. Stop?

If the last line is `STOP: …`, go to **Hand-off**:

| Reason | Meaning |
|---|---|
| `done` | No blocker/major work left, verify isn't `not_done`, and nothing new awaits the person. Minor work items may remain: apply them without another review. |
| `stalled` | The same open items as the round before: more rounds won't settle them. |
| `cap` | The round cap. Do the agent's part (step 3) and the person's part (step 4) once more, and write their answers into the plan. No round runs after that: then hand off, listing your last revisions as not re-reviewed. |

The person can also say stop at any time.

### 3. The agent's part: the work queue

The work queue holds settled findings: the families agreed. It includes items they agreed on
but rated differently (`families split on severity`): fix those too, without asking. For each
item, in the order given:

- **Revise the plan** to address it. The proposal is a suggestion: a better fix is fine. Change
  only what the item needs, so the next round can check the revision against the item.
- **Or decline it** when you think it's wrong, with a one-sentence reason grounded in the plan or
  the person's earlier decisions. Write every decline to the next round's file,
  `$LOOP/declined-<n+1>.json`, as `[{"id": "F3", "reason": "..."}]`. A declined item goes to the
  person; never skip one silently.

Write what you changed to `$LOOP/round-<n>-agent.md`: one line per item, `- <label>: <what you
changed>`, then your declines with their reasons. This is where "what did you handle?" is
answered, and the hand-off reads it.

Work only the work queue here. **Don't revise the plan for an item on the attention list before
the person answers it**, even when the fix looks obvious: it's theirs to settle.

### 4. The person's part: the attention list

**Look for a pattern first.** Run `python3 "$LOOP_PY" history --dir "$LOOP"`. If a stuck,
disputed or repeated item belongs with earlier items on the same part of the plan, because each
round's fix opened a new hole there, present them together as **one** design question:
- name the pattern;
- list the labels involved;
- ask whether the approach itself should change, not only the latest instance.

That question usually matters more than any single item.

Then bring the person, in one message, only what needs their answer:

**Round n: decisions**

- **`<label>`**: the issue in a sentence, in plain words.
  - *<family>*: its view in one or two sentences (from the summary's views).
  - One line per family, the dissenting one included.
  - Options, if it's a design question, with your recommendation if you have one.

Rules for the list:
- **Order:** ranked as given. Mark the ones that hold up the plan.
- **How many:** show every item that holds up the plan, and the first five that don't, saying
  how many more there are.
- **Your declines** belong in the list, each with your reason, so the person can overrule you.
- **Nothing else asks for an answer.** Items you've handled never go among the decisions, and
  never ask the person to approve your revisions.

After the list:
- **Lean:** one closing line at most: "I handled N items from the panel's queue; ask to see them."
  If they ask, show `$LOOP/round-<n>-agent.md`.
- **Full:** a short "What I handled" list after the decisions, one line per item.

Ask them to answer each item: decide it, say it isn't an issue, or leave it open. Where an item
has 2 to 4 concrete options and the AskUserQuestion tool is available, you may ask with it. Then
**end your turn and wait**. Don't guess the person's answers.

When they answer, write each one into the plan:

- **Decisions**: a `## Decisions` section at the end of the plan (add it if missing). One line each:
  `- <the decision> (<label>, round <n>): <their reason, if they gave one>`. Then revise the parts
  of the plan the decision affects. "Not an issue" is a decision too: record it with its reason, so
  reviewers see it and don't raise it again.
- **Left open**: a `## Open questions` section, one line each, marked as deferred by the owner.
- **An overruled decline**: revise the plan for that item and remove it from
  `declined-<n+1>.json`.

### 5. Next round

```bash
python3 "$LOOP_PY" ready --dir "$LOOP" --plan PLAN [EXTRA FILES]
```

Exit 0 (`READY`): go to step 1 with n + 1, verifying the session just recorded. Exit 1
(`UNCHANGED`: nothing was revised or answered): there is nothing new to review; go to Hand-off.

## Hand-off

End with a short summary for the person, in this order:

1. **Status**: the stop reason, rounds run, and the last session ID and report path.
2. **What changed**: per round, the items addressed and how, in a line each (from the
   `round-<n>-agent.md` files). In lean style, one line per round, with the files' paths.
3. **Decided**: the decisions now in the plan.
4. **Waiting on you**: anything only the person can settle: open questions, items still on
   the attention list they haven't answered, declines nobody settled. Name each one by its label,
   with why it's open. If nothing is, say so.
5. **Revised, not re-reviewed**: at the cap, your last round's revisions, which no panel has
   checked. Nothing here needs an answer; another round would check them.
6. **Next**: the plan is ready for coding, or what has to happen first.

Don't commit the plan or anything else unless the person asks.

## Rules

- Never edit Bigstuff's archive (`.bigstuff/sessions/`) or its reports.
- Don't call a runtime (claude, codex, agy) a model. Reviewers are named as Bigstuff prints them.
- Stay within the cap unless the person raises it.
