# plan-review-loop

A Claude Code skill that reviews a plan with Bigstuff in rounds until it's ready
to code. Bigstuff reviews and routes; this skill runs the rounds:

1. Bigstuff reviews the plan with a blind panel from several model families.
2. The agent revises the plan for each item on the work queue, or declines it with a reason.
3. The person answers the attention list; the agent writes each answer into the plan's
   `## Decisions` (or `## Open questions`) section.
4. The next round verifies the revisions against the previous session.

It stops when nothing serious is left and nothing awaits the person, when two rounds leave the same
items open, when a round changes nothing, at the round cap (3 by default), or when the person says
stop. It ends with a hand-off: what changed, what was decided, what still waits on you, and which
revisions no panel has checked yet.

In **lean** style each round shows only the decisions that need you, each with every family's view
in a sentence or two; what the agent handled goes to `round-<n>-agent.md`, for when you ask. In
**full** style the agent also lists what it handled. It asks which you want, or pass `lean` or
`full`. Items are named by labels such as `skill-duration`, which stay the same across rounds.

## Requirements

- Bigstuff on your `PATH`, with reviewers from at least 2 model families (`bigstuff doctor`).
- Python 3.9+ for `scripts/loop.py` (standard library only).

## Install

From the Bigstuff checkout, link (or copy) this directory into your user skills:

```bash
ln -s "$PWD/skills/plan-review-loop" ~/.claude/skills/plan-review-loop
```

Then in Claude Code: `/plan-review-loop docs/plans/my-plan.md notes.md cap 2 lean`.

## Files

- `SKILL.md`: the loop, as instructions to the agent.
- `scripts/loop.py`: records each round in `.bigstuff/loop/<plan>/state.json`, prints a compact
  summary of a report, decides whether to stop, and lists every round's items (`history`) so a
  problem that keeps coming back can be raised as one question.
- `tests/`: run with the rest of Bigstuff's tests (`uv run pytest -q` at the repository root).
