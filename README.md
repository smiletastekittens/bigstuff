# Bigstuff

*Don't sweat the small stuff: a panel of models from different families reviews your plan, settles the small stuff with your coding agent, and brings you only the big stuff.*

**Bigstuff** reviews plans before anyone builds them. It runs a panel of your local coding agents (`claude`, `codex`, Antigravity's `agy`, and other model families through the claude CLI), each on its own first, then checking each other's findings anonymously. Findings that reviewers from different model families raise independently are matched and tiered, and the report splits them in two:

- a **work queue** of issues the families settled, for a coding agent to fix in the plan without asking anyone;
- a short, ranked **attention list** of what a person should decide or check: open design questions, disputes, and serious issues only one family saw.

Use it from the command line or as an MCP server that a coding agent calls. Every session is archived as plain Markdown and JSON.

Why a panel: a single model reviewing a plan has blind spots, and models in an open discussion tend to echo whoever spoke first. Bigstuff asks for independent opinions from different families first, keeps reviewers anonymous to each other, counts families rather than seats, and uses fixed rules for what counts as agreement. Its main output is where a person should spend their attention.

- [Requirements](#requirements)
- [Install](#install)
- [Quick start](#quick-start)
- [The plan-review loop](#the-plan-review-loop)
- [Terms](#terms)
- [How a review works](#how-a-review-works)
- [Who reads what](#who-reads-what)
- [Follow-up runs: verify and the disagreement map](#follow-up-runs-verify-and-the-disagreement-map)
- [Reviewers: runtimes and models](#reviewers-runtimes-and-models)
- [The archive](#the-archive)
- [MCP server](#mcp-server)
- [Configuration](#configuration)
- [Security notes](#security-notes)
- [Development](#development)

---

## Requirements

- **Python 3.11 or newer**, and [uv](https://docs.astral.sh/uv/) or [pipx](https://pipx.pypa.io/) to install it.
- **At least two model families.** Install and sign in to at least two of these agent CLIs: `claude` (Claude Code), `codex` (Codex CLI), `agy` (Antigravity). Or add a family through a vendor endpoint, such as `claude@deepseek` with a DeepSeek API key ([Vendor endpoints](#vendor-endpoints-more-families-through-the-claude-cli)). Each review spends those tools' own quota or credits.
- **git** is optional. In a git repository, reviews of committed files store pointers instead of copies.

## Install

```bash
uv tool install bigstuff     # or: pipx install bigstuff. Puts bigstuff and bigstuff-mcp on PATH
bigstuff doctor              # which runtimes are installed, agy's models, the vendor providers
```

Both give Bigstuff an environment of its own, so its dependencies can't clash with your projects'. `pip install bigstuff` works too, into whichever Python is active.

From a checkout instead: `git clone https://github.com/smiletastekittens/bigstuff.git`, then `uv tool install ./bigstuff`, or `uv tool install --editable ./bigstuff` to keep the command tracking the checkout.

## Quick start

```bash
# Review a plan or design doc; --context tells the reviewers what they need to know
bigstuff review docs/plan.md --context "Multi-tenant billing service"

# Choose reviewers: a runtime, or runtime:model, from at least 2 model families.
# agy needs a model; `bigstuff doctor` lists them.
bigstuff review docs/plan.md -b claude,codex,agy:gemini-4-neon-high
bigstuff review docs/plan.md -b claude,codex          # two families: reduced mode

# Pipe a draft over stdin and emit JSON
cat strawman.md | bigstuff review --stdin --title "Event bus strawman" --json

# Print only what needs you: the decisions, each with every family's view
bigstuff review docs/plan.md --lean

# After revising the plan: did the revision address the earlier findings?
bigstuff review docs/plan.md --verify <session_id>
```

**Set your default panel once** in the global config (`bigstuff config init` creates it), so a plain `bigstuff review` needs no `-b`:

```toml
default_reviewers = ["claude", "codex", "agy:gemini-4-neon-high"]
```

### What a review gives you

This is `--lean` output from a real review of a deployment plan, shortened to two of its three decisions: a finding the families disagree on, and a design question. The 8 items the agent handles take one line at the end.

```markdown
# Bigstuff: docs/plan.md

Verdict REVISE · panel anthropic, deepseek, openai · session `20261225-020650-47b7f5`

## Decisions for you (3)

- **smoke-missing-id-token (F6)** (holds up the plan): scripts/smoke.sh never sends an ID
  token, so the post-deploy check returns 403 against the private pre-launch service.
  - *deepseek:* raised it.
  - *openai:* dispute: The current smoke script lacks authentication, but the plan already
    requires extending it with SMOKE_ID_TOKEN and X-Serverless-Authorization.
- **remote-state-timing (Q1)**: When should Terraform state move from one laptop to a remote
  (GCS) backend, given CI/CD depends on the identity pool and deploy account that state creates?
  - *anthropic:* prefers `Add a GCS backend in Phase 4 alongside CI/CD`: The plan says state
    stays local "until remote state is added", but never says when to switch.
  - *deepseek:* prefers `Add a GCS backend in Phase 4 alongside CI/CD`: The deploy account and
    identity pool live in state; losing the local file strands CI.
  - *openai:* prefers `Add a GCS backend in Phase 4 alongside CI/CD`: The plan keeps local state
    for now without a migration date.
  - Options: Add a GCS backend in Phase 4 alongside CI/CD · Keep local state and accept the
    single-machine risk · Only move state if CI ever runs Terraform

The agent's queue: 8 item(s) (1 blocker, 5 major, 2 minor). Full report: .bigstuff/sessions/20261225-020650-47b7f5/report.md
```

Each item gets a short label made of a few words. The labels stay the same from round to round, so you can say "go with the panel on remote-state-timing" without hunting for a number. Without `--lean`, Bigstuff prints the full report, which also shows the agent's queue, the evidence and the archive paths.

---

## The plan-review loop

Bigstuff is one stage in a workflow; it reviews and reports, and leaves the acting to others. A typical loop:

1. **You write a plan idea and rough notes.**
2. **Bigstuff reviews it.** The coding agent revises the plan for every item in `work`. If it thinks an item is wrong, it declines it with a reason instead of skipping it quietly.
3. **You answer the attention list.** The agent writes your decisions into the plan. Bigstuff records no decisions; the plan is the record.
4. **Bigstuff verifies the revision** (`--verify <previous session>`, plus `--declined declined.json` for the items the agent declined). It checks that each earlier finding was addressed, that no revision broke something the plan needed, and looks for new issues.
5. **Repeat** until `verify.status` is `done` and the attention list is empty, or nothing changes between rounds, or you call it.
6. **An agent builds from the plan**, and reviews its own code.

Each run's report feeds the next. An item the agent fails to address two runs in a row goes to you as `stuck`, and a declined item goes to you as `agent_declined`; neither returns to the agent's queue.

Bigstuff doesn't run the loop itself: your coding agent or a separate tool runs the rounds. `--lean` gives the person each round's decisions and nothing else. To read one family's whole review: `bigstuff sessions show <id> --family <name>`.

---

## Terms

**Reviews**

| Term | Meaning |
|---|---|
| **Artifact** | What is reviewed: files (Markdown, text, any format), or text from stdin or MCP. |
| **Session** | One review of one artifact, stored under `.bigstuff/sessions/<session_id>/`. |
| **Round** | One turn for every reviewer. Round 1 is blind; in round 2 reviewers check each other's findings under slot names. There are at most two. |
| **Ballot** | A reviewer's structured answer for a round: a verdict, rubric scores, a summary and findings (round 1), or stances, match decisions and updates (round 2). |
| **Verdict** | `APPROVE`, `APPROVE_WITH_NITS`, `REVISE` or `REDESIGN`, derived from the work queue and the attention list (`voted_verdict` keeps the families' vote). |
| **Outcome** | `consensus`, or `no_consensus` when a blocker or major finding, a blocking design question, or a `--verify` item that matters is still disputed or split. |
| **Report** | The final, de-anonymized result (`report.md`, `report.json`): the attention list, the work queue, then every finding with its tier and support. |

**Reviewers**

| Term | Meaning |
|---|---|
| **Runtime** | The agent CLI that runs a reviewer: `claude`, `codex`, `antigravity` (alias `agy`). A runtime is not a model; Antigravity, for example, runs Gemini models. |
| **Model** | What the runtime runs, chosen with `runtime:model` or `[backends.<runtime>] model`. Unset means the runtime's default model. |
| **Reviewer** | One panel seat: a runtime plus a model. One runtime can fill several seats with different models. |
| **Reviewer ID** | The stored key for a reviewer: `runtime:model`, or the bare runtime when no model was chosen. |
| **Slot** | The anonymous name a reviewer has during a session: `Reviewer A`, `Reviewer B`, … Slots are shuffled each session. |
| **Family** | The vendor of the model that answered a turn (`anthropic`, `openai`, `google`, `deepseek`, …), from the model each turn reports, else the requested one. Unrecognised models are `unknown` and never count. Families, not reviewers, are counted. |

**Findings and votes**

| Term | Meaning |
|---|---|
| **Finding** | One issue a reviewer raises: kind (`defect`, `omission`, `deviation`), category, severity (`blocker`, `major`, `minor`, `nit`), a one-line claim, an anchor, evidence and a proposal. The report numbers findings `F<n>`. |
| **Anchor** | Where a finding points: a quoted span of a file (`line`), a heading (`section`) or the whole artifact (`global`). Quotes are checked against the text captured when the artifact was loaded. |
| **Stance** | A vote on a peer's finding: `endorse`, `dispute` or `cannot_verify`, with an optional severity opinion. |
| **Match** | Two findings from different reviewers that describe the same issue. Bigstuff proposes pairs from overlapping anchors, or, when one reviewer's quote isn't found in the text, from its stated lines plus clearly shared wording; reviewers from a family that wrote neither finding confirm them. |
| **Tier** | Each cluster of matched findings ends `converged` (raised independently by two or more families), `corroborated` (endorsed by another family), `disputed`, `dismissed` or `single`. |
| **Item** | An earlier finding carried into a `--verify` run, judged `fixed`, `partial`, `not_fixed` or `obsolete`. An item ends `converged` (two or more families agree in round 1), `agreed` (after round 2) or `split`. |
| **Design question** | A decision the plan leaves open, with 2–5 options. Questions are matched and tiered like findings; the open ones form the disagreement map (`decisions_needed`). |
| **Work queue** | Issues the families settled well enough for a coding agent to fix without asking anyone (`work`). |
| **Attention list** | What a person should look at, ranked and budgeted, each item with the reason it needs a human (`attention`). |

---

## How a review works

Findings that reviewers from different model families raise independently, before any discussion, are stronger evidence than agreement reached by debate.

```mermaid
flowchart TD
    P["Pre-flight: 2+ known families,<br/>an explicit model for agy"] --> R1["Round 1: blind findings and design questions,<br/>one claim and one anchor each"]
    R1 --> AN["Check anchors against the loaded text;<br/>propose pairs with overlapping anchors"]
    AN -->|"blocker/major findings, pairs,<br/>split items or questions"| R2["Round 2: stances, match decisions,<br/>own updates, item updates,<br/>question stances"]
    AN -->|nothing to examine| T
    R2 --> T["Confirm matches, cluster,<br/>final tiers and severity"]
    T --> W["Work queue: settled issues,<br/>for the coding agent"]
    T --> A["Attention list: ranked,<br/>for the person"]
    W --> V["Verdict, derived from the two lists"]
    A --> V
```

- **Round 1, blind.** Each reviewer reads the artifact on its own, with read-only access to the repository (`Read/Glob/Grep` for claude, `--sandbox read-only` for codex, deny rules on writes, commands, MCP and network for agy). It returns findings, each with one claim and one anchor, and the design questions it thinks the plan leaves open.
- **Round 2.** Reviewers see each other's findings under slot names only. They check peers' claims against the plan and the repository, take a stance on each, decide proposed matches, and update or withdraw their own. Matching and clustering are deterministic; no moderator model is involved.
- **There is no third round.** A dispute that survives round 2 goes to a person.
- **Families, not reviewers, are counted.** Two Claude seats are one family. Each family's stance on a cluster is its most negative seat's. A seat whose model changes family mid-session is recorded but no longer counted.
- **Tiers.** With `O` the families that raised a cluster, `E`/`D` the other families that endorse/dispute it, and `Q` = ⌈⅔ × families⌉: `dismissed` when |D| ≥ Q and |D| > |O|+|E|; `disputed` when |D| ≥ 1 and |D| ≥ |O|+|E|; `converged` when a confirmed match joins two families (and, for line findings, an anchor was found); `corroborated` when another family endorses it; otherwise `single`, with a reason.
- **Severity** is the members' highest unless at least Q families that didn't raise it agree on another value.
- **`--author-model <model>`** names the model that wrote the plan: its family's votes in favour of its own work aren't counted.
- **Failures.** A failed seat doesn't cancel the round. Fewer than 2 families after round 1, or fewer than Q answering round 2, aborts the session (exit 5). Any failure marks the report `degraded`.

### Two families: reduced mode

A panel with exactly two known families (say `claude,codex`) runs in reduced mode; the report says so (`panel.reduced`, and a `two_families` warning).

- **Matches.** No neutral family can confirm a match, so the two authors decide it. Two findings merge when each author endorses the other's finding and their anchors agree (line anchors at most 2 lines apart, or the same heading), or both authors named the pair. Design questions merge when both authors named the pair. The same rule applies with three families when the third is the author's (`--author-model`).
- **The work queue takes only converged findings.** A corroborated finding has the other family's endorsement but only one family found it, so it goes to the attention list as `unsettled`; a blocker or major one blocks the verdict.
- **Dismissal** needs two disputing families, so with two families a finding leaves only by withdrawal; a dispute makes it `disputed`.
- **`--author-model`** with the author's family on the panel leaves one independent family. For `--verify` items that family's value settles the item, unless a counted author-family vote dissents.

**Anonymity.** Reviewers can read the workspace, so while a session runs its folder holds nothing that maps a slot to a reviewer: ballots, raw output, round states and the key stay in memory until the session finishes, aborts or is cancelled. A hard crash (`kill -9`) loses that session's round files; a session left `running` with no live process means that happened. Finished sessions are de-anonymized on purpose.

---

## Who reads what

The report leads with what a person should spend time on, and hands everything the families settled to the coding agent.

- **Routing.** Every finding goes to exactly one place; the first matching rule wins:
  1. Withdrawn: the archive. Dismissed: attention (`overruled`) if blocker/major, else the archive. The majority won, so it informs: it doesn't block or count against the verdict, but a family that knows the topic can't be outvoted out of sight.
  2. Any `cannot_verify`: attention (`unverifiable`) if blocker/major, else the archive.
  3. Any dispute: attention (`disputed`) if blocker/major, else the archive.
  4. Settled (it would pass rule 5 or 6) and kind `deviation`, or flagged `depends_on_intent` by its reviewer: attention (`deviation`, `decision`).
  5. `converged`: the **work queue**.
  6. `corroborated` with a checked anchor and endorsed by every counted peer family: the work queue (not with two families).
  7. `single` (one family raised it and no other endorsed it): attention (`single`) if blocker/major, else the archive. It informs; it doesn't block the verdict.
  8. Anything else: attention (`unsettled`) if blocker/major, else the archive.

  Once another family disputes a finding or can't verify it, rules 1 to 3 test the higher of its effective severity and its raisers' (`stated_severity`), so the panel can't hide a doubted finding by voting it down to minor. Such an item is ranked and shown at that severity, with the panel's beside it (`panel_severity`, "major (panel: minor)"), and it blocks only if the panel's severity is blocker/major.

  A settled finding whose families split only on severity (one says major, another minor) still goes to the work queue: they agree it's real, and the agent fixes it either way. Its entry carries `severity_split` with each family's rating.

  Open design questions go to attention as `decision`. Of `--verify` items, `not_fixed` and `partial` go to the work queue; an item still unaddressed in the next run goes to attention as `stuck`. A revision that any family says did harm (`fix_harm`) goes to attention as `disputed`, blocks at any severity and is carried by the next `--verify`. The author family's harm report counts too, since it speaks against its own work, unless two or more counted families checked the fix and found no harm (`harm_cleared`). Every harm report keeps its reason (`harm_notes`).
- **The attention list** shows the top `--attention N` items (default 5) and counts the rest. Blocking items come first, then by reason (`stuck`, `decision`, `disputed`, `agent_declined`, `deviation`, `unverifiable`, `overruled`, `unsettled`, `single`, `high_stakes`, `uncovered`), then severity. Each item carries each family's position and its view in a sentence or two (`views`, from each finding's `support.stances`, endorsers included; the full report gives every family's whole argument), what would settle it, a rough time cost and a `rank_key` with a one-line explanation. A header, outside the budget, names every blocker and major handed to the agent, so nothing serious is fixed out of sight.
- **High stakes.** Reviewed files under protected globs get a `high_stakes` item, at most 2 shown. The global config lists them in `[stakes] paths = [...]` (for example `"docs/architecture/**"`), and any `bigstuff.toml` always counts; a repository's `bigstuff.toml` may only add `[stakes] paths` (at most 50).
- **Uncovered.** Artifact files no reviewer could read (binary, or too large to include) become one `uncovered` item.
- **Labels.** Every finding and question has a `label` as well as its ID: 2–4 hyphenated words such as `skill-duration`, given by the reviewer who raised it (or made from its claim), unique within the report. An item keeps its label, and F and Q numbers never repeat, across every `--verify` run of a loop (`numbering` in the report says where the next run starts). Reports show `skill-duration (F4)`.
- **`--lean`** prints only the decisions for you, each with every family's view in a sentence or two (an `overruled` item also says who overruled it), and the agent's queue as one count line. The archived `report.md` is always the full report.
- **Agent pushback.** The coding agent may decline a work item it thinks is wrong: `--verify <report> --declined declined.json` with `[{"id": "F3", "reason": "..."}]` (an item's label works as its `id` too). The item is re-assessed and goes to attention as `agent_declined`, beside the agent's reason; it never returns to the queue.
- **The verdict** is derived: `REDESIGN` when a quorum of families vote it; `REVISE` when the work queue holds a blocker/major or the attention list a blocking item; `APPROVE_WITH_NITS` when anything else remains; `APPROVE` when both lists are empty apart from informational items (`overruled`, `high_stakes`, `uncovered`). `voted_verdict` keeps the families' vote.

## Follow-up runs: verify and the disagreement map

- **`--verify <session ID, report.json or session dir>`** turns a previous report into items: every unresolved item it carried, plus its work queue at every severity (`--verify-all` adds single findings and minors). Reviewers judge whether the revised plan addresses each item (`fixed`, `partial`, `not_fixed`, `obsolete`), and answer `fix_harm` for each addressed one: did the revision break something the plan needed, or add a new problem? The harm check is what catches a revision made for a false finding. Each item's anchor is re-checked against the new text and shown as a hint; a quote that is gone never implies `fixed`. A new finding whose anchor overlaps an unresolved item is proposed as a match to it and, if a neutral family confirms, joins the item.
- **`verify.status`** is `done` when every blocker/major item is agreed `fixed` or `obsolete`, no revision did harm, and no new blocker/major finding stands: feed each report into the next run until it is. `--verify-only` skips new findings. At most 60 items are carried (`--max-items`).
- **Items are tallied per family:** a family's value is the one its seats agree on, else `mixed`, which dissents. Split blocker/major items go to round 2. An item judged `not_fixed` or `partial` counts as a finding of its severity in the verdict.
- **The disagreement map** (on by default; `--no-map` turns it off) asks reviewers for the design questions the plan leaves open. Questions are matched by their wording and by reviewers pairing them, confirmed by neutral families, and answered in round 2 (`is_open` yes/no/cannot_verify, a preferred option). `decisions_needed` lists the open questions, then disputed findings with each family's position, then a verdict split. Bigstuff records no answers: have your agent write the decisions into the plan, so the next review sees them.

---

## Reviewers: runtimes and models

A reviewer is `runtime`, `runtime:model`, or `claude@<provider>[:model]` for a vendor endpoint, from `-b`/`--backends`, the MCP `backends` argument, or the configured defaults. The model may also come from `[backends.<runtime>] model` or `BIGSTUFF_<RUNTIME>_MODEL`; a configured model counts as chosen, so it is part of the reviewer ID. `agy` works as an alias for `antigravity` everywhere, including `[backends.agy]` and `BIGSTUFF_AGY_*`.

- **Reviewer IDs** are the keys in `anonymization_key.json`, `session.json` and `report.json`. A reviewer without a model has the bare runtime as its ID.
- **Duplicates** are compared after aliases and configured models are resolved, so `claude,claude:opus` with `model = "opus"` configured is the same reviewer twice. That is an error in a request; in a default list the duplicate is dropped with a warning.
- **Reported model.** `claude` says which model it ran, and `codex` prints it in its startup banner; the first one reported is stored as `reported_model`, and each round's is in the report's seat timeline. `agy` doesn't report one, so `doctor` warns when none is configured for it, and pre-flight refuses `agy` without a model.
- **Labels** such as `claude-opus-5-5 (claude)` appear in `report.md`, `sessions list` and the CLI. Prompts and round states name slots only.

### Vendor endpoints: more families through the claude CLI

Several vendors serve their models through an Anthropic-compatible API, and the claude CLI can run against one. Bigstuff uses this to add model families beyond claude, codex and agy:

```bash
export DEEPSEEK_API_KEY=...
bigstuff review docs/plan.md -b claude,codex,claude@deepseek     # three families, no agy needed
```

| Provider | Family | Default model | Key variable | Tested |
|---|---|---|---|---|
| `deepseek` | deepseek | `deepseek-v4-pro` | `DEEPSEEK_API_KEY` | yes |
| `zhipu` | zhipu (GLM) | `glm-5.4` | `ZAI_API_KEY` | no |
| `moonshot` | moonshot (Kimi) | `kimi-k3` | `MOONSHOT_API_KEY` | no |
| `minimax` | minimax | `MiniMax-M4` | `MINIMAX_API_KEY` | no |
| `alibaba` | alibaba (Qwen) | `qwen3.7-max` | `DASHSCOPE_API_KEY` | no |

**Untested providers.** Only `deepseek` has run live. The others follow each vendor's own Claude Code guide and are assumed to work. `bigstuff doctor` lists them all, and whether each key is set.

**Rules for provider seats:**
- **The key** comes only from the provider's environment variable. It is never logged or archived, and the backend scrubs it from its output and errors.
- **Isolation.** Each turn runs the claude CLI with a fresh, empty, private config directory, deleted afterwards, and every inherited `ANTHROPIC_*` and `CLAUDE_*` variable removed. Your own Anthropic login, settings, hooks and MCP servers never reach the vendor. `[backends.claude] model` and `extra_args` don't apply to provider seats; `[backends.claude] binary` does.
- **Protected files.** The seat's config directory holds deny rules that stop its Read, Glob and Grep from opening credential locations: `~/.claude`, `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.config`, `~/.docker`, `~/.kube`, `~/.netrc`, `~/.git-credentials` and similar. Whatever the seat reads goes to the vendor. A protected directory that contains the workspace is left readable, since the review needs the artifact.
- **Attribution.** A vendor endpoint echoes the model name it was asked for, so the model it served can't be observed. A provider seat is attributed to the model Bigstuff requested (source `endpoint-declared`). If the CLI reports any other model, the seat fails rather than being relabelled.
- **The reviewer ID always names the provider** (`claude@deepseek:deepseek-v4-pro`), so the same model through two endpoints stays two reviewers.
- **Timeouts.** Vendor turns can run long, so each built-in provider sets `turn_timeout_seconds = 900` for its seats.
- **Independence.** A model trained on another family's outputs may share that family's blind spots, which weakens the case that its agreement is independent.

**Configuration.** Providers come only from the built-ins and the global config. A repository's `bigstuff.toml` can't set them, since it could otherwise send your key and code to its own server. To change or add one:

```toml
[providers.deepseek]          # keys merge over the built-in entry
default_model = "deepseek-flash"

[providers.acme]              # any vendor with an Anthropic-compatible endpoint
base_url = "https://api.acme.ai/anthropic"   # https only
key_env = "ACME_API_KEY"
default_model = "acme-coder-2"
small_model = ""              # the CLI's helper model; empty: default_model
turn_timeout_seconds = 900
```

A configured or overridden entry counts as untested. If a new model's name maps to no known family, pre-flight refuses the seat; add its prefix under `[families]`.

---

## The archive

Every session writes plain UTF-8 Markdown and JSON under `.bigstuff/sessions/<session_id>/`. To keep shared history small and free of merge conflicts:

- **Pointers, not copies.** Reviewing committed files stores pointers (`artifact_ref.json`: file paths, commit SHAs, blob hashes, dirty flags). A full `artifact.md` is written only when a pointer couldn't reproduce the input later: stdin or inline text, uncommitted files, files outside git, or `--save-snapshot`. Archived prompts leave out the artifact body.
- **Portable.** Stored paths are relative to the workspace, and `.bigstuff/.gitignore` ignores only `tmp/`, so the archive can be committed. Raw CLI output is kept verbatim.

```text
.bigstuff/
├── .gitignore                               # Managed block: ignores tmp/ only
├── format.json                              # Archive format version
└── sessions/
    └── 20261219-165500-a1b2c3/
        ├── artifact_ref.json                # Pointers to what was reviewed
        ├── artifact.md                      # Only when pointers can't reproduce the input
        ├── session.json                     # Timestamps, status, reviewers (after the session)
        ├── anonymization_key.json           # Slot <-> reviewer, written when the session ends
        ├── report.md                        # Final de-anonymized report
        ├── report.json                      # Machine-readable report
        ├── round_01/
        │   ├── state.json                   # Findings, stances, matches and items after the round, by slot
        │   └── ballots/
        │       ├── Reviewer_A.prompt.md     # The round's prompt (artifact body left out)
        │       ├── Reviewer_A.raw.txt       # Unedited CLI output
        │       ├── Reviewer_A.json          # Validated ballot
        │       └── Reviewer_A.attempt1.failed.txt  # Only if an attempt failed
        └── round_02/
            └── ...
```

```bash
bigstuff sessions list                          # past sessions
bigstuff sessions show <SESSION_ID>             # a session's final report
bigstuff sessions show <SESSION_ID> --round 1   # one round's state
bigstuff sessions show <SESSION_ID> --family google   # one family's whole review (--json too)
```

**One family's view.** When you suspect that a family knows a topic better than the others, or worse, `--family` shows everything it said and what became of it. It reads only the session's files, so it works on any finished session, old ones included.

- **Where it stood alone**, at the top:
  - findings only it raised that no other family endorsed (an `overruled` one is marked);
  - its dispute or can't-verify on a finding two or more other families backed;
  - its endorsement of one two or more disputed;
  - votes that weren't counted, with the reason;
  - a verdict different from a strict majority of the others;
  - answers to design questions or `--verify` items that two or more other families answered differently.
- **The rest:**
  - its verdict per round, scores and summary;
  - each finding it raised, with its tier, destination and its own round-2 update;
  - its stance on every other finding, with its full argument;
  - its answers to design questions and `--verify` items;
  - the paths of its raw ballots.

Which votes counted follows the engine's own rules (`counting.py`): a seat's stance on its own finding, an unknown or off-panel family, a round answered by a different model family, and under `--author-model` the author family's votes in its own favour don't count.

---

## MCP server

Run `bigstuff mcp` (or `bigstuff-mcp`) over stdio so a coding agent (Claude Code, Codex, Antigravity, Cursor) can request reviews while it works:

```json
{
  "mcpServers": {
    "bigstuff": {
      "command": "bigstuff-mcp"
    }
  }
}
```

| Tool | What it does |
|---|---|
| `bigstuff_doctor` | Installed runtimes, each one's configured model and whether it reports its model, agy's models, the vendor providers, `default_reviewers`, whether the default panel is ready (`convergence_ready`), and `warnings`. |
| `bigstuff_review` | Review `paths` (inside the workspace) or `artifact_text`. `backends` lists reviewers as `runtime`, `runtime:model` or `claude@<provider>[:model]`. Optional: `context`, `author_model`, `verify` (a previous session ID or report), `declined` (work items the agent declined, `[{"id", "reason"}]`), `max_items`, `design_map`, `attention` (items shown, default 5). Returns the report with `work` and `attention`; `warnings` lists problems that didn't stop the review. |
| `bigstuff_list_sessions` | Archived sessions. |
| `bigstuff_get_session` | A session's report, header (with reviewer identities) and round states. |

---

## Configuration

Configure runtime paths and preferred models once, globally. Add a `bigstuff.toml` to a repository only when it needs something different.

### Precedence (lowest to highest)

1. **Built-in defaults** and auto-discovery (`PATH`, `~/.local/bin`, `~/.npm-global/bin`, `~/.local/share/pnpm`, `~/.bun/bin`, `~/.cargo/bin`, `/opt/homebrew/bin`, `/usr/local/bin`, `~/.nvm/versions/node/*/bin`)
2. **Global config**: `~/.config/bigstuff/config.toml` (respects `$XDG_CONFIG_HOME`, or `$BIGSTUFF_CONFIG` for an exact path)
3. **Workspace config**: `<repo>/bigstuff.toml`, deep-merged over the global config. A cloned repository is untrusted, so it may only set `default_reviewers`, `default_backends`, `[consensus]`, `backends.<name>.model` and extra `[stakes] paths`; `binary`, `extra_args`, `[providers]` and invalid model names there are ignored with a warning.
4. **Environment variables**: `BIGSTUFF_<RUNTIME>_BIN`, `BIGSTUFF_<RUNTIME>_MODEL`, `BIGSTUFF_DEFAULT_REVIEWERS`, `BIGSTUFF_DEFAULT_BACKENDS`
5. **CLI flags and MCP tool arguments**

**Default reviewers**, used when a review names none: `BIGSTUFF_DEFAULT_REVIEWERS`, then `BIGSTUFF_DEFAULT_BACKENDS`, then the highest config layer that sets `default_reviewers` or `default_backends` (within one layer `default_reviewers` wins), then `claude` and `codex`. Antigravity is never a default without a model, because it serves several families.

**Model names** are 1–100 characters from `A-Z a-z 0-9 . _ : / @ -` and may not start with `-`. They are passed to the runtime CLI as arguments, so they are visible in the process list.

```bash
bigstuff config init           # create ~/.config/bigstuff/config.toml
bigstuff config show           # the config files in use and the merged result
bigstuff config init --local   # create a repo-local ./bigstuff.toml
```

Example `~/.config/bigstuff/config.toml`:

```toml
# Two families (claude: Anthropic, codex: OpenAI) run in reduced mode; a third runs the
# full protocol. Antigravity serves several families, so it always needs a model.
default_backends = ["claude", "codex"]
# Or name models per reviewer (runtime:model); this wins over default_backends.
# For a third family, add Gemini through antigravity (`agy models` lists the choices):
# default_reviewers = ["claude", "codex", "agy:gemini-4-neon-high"]

[consensus]
turn_timeout_seconds = 300
turn_retries = 1

[backends.claude]
# binary = "/custom/path/to/claude"
# model = "claude-opus-5-5"
extra_args = []

[backends.codex]
# binary = "/custom/path/to/codex"
# model = "gpt-6-luna"
extra_args = []

[backends.antigravity]
# binary = "/custom/path/to/agy"
# model = "gemini-4-neon-high"   # `agy models` lists the choices
extra_args = []
```

| `[consensus]` key | Meaning |
|---|---|
| `turn_timeout_seconds` | How long one reviewer turn may take. |
| `turn_retries` | Retries for a failed turn. A seat that keeps failing is dropped from the round; too few families left aborts the session. |

**Exit codes:** `2` for input or execution errors, `3` with `--fail-on-no-consensus` when the outcome is `no_consensus`, `4` with `--fail-on-revise` for a `REVISE` or `REDESIGN` verdict, `5` for an aborted session. When several apply, the first in this order wins: `5`, `2`, `3`, `4`. A `no_consensus` outcome comes from a disputed blocker or major finding, which also makes the verdict `REVISE` or `REDESIGN`, so with both flags such a review exits `3`.

---

## Security notes

- **Reviewers can read more than the repository.** Each seat starts in the workspace with read-only tools (`claude`: only `Read`, `Glob` and `Grep`; `codex`: its read-only sandbox; `agy`: the deny rules below), so no reviewer can write files or run commands. Read-only isn't confined to the workspace, though: a reviewer can open any file your user account can read, including other projects and the earlier sessions in `.bigstuff/sessions/`, and whatever it reads goes to that model's vendor. Vendor seats (`claude@<provider>`) also deny reads of common credential locations (`~/.ssh`, `~/.aws`, `~/.config`, `~/.claude` and similar); plain `claude`, `codex` and `agy` seats rely on your own settings for that. Run reviews only where everything your account can read is fine to send to every vendor on the panel, or isolate them (a container, or a separate user account).
- **A reviewed file can carry a prompt injection.** Anchors outside the workspace, inside `.git` or `.bigstuff`, or with absolute or `..` paths are rejected and reported. The verdict is derived from deterministic rules, not from any one reviewer's text.
- **Antigravity (`agy`).** Bigstuff sends the prompt as one stream-json `user` event and passes `--settings` with deny rules for `write_file(*)`, `command(*)`, `mcp(*)`, `read_url(*)`, `execute_url(*)` and `download_url(*)`; file reads stay allowed. Antigravity can load hooks, MCP servers and plugins from the reviewed folder's `.agents/` directory once the folder is trusted, and repo-defined hooks aren't covered by the deny rules, so don't mark untrusted repositories as trusted in Antigravity. Its `search_web` tool isn't covered by any permission rule; the reviewer prompt tells every model to work offline, but for `agy` that is an instruction, not an enforced limit.

---

## Development

```bash
uv sync
uv run pytest -q
uv run ruff check src tests
uv run bigstuff …     # run from the checkout
```

## License

MIT. See [LICENSE](https://github.com/smiletastekittens/bigstuff/blob/main/LICENSE).
