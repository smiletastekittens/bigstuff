"""MCP server: Bigstuff reviews, plus the session archive."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer as _MCPServer

from bigstuff import __version__
from bigstuff.artifacts import (
    LoadedArtifact,
    load_files_artifact,
    load_inline_artifact,
)
from bigstuff.backends import (
    RUNTIMES_REPORTING_MODEL,
    SUPPORTED_CLI_BACKENDS,
    ReviewerBackend,
    build_cli_backend,
    model_status,
    parse_reviewer_spec,
    resolve_reviewers,
)
from bigstuff.config import BigstuffConfig
from bigstuff.convergence.attention import AttentionConfig
from bigstuff.convergence.engine import ConvergenceEngine
from bigstuff.convergence.families import family_of, preflight_errors
from bigstuff.convergence.items import build_items_setup, parse_declined
from bigstuff.schemas import reviewer_id_for
from bigstuff.storage import SessionArchive

mcp = _MCPServer(
    name="bigstuff",
    version=__version__,
    instructions=(
        "Bigstuff reviews plans and designs with a blind panel of local coding agents (claude, "
        "codex, agy, claude@<provider>) from 2+ model families, matches their findings across "
        "families, and returns a `work` queue for the coding agent and a ranked `attention` list "
        "for the human. Sessions are archived under .bigstuff/sessions/. Bigstuff records no "
        "decisions: revise the plan for `work`, write the human's answers to `attention` into the "
        "plan, then review again with `verify`."
    ),
)


def _resolve_workspace(workspace_dir: str) -> Path:
    return Path(workspace_dir).expanduser().resolve() if workspace_dir.strip() else Path.cwd().resolve()


async def select_active_backends(
    requested: list[str] | None,
    cfg: BigstuffConfig,
    warnings: list[str] | None = None,
) -> list[ReviewerBackend]:
    """Resolve explicit reviewers (failing if unavailable) or auto-select installed defaults.

    Reviewers are `runtime`, `runtime:model` or `claude@<provider>[:model]`. Notes about the default list (such as a
    duplicate dropped) are appended to `warnings` when given.
    """
    candidates, notes = resolve_reviewers(requested or None, cfg)
    if warnings is not None:
        warnings.extend(notes)
    # One health probe per runtime and binary, however many models it runs.
    probes: dict[tuple[str, str], Any] = {}
    health = []
    for b in candidates:
        key = (b.name, str(getattr(b, "_binary_override", "") or ""))
        if key not in probes:
            probes[key] = await b.check_health()
        health.append((b, probes[key]))

    if requested:
        missing = [
            f"{reviewer_id_for(b.name, b.model_hint, getattr(b, 'provider', ''))} ({h.detail})"
            for b, h in health
            if not h.available
        ]
        if missing:
            raise RuntimeError("Requested reviewer(s) unavailable: " + "; ".join(missing))
        return candidates

    available = [b for b, h in health if h.available]
    if not available:
        names = ", ".join(reviewer_id_for(b.name, b.model_hint, getattr(b, "provider", "")) for b in candidates)
        raise RuntimeError(
            f"None of the default reviewers ({names}) has its runtime installed. "
            "Run `bigstuff doctor`, or set binary paths in your global config."
        )
    return available


def resolve_input_artifact(
    *,
    ws: Path,
    paths: list[str] | None = None,
    artifact_text: str = "",
    title: str = "",
    save_snapshot: bool = False,
) -> LoadedArtifact:
    if not paths and not artifact_text.strip():
        raise ValueError("Provide one artifact source: `paths` or `artifact_text`.")
    if paths and artifact_text.strip():
        raise ValueError("Specify exactly one artifact input mode (`paths` or `artifact_text`).")

    if paths:
        return load_files_artifact(
            paths,
            workspace_dir=ws,
            title=title,
            save_snapshot=save_snapshot,
        )
    return load_inline_artifact(
        artifact_text,
        workspace_dir=ws,
        title=title or "Inline Artifact",
    )


def runtime_models(cfg: BigstuffConfig) -> dict[str, dict[str, Any]]:
    """For doctor: the models each runtime that can list them offers (antigravity: `agy models`),
    with their families, so a caller never has to guess a model name. `note` says when the list
    is a cached one or couldn't be fetched."""
    out: dict[str, dict[str, Any]] = {}
    for name in SUPPORTED_CLI_BACKENDS:
        backend = build_cli_backend(name, cfg.backends.get(name))
        lister = getattr(backend, "list_models", None)
        if lister is None:
            continue
        models = [{"id": mid, "name": label, "family": family_of(mid, cfg.families)} for mid, label in lister()]
        out[name] = {"models": models, "note": getattr(backend, "models_note", "")}
    return out


def provider_statuses(cfg: BigstuffConfig) -> list[dict[str, Any]]:
    """For doctor: each vendor endpoint the claude CLI can run against (no network call)."""
    out = []
    for name, p in sorted(cfg.providers.items()):
        out.append(
            {
                "name": name,
                "reviewer": f"claude@{name}",
                "base_url": p.base_url,
                "key_env": p.key_env,
                "key_set": bool(os.environ.get(p.key_env, "").strip()),
                "default_model": p.default_model,
                "small_model": p.haiku_model,
                "family": family_of(p.default_model, cfg.families),
                "tested": p.tested,
            }
        )
    return out


def convergence_readiness(cfg: BigstuffConfig, available: list[str]) -> list[str]:
    """Why the default panel can't run a review (doctor warns; it never fails).

    The panel is what `review` would run: the default reviewers whose runtime is installed.
    """
    installed = set(available)
    specs = cfg.default_reviewer_specs or available
    seats: list[tuple[str, str, str]] = []
    missing: list[str] = []
    notes: list[str] = []
    for spec in specs:
        try:
            runtime, model, provider = parse_reviewer_spec(spec)
        except ValueError:
            continue
        if runtime not in installed:
            missing.append(spec)
            continue
        if provider:
            pcfg = cfg.providers.get(provider)
            if pcfg is None:
                notes.append(f"default reviewer {spec}: unknown provider {provider!r}")
                continue
            if not os.environ.get(pcfg.key_env, "").strip():
                notes.append(f"default reviewer {spec}: {pcfg.key_env} isn't set")
                continue
            seats.append((runtime, model or pcfg.default_model, provider))
            continue
        override = cfg.backends.get(runtime)
        seats.append((runtime, model or (override.model if override and override.model else ""), ""))
    notes = [f"default reviewer {spec} isn't installed" for spec in missing] + notes
    return notes + preflight_errors(seats, cfg.families)


@mcp.tool()
async def bigstuff_doctor(workspace_dir: str = "") -> dict[str, Any]:
    """Check which local coding agent CLIs (claude, codex, agy) are installed and ready."""
    ws = _resolve_workspace(workspace_dir)
    cfg = BigstuffConfig.load(ws)
    statuses: list[dict[str, Any]] = []
    available_names: list[str] = []
    warnings: list[str] = cfg.notes

    for name in SUPPORTED_CLI_BACKENDS:
        override = cfg.backends.get(name)
        backend = build_cli_backend(name, override)
        h = await backend.check_health()
        model, model_warning = model_status(name, override.model if override else "")
        statuses.append(
            {
                "name": h.name,
                "available": h.available,
                "binary_path": h.binary_path,
                "version_hint": h.version_hint,
                "detail": h.detail,
                "configured_model": model,
                "reports_model": name in RUNTIMES_REPORTING_MODEL,
            }
        )
        if h.available:
            available_names.append(h.name)
            if model_warning:
                warnings.append(model_warning)

    convergence = convergence_readiness(cfg, available_names)
    return {
        "workspace_dir": str(ws),
        "config_sources": BigstuffConfig.describe_sources(ws),
        "available_backends": available_names,
        "providers": provider_statuses(cfg),
        "runtime_models": await asyncio.to_thread(runtime_models, cfg),
        "convergence_ready": not convergence,
        "convergence_warnings": convergence,
        "default_reviewers": cfg.default_reviewer_specs,
        "backends": statuses,
        "warnings": warnings,
    }


@mcp.tool()
async def bigstuff_review(
    paths: list[str] | None = None,
    artifact_text: str = "",
    title: str = "",
    context: str = "",
    backends: list[str] | None = None,
    save_snapshot: bool = False,
    workspace_dir: str = "",
    author_model: str = "",
    verify: str = "",
    verify_all: bool = False,
    verify_only: bool = False,
    max_items: int = 60,
    design_map: bool = True,
    attention: int = 5,
    declined: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run a blind review: round 1 alone, then a round where reviewers check each other's
    findings anonymously. Findings are matched across model families and tiered (converged,
    corroborated, disputed, single, dismissed), counted per family. It needs reviewers from at
    least 2 known families; with exactly 2 it runs in reduced mode (no neutral family confirms
    matches, and only converged findings go to `work`). Returns the report (`outcome`,
    `verdict`, `findings` with `F<n>` IDs, `work`, `attention`). `author_model` names the model
    that wrote the artifact: its family's favourable votes don't count.

    - `verify`: a previous session ID, report.json or session directory. Reviewers
      judge each unresolved finding `fixed`, `partial`, `not_fixed` or `obsolete`; the report's
      `verify.status` is `done` when every blocker/major item is agreed fixed or obsolete and no
      new blocker/major finding stands. Feed each report into the next call to loop until done.
      It carries the previous report's `work` queue at every severity, plus unresolved items.
      `verify_all` also carries single findings and minors; `verify_only` skips new findings.
      An agent loop: fix `work`, call again with `verify`, and stop when `work_remaining` is 0;
      then hand `attention` to the human. Items that stay unfixed two runs in a row go to the
      human as `stuck` and stop coming back to `work`.
    - `max_items` caps the `verify` items (over it: error).
    - `design_map`: ask for design questions and return `decisions_needed`, the disagreement
      map (default: on). It records no answers.
    - Attention-first output: `work` lists settled defects for the coding agent to fix without
      asking anyone; `attention` lists what the human should look at, ranked, each with a
      `reason`, positions and `settle_by` (`attention` = how many to show, default 5). The
      `verdict` is derived from the two lists (`voted_verdict` keeps the families' vote).
    - `declined`: with `verify`, the work items you (the coding agent) declined, as
      `[{"id": "F3", "reason": "..."}]`. They go to the human as `agent_declined`, never back to
      `work`. Decline when you think an item is wrong; don't silently skip it.

    Stores codebase/git pointers (`artifact_ref.json`) rather than duplicating repo files
    (unless `artifact_text` is inline or `save_snapshot=True`), alongside per-round rationales,
    de-anonymization attribution keys, and the final report under `.bigstuff/sessions/<session_id>/`.
    `warnings` lists problems that did not stop the review.
    `backends` lists reviewers as `runtime` or `runtime:model` (e.g. `["claude:opus",
    "claude:sonnet", "agy"]`); the same runtime may appear with different models. A vendor
    endpoint is `claude@<provider>[:model]` (e.g. `"claude@deepseek"`; doctor lists providers,
    and the provider's key must be in its environment variable). antigravity needs a model
    (`"agy:<id>"`): `bigstuff_doctor` returns its models in `runtime_models`. Defaults for
    `backends` come from the global config (`default_reviewers`, `[backends.antigravity] model`). Reviewers are keyed by reviewer
    ID (`runtime[@provider]:model`, or the bare runtime when no model was chosen).
    """
    ws = _resolve_workspace(workspace_dir)
    cfg = BigstuffConfig.load(ws)
    artifact = resolve_input_artifact(
        ws=ws,
        paths=paths,
        artifact_text=artifact_text,
        title=title,
        save_snapshot=save_snapshot,
    )
    reviewer_notes: list[str] = []
    active_backends = await select_active_backends(backends, cfg, reviewer_notes)
    items_setup = build_items_setup(
        ws,
        verify=verify,
        verify_all=verify_all,
        verify_only=verify_only,
        max_items=max_items,
        declined=parse_declined(declined) if declined else None,
    )
    conv = ConvergenceEngine(
        workspace_dir=ws,
        backends=active_backends,
        consensus_config=cfg.consensus,
        family_map=cfg.families,
        author_model=author_model,
        items=items_setup,
        design_map=design_map,
        attention=AttentionConfig(budget=max(1, min(50, attention)), stakes_paths=cfg.stakes.effective_paths()),
    )
    result = await conv.run_session(artifact, user_context=context)
    result["warnings"].extend(reviewer_notes)
    if cfg.ignored_workspace_keys:
        result["warnings"].append(
            "Ignored repo-local bigstuff.toml keys (only allowed in the global config): "
            + ", ".join(cfg.ignored_workspace_keys)
        )
    return result


@mcp.tool()
def bigstuff_list_sessions(
    limit: int = 25,
    workspace_dir: str = "",
) -> dict[str, Any]:
    """List archived Bigstuff review sessions in `.bigstuff/sessions/`."""
    ws = _resolve_workspace(workspace_dir)
    archive = SessionArchive(ws)
    sessions = archive.list_sessions(limit=limit)
    return {"workspace_dir": str(ws), "count": len(sessions), "sessions": sessions}


@mcp.tool()
def bigstuff_get_session(
    session_id: str,
    include_rounds: bool = True,
    workspace_dir: str = "",
) -> dict[str, Any]:
    """A saved session's report, header (with the reviewer identities) and per-round states."""
    ws = _resolve_workspace(workspace_dir)
    archive = SessionArchive(ws)
    return archive.load_session_bundle(session_id, include_rounds=include_rounds)


def main() -> None:
    """Entry point for `bigstuff-mcp` stdio server."""
    mcp.run()


if __name__ == "__main__":
    main()
