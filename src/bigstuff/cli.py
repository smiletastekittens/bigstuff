"""Typer CLI for Bigstuff (`review`, `doctor`, `sessions`, `config`, `mcp`)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from bigstuff import __version__
from bigstuff.artifacts import ArtifactLoadError
from bigstuff.backends import (
    RUNTIMES_REPORTING_MODEL,
    SUPPORTED_CLI_BACKENDS,
    build_cli_backend,
    model_status,
)
from bigstuff.config import (
    BigstuffConfig,
    STARTER_CONFIG_TOML,
    global_config_path,
    workspace_config_path,
)
from bigstuff.convergence.attention import AttentionConfig
from bigstuff.convergence.engine import ConvergenceEngine, PreflightError, SessionAbortedError
from bigstuff.convergence.family_view import FamilyViewError, build_family_view, render_family_markdown
from bigstuff.convergence.items import ItemsError, ItemsSetup, build_items_setup, load_declined
from bigstuff.convergence.report import render_lean_markdown, render_report_markdown
from bigstuff.mcp_server import (
    convergence_readiness,
    main as run_mcp_server,
    provider_statuses,
    runtime_models,
    resolve_input_artifact,
    select_active_backends,
)
from bigstuff.schemas import reviewer_id_for
from bigstuff.storage import SessionArchive

app = typer.Typer(
    name="bigstuff",
    help="Blind multi-model review: findings matched across model families, routed to an agent queue and a ranked attention list.",
    no_args_is_help=True,
)
sessions_app = typer.Typer(
    help="Inspect archived review sessions and their round states.",
    no_args_is_help=True,
)
config_app = typer.Typer(
    help="Initialize or inspect global (~/.config/bigstuff/config.toml) and workspace configuration.",
    no_args_is_help=True,
)
app.add_typer(sessions_app, name="sessions")
app.add_typer(config_app, name="config")

err_console = Console(stderr=True)
out_console = Console()


def _warn_ignored_workspace_keys(cfg: BigstuffConfig) -> None:
    if cfg.ignored_workspace_keys:
        err_console.print(
            "[bold yellow]Warning:[/bold yellow] ignored repo-local bigstuff.toml keys "
            f"(set them in the global config instead): {', '.join(cfg.ignored_workspace_keys)}"
        )


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"bigstuff {__version__}")
        raise typer.Exit(0)


@app.callback()
def _root_callback(
    version: Annotated[
        Optional[bool],
        typer.Option("--version", "-V", callback=_version_callback, is_eager=True),
    ] = None,
) -> None:
    """Bigstuff CLI."""


@app.command("review")
def review_cmd(
    paths: Annotated[
        Optional[list[str]],
        typer.Argument(help="File paths or globs to review."),
    ] = None,
    stdin: Annotated[
        bool,
        typer.Option("--stdin", help="Read artifact content from standard input."),
    ] = False,
    title: Annotated[
        str,
        typer.Option("--title", help="Custom display title for the artifact."),
    ] = "",
    backends: Annotated[
        str,
        typer.Option(
            "--backends",
            "-b",
            help=(
                "Comma-separated reviewers, each `runtime`, `runtime:model` or "
                "`claude@<provider>[:model]` for a vendor endpoint (e.g. "
                "'claude,codex,claude@deepseek'). antigravity needs a model: agy:<id>. "
                "`bigstuff doctor` lists agy's models and the providers. Without -b: "
                "default_reviewers, else every installed runtime. Set defaults in the global "
                "config (`bigstuff config init`): default_reviewers = [...] or "
                "\\[backends.antigravity] model = \"<id>\"."
            ),
        ),
    ] = "",
    context: Annotated[
        str,
        typer.Option("--context", "-c", help="Extra author context or constraints for reviewers."),
    ] = "",
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace/repository directory."),
    ] = Path("."),
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit the report JSON to stdout."),
    ] = False,
    lean: Annotated[
        bool,
        typer.Option(
            "--lean",
            help="Print only the decisions for you, each with every family's view; the agent's queue is one count line.",
        ),
    ] = False,
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Also write final report to this file path."),
    ] = None,
    save_snapshot: Annotated[
        bool,
        typer.Option(
            "--save-snapshot",
            help="Persist a full `artifact.md` copy even for repo files (default stores pointers only).",
        ),
    ] = False,
    fail_on_no_consensus: Annotated[
        bool,
        typer.Option(
            "--fail-on-no-consensus",
            help="Exit with code 3 if the outcome is no_consensus. (An aborted session always exits 5.)",
        ),
    ] = False,
    fail_on_revise: Annotated[
        bool,
        typer.Option(
            "--fail-on-revise",
            help="Exit with code 4 if the verdict is REVISE or REDESIGN.",
        ),
    ] = False,
    author_model: Annotated[
        str,
        typer.Option(
            "--author-model",
            help="The model that wrote the artifact; its family's favourable votes don't count.",
        ),
    ] = "",
    verify: Annotated[
        str,
        typer.Option(
            "--verify",
            help="A previous session ID, report.json or session directory; "
            "reviewers judge whether each unresolved finding is fixed.",
        ),
    ] = "",
    verify_all: Annotated[
        bool, typer.Option("--verify-all", help="With --verify: also carry single findings and minors.")
    ] = False,
    verify_only: Annotated[
        bool, typer.Option("--verify-only", help="With --verify: assess the items only, no new findings.")
    ] = False,
    max_items: Annotated[
        int, typer.Option("--max-items", min=1, help="Cap on --verify items (default 60).")
    ] = 60,
    design_map: Annotated[
        bool,
        typer.Option(
            "--map/--no-map",
            help="Ask for design questions and report the disagreement map (default: on).",
        ),
    ] = True,
    attention: Annotated[
        int,
        typer.Option("--attention", min=1, max=50, help="Items shown in the attention list (default 5)."),
    ] = 5,
    declined: Annotated[
        str,
        typer.Option(
            "--declined",
            help="With --verify: JSON file of work items the coding agent declined, [{\"id\": \"F3\", \"reason\": \"...\"}]; "
            "they go to the human, never back to the agent.",
        ),
    ] = "",
) -> None:
    """Review an artifact with a blind panel from 2+ model families and archive the session."""
    ws = workspace.expanduser().resolve()
    cfg = BigstuffConfig.load(ws)
    _warn_ignored_workspace_keys(cfg)
    try:
        items_setup = build_items_setup(
            ws,
            verify=verify,
            verify_all=verify_all,
            verify_only=verify_only,
            max_items=max_items,
            declined=load_declined(ws, declined) if declined else None,
        )
    except ItemsError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(2) from exc

    stdin_text = ""
    if stdin:
        stdin_text = sys.stdin.read()

    try:
        artifact = resolve_input_artifact(
            ws=ws,
            paths=paths or None,
            artifact_text=stdin_text,
            title=title,
            save_snapshot=save_snapshot,
        )
    except (ArtifactLoadError, ValueError) as exc:
        err_console.print(f"[bold red]Artifact Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(2) from exc

    requested_list = [x.strip() for x in backends.split(",") if x.strip()] if backends.strip() else None

    _review_convergence(
        ws=ws,
        cfg=cfg,
        artifact=artifact,
        requested=requested_list,
        context=context,
        author_model=author_model,
        as_json=as_json,
        lean=lean,
        output=output,
        fail_on_no_consensus=fail_on_no_consensus,
        fail_on_revise=fail_on_revise,
        items_setup=items_setup,
        design_map=design_map,
        attention=AttentionConfig(budget=attention, stakes_paths=cfg.stakes.effective_paths()),
    )


def _review_convergence(
    *,
    ws: Path,
    cfg: BigstuffConfig,
    artifact,
    requested: list[str] | None,
    context: str,
    author_model: str,
    as_json: bool,
    output: Path | None,
    fail_on_no_consensus: bool,
    lean: bool = False,
    fail_on_revise: bool,
    items_setup: ItemsSetup | None = None,
    design_map: bool = True,
    attention: AttentionConfig | None = None,
) -> None:
    async def _run():
        notes: list[str] = []
        active = await select_active_backends(requested, cfg, notes)
        for note in notes:
            err_console.print(f"Warning: {note}", style="bold yellow", markup=False, highlight=False)
        engine = ConvergenceEngine(
            workspace_dir=ws,
            backends=active,
            consensus_config=cfg.consensus,
            family_map=cfg.families,
            author_model=author_model,
            items=items_setup,
            design_map=design_map,
                attention=attention or AttentionConfig(stakes_paths=cfg.stakes.effective_paths()),
        )
        errors = engine.preflight_errors()
        if errors:
            raise PreflightError("; ".join(errors))
        err_console.print(
            f"[bold cyan]Bigstuff[/bold cyan] reviewing [bold]{artifact.metadata.title}[/bold] "
            f"with {len(active)} reviewer(s): " + ", ".join(
                reviewer_id_for(b.name, b.model_hint, getattr(b, "provider", "")) for b in active
            ),
        )
        return await engine.run_session(
            artifact,
            user_context=context,
            on_progress=lambda msg: err_console.print(f"  [dim]{escape(msg)}[/dim]"),
        )

    try:
        report = asyncio.run(_run())
    except PreflightError as exc:
        err_console.print(f"[bold red]Panel not ready:[/bold red] {escape(str(exc))}")
        raise typer.Exit(2) from exc
    except SessionAbortedError as exc:
        err_console.print(f"[bold red]Session Failed:[/bold red] {escape(str(exc))}")
        err_console.print(f"[dim]Failed attempts and raw output are in:[/dim] {exc.session_dir}")
        raise typer.Exit(5) from exc
    except Exception as exc:
        err_console.print(f"[bold red]Execution Error:[/bold red] {escape(str(exc))}")
        raise typer.Exit(2) from exc

    if as_json:
        rendered = json.dumps(report, indent=2)
    else:
        rendered = render_lean_markdown(report) if lean else render_report_markdown(report)
    if output is not None:
        out_path = output.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered.rstrip() + "\n", encoding="utf-8")
    sys.stdout.write(rendered.rstrip() + "\n")
    err_console.print(f"[dim]Archived the session to:[/dim] {report['session_dir']}")
    for warning in report["warnings"]:
        err_console.print(f"Warning: {warning}", style="bold yellow", markup=False, highlight=False)
    # Exit-code precedence: 5 (aborted) > 2 (error) > 3 (no consensus) > 4 (verdict).
    if fail_on_no_consensus and report["outcome"] != "consensus":
        raise typer.Exit(3)
    if fail_on_revise and report["verdict"] in ("REVISE", "REDESIGN"):
        raise typer.Exit(4)


@app.command("doctor")
def doctor_cmd(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("."),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Check installation and readiness of the claude, codex and agy (antigravity) CLIs."""
    ws = workspace.expanduser().resolve()
    cfg = BigstuffConfig.load(ws)
    _warn_ignored_workspace_keys(cfg)

    async def _probe():
        results = []
        for name in SUPPORTED_CLI_BACKENDS:
            b = build_cli_backend(name, cfg.backends.get(name))
            results.append(await b.check_health())
        return results

    statuses = asyncio.run(_probe())
    listed = runtime_models(cfg) if any(h.available for h in statuses if h.name == "antigravity") else {}
    sources = BigstuffConfig.describe_sources(ws)
    models: dict[str, tuple[str, str]] = {}
    for h in statuses:
        override = cfg.backends.get(h.name)
        models[h.name] = model_status(h.name, override.model if override else "")
    model_warnings = cfg.notes + [models[h.name][1] for h in statuses if h.available and models[h.name][1]]
    convergence = convergence_readiness(cfg, [h.name for h in statuses if h.available])
    if as_json:
        payload = {
            "config_sources": sources,
            "default_reviewers": cfg.default_reviewer_specs,
            "backends": [
                {
                    "name": h.name,
                    "available": h.available,
                    "binary_path": h.binary_path,
                    "version_hint": h.version_hint,
                    "detail": h.detail,
                    "configured_model": models[h.name][0],
                    "reports_model": h.name in RUNTIMES_REPORTING_MODEL,
                }
                for h in statuses
            ],
            "providers": provider_statuses(cfg),
            "runtime_models": listed,
            "warnings": model_warnings,
            "convergence_ready": not convergence,
            "convergence_warnings": convergence,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return

    g_badge = "[green]loaded[/green]" if sources["global_exists"] else "[dim]not created[/dim]"
    w_badge = "[yellow]override loaded[/yellow]" if sources["workspace_exists"] else "[dim]none[/dim]"
    out_console.print(f"[bold]Global Config:[/bold]    {sources['global_config_path']} ({g_badge})")
    out_console.print(f"[bold]Workspace Config:[/bold] {sources['workspace_config_path']} ({w_badge})")
    if sources["active_env_vars"]:
        out_console.print(f"[bold]Env Overrides:[/bold]    {', '.join(sources['active_env_vars'])}")
    out_console.print("")

    if cfg.default_reviewer_specs:
        out_console.print(
            f"[bold]Default Reviewers:[/bold] {', '.join(cfg.default_reviewer_specs)}",
            highlight=False,
        )
        out_console.print("")

    table = Table(title=f"Bigstuff Runtime Health ({ws})")
    table.add_column("Runtime", style="bold")
    table.add_column("Status")
    table.add_column("Model")
    table.add_column("Binary Path")
    table.add_column("Version")
    table.add_column("Notes")

    for h in statuses:
        badge = "[green]READY[/green]" if h.available else "[red]MISSING[/red]"
        table.add_row(
            h.name, badge, models[h.name][0], h.binary_path or "-", h.version_hint or "-", h.detail
        )

    out_console.print(table)

    ptable = Table(title="Vendor endpoints for the claude CLI (reviewer claude@<provider>)")
    ptable.add_column("Provider", style="bold")
    ptable.add_column("Key")
    ptable.add_column("Default model")
    ptable.add_column("Family")
    ptable.add_column("Tested")
    for p in provider_statuses(cfg):
        key = f"[green]{p['key_env']}[/green]" if p["key_set"] else f"[dim]{p['key_env']} not set[/dim]"
        ptable.add_row(
            p["name"], key, p["default_model"], p["family"], "yes" if p["tested"] else "[yellow]untested[/yellow]"
        )
    out_console.print(ptable)

    for runtime, listing in listed.items():
        models = listing["models"]
        alias = "agy" if runtime == "antigravity" else runtime
        out_console.print(
            f"\n[bold]{runtime} models[/bold] (use -b {alias}:<id>, or set a default with "
            + escape(f"[backends.{runtime}] model") + " in the global config):"
        )
        by_family: dict[str, list[str]] = {}
        for m in models:
            by_family.setdefault(m["family"], []).append(m["id"])
        for family, ids in sorted(by_family.items()):
            out_console.print(f"  {family}: {', '.join(ids)}", highlight=False)
        if listing["note"]:
            out_console.print(f"  {listing['note']}", style="yellow", markup=False, highlight=False)
    for warning in model_warnings + convergence:
        out_console.print(f"Warning: {warning}", style="bold yellow", markup=False, highlight=False)


@sessions_app.command("list")
def sessions_list_cmd(
    limit: Annotated[int, typer.Option("--limit", "-n")] = 25,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("."),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List preserved review sessions in `.bigstuff/sessions/`."""
    archive = SessionArchive(workspace.expanduser().resolve())
    items = archive.list_sessions(limit=limit)
    if as_json:
        sys.stdout.write(json.dumps(items, indent=2) + "\n")
        return
    if not items:
        out_console.print("[dim]No archived Bigstuff sessions found.[/dim]")
        return

    table = Table(title="Archived Bigstuff Sessions")
    table.add_column("Session ID", style="cyan")
    table.add_column("Artifact")
    table.add_column("Outcome")
    table.add_column("Verdict", style="bold")
    table.add_column("Rounds", justify="right")
    table.add_column("Work / Attention", justify="right")
    table.add_column("Models")

    for s in items:
        table.add_row(
            s["session_id"],
            s["artifact_title"],
            s["status"],
            s["verdict"],
            str(s["rounds_completed"]),
            f"{s['work']} / {s['attention']}",
            "(hidden until finished)" if s.get("models_hidden") else ", ".join(s["models"]),
        )
    out_console.print(table)


@sessions_app.command("show")
def sessions_show_cmd(
    session_id: Annotated[str, typer.Argument(help="Session ID to inspect.")],
    round_num: Annotated[
        Optional[int],
        typer.Option("--round", "-r", help="Show a round's state (state.json)."),
    ] = None,
    family: Annotated[
        Optional[str],
        typer.Option(
            "--family",
            "-f",
            help="Show one model family's whole review (e.g. google): where it stood alone, its verdict, "
            "findings, stances and answers, and which of its votes counted.",
        ),
    ] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("."),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show a session's de-anonymized report, one round's state, or one family's view."""
    archive = SessionArchive(workspace.expanduser().resolve())
    sdir = archive.sessions_dir / session_id
    if not sdir.is_dir():
        err_console.print(f"[bold red]Not Found:[/bold red] No session '{session_id}' at {sdir}")
        raise typer.Exit(2)

    if family is not None:
        if round_num is not None:
            err_console.print("[bold red]Error:[/bold red] --family and --round can't be combined.")
            raise typer.Exit(2)
        try:
            view = build_family_view(sdir, family)
        except FamilyViewError as exc:
            err_console.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(2) from None
        sys.stdout.write(json.dumps(view, indent=2) + "\n" if as_json else render_family_markdown(view) + "\n")
        return

    if round_num is not None:
        target = sdir / f"round_{round_num:02d}" / "state.json"
        if not target.is_file():
            err_console.print(f"[bold red]Not Found:[/bold red] Missing {target}")
            raise typer.Exit(2)
        sys.stdout.write(target.read_text(encoding="utf-8"))
        return

    if as_json:
        bundle = archive.load_session_bundle(session_id, include_rounds=True)
        sys.stdout.write(json.dumps(bundle, indent=2) + "\n")
        return

    report_md = sdir / "report.md"
    if not report_md.is_file():
        err_console.print(f"[bold red]Not Found:[/bold red] Missing {report_md}")
        raise typer.Exit(2)
    sys.stdout.write(report_md.read_text(encoding="utf-8"))


@config_app.command("init")
def config_init_cmd(
    local_workspace: Annotated[
        bool,
        typer.Option(
            "--local",
            help="Create a workspace-local `bigstuff.toml` override instead of the global config.",
        ),
    ] = False,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("."),
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite target config file if it already exists."),
    ] = False,
) -> None:
    """Create the global `~/.config/bigstuff/config.toml` (or `--local` workspace override)."""
    target = (
        workspace_config_path(workspace.expanduser().resolve())
        if local_workspace
        else global_config_path()
    )
    if target.exists() and not force:
        err_console.print(
            f"[bold yellow]Already exists:[/bold yellow] {target} (pass `--force` to overwrite)."
        )
        raise typer.Exit(2)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(STARTER_CONFIG_TOML, encoding="utf-8")
    out_console.print(f"[green]Created Bigstuff config at:[/green] {target}")


@config_app.command("show")
def config_show_cmd(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("."),
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show active configuration layers and the final merged Bigstuff settings."""
    ws = workspace.expanduser().resolve()
    sources = BigstuffConfig.describe_sources(ws)
    cfg = BigstuffConfig.load(ws)
    payload = {
        "sources": sources,
        "effective_config": cfg.model_dump(mode="json"),
    }
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    if not as_json:
        err_console.print(
            "[dim]Precedence: built-in defaults < global config.toml < workspace bigstuff.toml < BIGSTUFF_* env vars < CLI flags[/dim]"
        )


@app.command("mcp")
def mcp_cmd() -> None:
    """Start the Bigstuff MCP server over stdio."""
    run_mcp_server()


if __name__ == "__main__":
    app()
