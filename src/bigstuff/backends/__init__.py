"""Backend registry mapping backend names ('claude', 'codex', 'antigravity') to implementations."""

from __future__ import annotations

from bigstuff.backends.antigravity import AntigravityCliBackend
from bigstuff.backends.base import (
    BackendExecutionError,
    BackendHealth,
    BackendTurnRequest,
    BackendTurnResponse,
    ReviewerBackend,
)
from bigstuff.backends.claude import ClaudeCliBackend
from bigstuff.backends.codex import CodexCliBackend
from bigstuff.backends.mock import MockReviewerBackend
import os
from typing import NamedTuple

from bigstuff.config import (
    KNOWN_RUNTIMES,
    PROVIDER_RUNTIMES,
    REMOVED_RUNTIMES,
    RUNTIME_ALIASES,
    BackendOverrideConfig,
    ProviderConfig,
    BigstuffConfig,
    canonical_runtime,
    split_runtime_provider,
    validate_model_name,
)

SUPPORTED_CLI_BACKENDS = KNOWN_RUNTIMES
# Accepted on the command line and in config lists; resolved before config lookup.
BACKEND_ALIASES = RUNTIME_ALIASES


class ReviewerSpec(NamedTuple):
    runtime: str
    model: str
    provider: str = ""


def parse_reviewer_spec(spec: str) -> ReviewerSpec:
    """`runtime[@provider][:model]` -> (canonical runtime, model, provider). The runtime and the
    provider are lowercased; the model keeps its case. Whether the provider exists is checked
    by `resolve_provider`."""
    head, sep, model = spec.strip().partition(":")
    runtime, provider = split_runtime_provider(head)
    model = model.strip()
    if not runtime:
        raise ValueError(f"Reviewer {spec!r} has no runtime (expected e.g. 'claude' or 'claude:opus').")
    if runtime in REMOVED_RUNTIMES:
        raise ValueError(f"Reviewer {spec!r}: {REMOVED_RUNTIMES[runtime]}.")
    if "@" in head:
        if runtime not in PROVIDER_RUNTIMES:
            raise ValueError(
                f"Reviewer {spec!r}: only {', '.join(PROVIDER_RUNTIMES)} runs against a vendor endpoint "
                "(e.g. claude@deepseek)."
            )
        if not provider:
            raise ValueError(f"Reviewer {spec!r} has an empty provider after '@'.")
    if sep and not model:
        raise ValueError(f"Reviewer {spec!r} has an empty model after ':'.")
    if model:
        validate_model_name(model)
    return ReviewerSpec(runtime, model, provider)


def resolve_provider(name: str, config: BigstuffConfig) -> ProviderConfig:
    provider = config.providers.get(name)
    if provider is None:
        known = ", ".join(sorted(config.providers)) or "none"
        raise ValueError(f"Unknown provider {name!r} (known: {known}; add one under [providers.{name}] in the global config).")
    return provider


def provider_key(name: str, provider: ProviderConfig) -> str:
    """The provider's key from its environment variable; the error names the variable, never a key."""
    key = os.environ.get(provider.key_env, "").strip()
    if not key:
        raise ValueError(f"Provider {name!r} needs its API key in the environment variable {provider.key_env}.")
    return key


def build_cli_backend(
    name: str,
    override: BackendOverrideConfig | None = None,
    *,
    model: str | None = None,
    provider: str = "",
    provider_config: ProviderConfig | None = None,
    provider_api_key: str = "",
) -> ReviewerBackend:
    """Build one reviewer. `model` (from the request) beats the runtime's configured model.

    A provider seat (claude@deepseek) takes its model from the request or the provider's
    `default_model`, never from `[backends.claude] model`, and ignores `[backends.claude]
    extra_args`: they could send an Anthropic model name to the vendor or load settings."""
    cfg = override or BackendOverrideConfig()
    key = canonical_runtime(name)
    if provider:
        if key not in PROVIDER_RUNTIMES or provider_config is None or not provider_api_key:
            raise ValueError(f"Reviewer {key}@{provider} needs a known provider and its API key.")
        chosen = validate_model_name(model or provider_config.default_model)
        return ClaudeCliBackend(
            binary=cfg.binary,
            model=chosen,
            provider=provider,
            provider_config=provider_config,
            provider_api_key=provider_api_key,
        )
    chosen = model or cfg.model
    if chosen:
        validate_model_name(chosen)  # every source of a model name passes here before any CLI runs
    cfg = cfg.model_copy(update={"model": chosen or None})
    if key == "claude":
        return ClaudeCliBackend(
            binary=cfg.binary,
            model=cfg.model,
            extra_args=cfg.extra_args,
        )
    if key == "codex":
        return CodexCliBackend(
            binary=cfg.binary,
            model=cfg.model,
            extra_args=cfg.extra_args,
        )
    if key == "antigravity":
        return AntigravityCliBackend(
            binary=cfg.binary,
            model=cfg.model,
            extra_args=cfg.extra_args,
        )
    raise ValueError(
        f"Unknown reviewer backend '{name}'. Supported CLI backends: {', '.join(SUPPORTED_CLI_BACKENDS)}"
    )


def resolve_reviewers(
    names: list[str] | None,
    config: BigstuffConfig,
) -> tuple[list[ReviewerBackend], list[str]]:
    """Reviewers from an explicit request, else the configured defaults -> (backends, warnings).

    Duplicates are compared after aliases and configured models are resolved. In an explicit
    request a duplicate is an error; in a default list it is dropped with a warning.
    """
    explicit = bool(names)
    specs = list(names) if names else config.default_reviewer_specs
    seen: set[tuple[str, str, str]] = set()
    built: list[ReviewerBackend] = []
    warnings: list[str] = config.notes
    for spec in specs:
        if not spec.strip():
            continue
        runtime, model, provider = parse_reviewer_spec(spec)
        override = config.backends.get(runtime)
        pcfg = resolve_provider(provider, config) if provider else None
        if pcfg is not None:
            effective = model or pcfg.default_model
        else:
            effective = model or (override.model if override and override.model else "")
        key = (runtime, provider, effective)
        head = f"{runtime}@{provider}" if provider else runtime
        label = f"{head}:{effective}" if effective else head
        if key in seen:
            if explicit:
                raise ValueError(f"Reviewer {label} is listed twice (after resolving aliases and configured models).")
            warnings.append(f"Default reviewer {label} is listed twice; using it once.")
            continue
        seen.add(key)
        if pcfg is not None:
            built.append(
                build_cli_backend(
                    runtime, override, model=effective, provider=provider, provider_config=pcfg,
                    provider_api_key=provider_key(provider, pcfg),
                )
            )
        else:
            built.append(build_cli_backend(runtime, override, model=effective or None))
    if not built:
        raise ValueError("At least one reviewer backend must be specified.")
    return built, warnings


# Runtimes whose output names the model that ran: claude's `modelUsage` (claude_reported_model)
# and codex's startup banner (parse_codex_banner).
RUNTIMES_REPORTING_MODEL = frozenset({"claude", "codex"})


def model_status(runtime: str, configured_model: str) -> tuple[str, str]:
    """For `doctor`: (the runtime's configured model or 'default model', a warning or '')."""
    if configured_model:
        return configured_model, ""
    if runtime in RUNTIMES_REPORTING_MODEL:
        return "default model", ""
    return "default model", (
        f"{runtime} does not report which model it ran and none is configured; its reviews "
        f"will be labelled 'default model ({runtime})', and convergence refuses it. Use "
        f"-b {runtime}:<model> (doctor lists the models), or set a default with "
        f"[backends.{runtime}] model in the global config."
    )


def resolve_requested_backends(
    names: list[str] | None,
    config: BigstuffConfig,
) -> list[ReviewerBackend]:
    return resolve_reviewers(names, config)[0]


__all__ = [
    "RUNTIMES_REPORTING_MODEL",
    "model_status",
    "AntigravityCliBackend",
    "BackendExecutionError",
    "BackendHealth",
    "BackendTurnRequest",
    "BackendTurnResponse",
    "ClaudeCliBackend",
    "CodexCliBackend",
    "MockReviewerBackend",
    "ReviewerBackend",
    "ReviewerSpec",
    "provider_key",
    "resolve_provider",
    "SUPPORTED_CLI_BACKENDS",
    "build_cli_backend",
    "canonical_runtime",
    "parse_reviewer_spec",
    "resolve_reviewers",
    "resolve_requested_backends",
]
