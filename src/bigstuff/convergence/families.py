"""Model families: which vendor's model answered a turn, and how sure we are of it."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

UNKNOWN = "unknown"
# presumed: nothing reported or requested; the runtime's home family (claude, codex) is assumed.
# endpoint-declared: a provider seat (claude@deepseek). Its endpoint echoes the requested name
# (probed 2026-12-23), so the model is the one Bigstuff asked for and the endpoint is trusted.
ModelSource = Literal["runtime-reported", "cli-declared", "endpoint-declared", "requested", "presumed", "none"]

# Higher is stronger. A turn whose source is weaker than its seat's round-1 source is
# `attribution_degraded`.
SOURCE_STRENGTH: dict[str, int] = {
    "runtime-reported": 3,
    "cli-declared": 2,
    "endpoint-declared": 1,
    "requested": 1,
    "presumed": 0,
    "none": 0,
}

# How each runtime's reported model is obtained (probed 2026-12-22): claude prints it in
# `modelUsage`; codex in its stderr banner, client-side. Antigravity reports nothing.
RUNTIME_REPORT_SOURCE: dict[str, ModelSource] = {
    "claude": "runtime-reported",
    "codex": "cli-declared",
}

# Pre-flight only: the family a runtime runs when no model is requested. Its turns report the
# model they ran, so the real family is still checked per turn. Antigravity also serves Claude
# models (`agy models`), so it has no presumed family and needs an explicit model.
RUNTIME_HOME_FAMILY: dict[str, str] = {"claude": "anthropic", "codex": "openai"}

_VENDOR_PREFIXES = {"anthropic/": "anthropic", "openai/": "openai", "google/": "google"}
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^claude"), "anthropic"),
    (re.compile(r"^(opus|sonnet|haiku)\b"), "anthropic"),
    (re.compile(r"^gpt-"), "openai"),
    (re.compile(r"^o\d($|[-.])"), "openai"),
    (re.compile(r"^codex-"), "openai"),
    (re.compile(r"^gemini"), "google"),
    # Vendors reached through the claude CLI and their Anthropic-compatible endpoints.
    (re.compile(r"^deepseek"), "deepseek"),
    (re.compile(r"^glm"), "zhipu"),
    (re.compile(r"^kimi"), "moonshot"),
    (re.compile(r"^minimax"), "minimax"),
    (re.compile(r"^qwen"), "alibaba"),
)


def family_of(model: str, extra: Mapping[str, str] | None = None) -> str:
    """The family of a model name, or `unknown`.

    Order: a vendor prefix (`openai/...`), then `extra` (global config only: lowercase model
    prefix -> family, longest prefix first), then the built-in patterns.
    """
    name = model.strip().lower()
    if not name:
        return UNKNOWN
    for prefix, family in _VENDOR_PREFIXES.items():
        if name.startswith(prefix):
            return family
    mapping = [(k.strip().lower(), v.strip().lower()) for k, v in (extra or {}).items()]
    for prefix, family in sorted(((k, v) for k, v in mapping if k and v), key=lambda kv: len(kv[0]), reverse=True):
        if name.startswith(prefix):
            return family
    for pattern, family in _PATTERNS:
        if pattern.search(name):
            return family
    return UNKNOWN


@dataclass(frozen=True)
class TurnAttribution:
    """Which model one accepted turn ran, from the turn's own response."""

    requested_model: str
    reported_model: str
    effective_model: str
    model_source: ModelSource
    family: str
    schema_enforced: bool


def attribute_turn(
    *,
    runtime: str,
    requested_model: str,
    reported_model: str,
    schema_enforced: bool,
    extra: Mapping[str, str] | None = None,
    provider: str = "",
) -> TurnAttribution:
    """The effective model is the reported one, else the requested one.

    A provider seat is always attributed to its requested model (`endpoint-declared`): what its
    runtime reports is only an echo of the request, and it never falls back to the runtime's
    home family."""
    if provider:
        return TurnAttribution(
            requested_model=requested_model,
            reported_model=reported_model,
            effective_model=requested_model,
            model_source="endpoint-declared",
            family=family_of(requested_model, extra),
            schema_enforced=schema_enforced,
        )
    if reported_model:
        source: ModelSource = RUNTIME_REPORT_SOURCE.get(runtime, "runtime-reported")
        effective = reported_model
    elif requested_model:
        source, effective = "requested", requested_model
    else:
        source, effective = "none", ""
    family = family_of(effective, extra)
    if source == "none" and runtime in RUNTIME_HOME_FAMILY:
        # Pre-flight accepted this seat on its runtime's home family; keep that rather than let a
        # missing banner turn a paid round 1 into an abort. Reported as attribution_degraded.
        source, family = "presumed", RUNTIME_HOME_FAMILY[runtime]
    return TurnAttribution(
        requested_model=requested_model,
        reported_model=reported_model,
        effective_model=effective,
        model_source=source,
        family=family,
        schema_enforced=schema_enforced,
    )


def preflight_family(
    runtime: str, requested_model: str, extra: Mapping[str, str] | None = None, provider: str = ""
) -> str:
    """The family a seat is expected to have before any turn runs. A provider seat has no
    presumed family: only its model's."""
    if requested_model or provider:
        return family_of(requested_model, extra)
    return RUNTIME_HOME_FAMILY.get(runtime, UNKNOWN)


# Two families run in reduced mode (no neutral confirmer, a stricter agent queue); three or
# more run the full protocol.
MIN_FAMILIES = 2


def preflight_errors(
    seats: Sequence[tuple[str, str] | tuple[str, str, str]], extra: Mapping[str, str] | None = None
) -> list[str]:
    """Reasons a panel of (runtime, requested_model[, provider]) seats can't run the convergence
    protocol."""
    errors: list[str] = []
    norm = [(seat[0], seat[1], seat[2] if len(seat) > 2 else "") for seat in seats]
    for runtime, model, provider in norm:
        if runtime == "antigravity" and not model:
            errors.append(
                "antigravity reports no model and serves several families; name one "
                "(e.g. -b antigravity:<model>; `bigstuff doctor` lists them), or set a default "
                "with [backends.antigravity] model in the global config."
            )
        if provider and family_of(model, extra) == UNKNOWN:
            errors.append(
                f"{runtime}@{provider}:{model} maps to no known model family; add its prefix to "
                "[families] in the global config."
            )
    families = {preflight_family(r, m, extra, p) for r, m, p in norm} - {UNKNOWN}
    if len(families) < MIN_FAMILIES:
        errors.append(
            f"convergence needs reviewers from at least {MIN_FAMILIES} known model families; this panel has "
            f"{len(families)} ({', '.join(sorted(families)) or 'none'}). Add a reviewer from another "
            "family (claude, codex, agy:<gemini model> and claude@deepseek are four)."
        )
    return errors
