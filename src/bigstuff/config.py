"""Layered configuration for Bigstuff (Global config -> Workspace override -> Env vars)."""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr, field_validator

# Keys a repository-local `bigstuff.toml` may set. Anything that controls which program
# runs or which flags it receives (`binary`, `extra_args`) is only honoured from the user's
# global config or environment, because a cloned repository is not trusted input.
# Repo stakes globs are untrusted: bounded in number and length (matching is polynomial anyway).
MAX_REPO_STAKES_PATHS = 50
MAX_REPO_STAKES_CHARS = 200
_WORKSPACE_ALLOWED_TOP_LEVEL = {"default_backends", "default_reviewers", "consensus", "backends", "stakes"}
# A repository may only ADD stakes globs (`[stakes] paths`); it can't remove the protected ones,
# because a cloned repository is not trusted input.
_WORKSPACE_ALLOWED_STAKES_KEYS = {"paths"}
_MODEL_RE = re.compile(r"[A-Za-z0-9._:/@-]{1,100}")  # used with fullmatch: no trailing newline


def validate_model_name(model: str) -> str:
    """A model name is passed to a CLI as `--model <name>`: it must not be able to act as an option."""
    if not isinstance(model, str) or not _MODEL_RE.fullmatch(model) or model.startswith("-"):
        raise ValueError(
            f"Invalid model name {model!r}: use 1-100 characters from A-Z a-z 0-9 . _ : / @ -, "
            "not starting with '-'."
        )
    return model


def is_model_name(name: object) -> bool:
    try:
        validate_model_name(name)  # type: ignore[arg-type]
    except ValueError:
        return False
    return True


_WORKSPACE_ALLOWED_BACKEND_KEYS = {"model"}

STARTER_CONFIG_TOML = """\
# Bigstuff Global Configuration (~/.config/bigstuff/config.toml)
# Any workspace-local `bigstuff.toml` deep-merges on top of these defaults
# for project-specific or exotic overrides.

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

# Vendor endpoints for the claude CLI (reviewer `claude@<provider>[:model]`). Built in:
# deepseek (tested), zhipu, moonshot, minimax, alibaba (untested). Each key comes from its
# environment variable (e.g. DEEPSEEK_API_KEY). Add or override one here, never in a repo:
# [providers.deepseek]
# default_model = "deepseek-v4-pro"
# turn_timeout_seconds = 900
"""


def global_config_path() -> Path:
    """Resolve user-global config file path ($BIGSTUFF_CONFIG or $XDG_CONFIG_HOME/bigstuff/config.toml)."""
    explicit = os.environ.get("BIGSTUFF_CONFIG", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return (base / "bigstuff" / "config.toml").resolve()


def workspace_config_path(workspace_dir: Path) -> Path:
    """Resolve optional per-workspace override file path (<workspace>/bigstuff.toml)."""
    return (workspace_dir.expanduser().resolve() / "bigstuff.toml").resolve()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` dict onto `base` without mutating inputs."""
    merged = dict(base)
    for key, val in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(val, dict):
            merged[key] = _deep_merge(existing, val)
        else:
            merged[key] = val
    return merged


KNOWN_RUNTIMES = ("claude", "codex", "antigravity")
RUNTIME_ALIASES = {"agy": "antigravity"}
# Runtimes Bigstuff no longer drives -> why, and what to use instead.
REMOVED_RUNTIMES = {
    "gemini": (
        "the gemini runtime was removed: Gemini CLI no longer serves personal accounts. "
        "Gemini models run through antigravity (e.g. agy:<model>)"
    ),
}


def canonical_runtime(name: str) -> str:
    """Lowercase a runtime name and resolve aliases (`agy` -> `antigravity`)."""
    key = name.strip().lower()
    return RUNTIME_ALIASES.get(key, key)


def _runtime_of(spec: Any) -> str:
    return split_runtime_provider(spec.partition(":")[0])[0] if isinstance(spec, str) else ""


def _drop_removed_runtimes(raw: dict[str, Any], source: str, notes: list[str]) -> dict[str, Any]:
    """Drop removed runtimes from a config layer's reviewer lists and `[backends]` tables, with a
    note each, so a config written before a removal keeps loading."""
    raw = dict(raw)
    for key in ("default_reviewers", "default_backends"):
        val = raw.get(key)
        if not isinstance(val, list):
            continue
        kept = [s for s in val if _runtime_of(s) not in REMOVED_RUNTIMES]
        for s in val:
            if _runtime_of(s) in REMOVED_RUNTIMES:
                notes.append(f"{source}: {key} entry {s!r} ignored; {REMOVED_RUNTIMES[_runtime_of(s)]}.")
        if kept or not val:
            raw[key] = kept
        else:  # nothing left: fall through to the next layer or the built-in default
            del raw[key]
    backends = raw.get("backends")
    if isinstance(backends, dict):
        for name in [n for n in backends if canonical_runtime(n) in REMOVED_RUNTIMES]:
            notes.append(f"{source}: [backends.{name}] ignored; {REMOVED_RUNTIMES[canonical_runtime(name)]}.")
        raw["backends"] = {n: v for n, v in backends.items() if canonical_runtime(n) not in REMOVED_RUNTIMES}
    return raw


_PROVIDER_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
# Only the claude CLI talks to an Anthropic-compatible vendor endpoint.
PROVIDER_RUNTIMES = ("claude",)


def split_runtime_provider(head: str) -> tuple[str, str]:
    """`claude@deepseek` -> ('claude', 'deepseek'); `claude` -> ('claude', ''). Lowercased."""
    runtime, _, provider = head.strip().partition("@")
    return canonical_runtime(runtime), provider.strip().lower()


def _valid_spec(spec: str) -> bool:
    """A `runtime[@provider][:model]` entry naming a known runtime and a valid model. Whether the
    provider exists is checked when reviewers are resolved, against the loaded providers."""
    if not isinstance(spec, str):
        return False
    head, sep, model = spec.strip().partition(":")
    runtime, provider = split_runtime_provider(head)
    if runtime not in KNOWN_RUNTIMES or (sep and not model.strip()):
        return False
    if "@" in head and (runtime not in PROVIDER_RUNTIMES or not _PROVIDER_NAME_RE.fullmatch(provider)):
        return False
    try:
        if model.strip():
            validate_model_name(model.strip())
    except ValueError:
        return False
    return True


def _canonical_backend_keys(raw: dict[str, Any]) -> dict[str, Any]:
    """`[backends.agy]` and `[backends.Claude]` mean the canonical runtime. When an alias and the
    canonical name are both present, the canonical table wins key by key."""
    backends = raw.get("backends")
    if not isinstance(backends, dict):
        return raw
    merged: dict[str, Any] = {}
    # Aliases first, so the canonical spelling is applied over them.
    for name in sorted(backends, key=lambda n: canonical_runtime(n) == n.strip()):
        table = backends[name]
        key = canonical_runtime(name)
        if isinstance(table, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **table}
        else:
            merged[key] = table
    return {**raw, "backends": merged}


def _sanitize_workspace_config(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Drop repo-local keys that could change which binary runs or with which flags."""
    clean: dict[str, Any] = {}
    ignored: list[str] = []
    for key, val in raw.items():
        if key not in _WORKSPACE_ALLOWED_TOP_LEVEL:
            ignored.append(key)
            continue
        if key in ("default_reviewers", "default_backends"):
            if not isinstance(val, list) or not all(isinstance(v, str) for v in val):
                ignored.append(f"{key} (must be a list of 'runtime[:model]' strings)")
                continue
            bad = [v for v in val if not _valid_spec(v)]
            if bad:
                ignored.append(f"{key} (invalid entries: {', '.join(map(repr, bad))})")
                continue
            clean[key] = val
            continue
        if key == "stakes":
            if not isinstance(val, dict):
                ignored.append("stakes (must be a table)")
                continue
            for skey in sorted(set(val) - _WORKSPACE_ALLOWED_STAKES_KEYS):
                ignored.append(f"stakes.{skey} (a repository may only add stakes paths)")
            paths = val.get("paths", [])
            if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
                ignored.append("stakes.paths (must be a list of glob strings)")
                continue
            kept = [p.strip() for p in paths if len(p.strip()) <= MAX_REPO_STAKES_CHARS]
            if len(kept) < len(paths):
                ignored.append(f"stakes.paths (entries over {MAX_REPO_STAKES_CHARS} characters)")
            if len(kept) > MAX_REPO_STAKES_PATHS:
                ignored.append(f"stakes.paths (only the first {MAX_REPO_STAKES_PATHS} are kept)")
                kept = kept[:MAX_REPO_STAKES_PATHS]
            clean["stakes"] = {"paths": kept}
            continue
        if key == "backends" and isinstance(val, dict):
            backends: dict[str, Any] = {}
            for bname, bcfg in val.items():
                if not isinstance(bcfg, dict):
                    ignored.append(f"backends.{bname}")
                    continue
                kept = {}
                for bkey, bval in bcfg.items():
                    if bkey == "model" and bval is not None:
                        try:
                            validate_model_name(str(bval))
                        except ValueError:
                            ignored.append(f"backends.{bname}.model (invalid model name)")
                            continue
                    if bkey in _WORKSPACE_ALLOWED_BACKEND_KEYS:
                        kept[bkey] = bval
                    else:
                        ignored.append(f"backends.{bname}.{bkey}")
                if kept:
                    backends[bname] = kept
            clean[key] = backends
        else:
            clean[key] = val
    return clean, ignored


# Settings of the retired debate protocol: ignored, with a note, so old configs still load.
RETIRED_CONSENSUS_KEYS = ("max_rounds", "max_score_spread", "quorum_ratio", "strict_blockers")


class ConsensusConfig(BaseModel):
    """How reviewer turns run. The protocol's rules themselves are fixed."""

    turn_timeout_seconds: int = Field(default=300, ge=10, le=3600)
    turn_retries: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Extra attempts for a reviewer turn that fails, times out, or returns an invalid ballot.",
    )
    random_seed: int | None = Field(
        default=None,
        description="Optional seed for deterministic slot anonymization in tests.",
    )


class StakesConfig(BaseModel):
    """High-stakes paths for the attention list.

    `paths` comes from the global config only; a repository's bigstuff.toml adds globs through
    `repo_paths` and can never remove these. `bigstuff.toml` itself always counts."""

    paths: list[str] = Field(default_factory=list, description="Protected globs, e.g. 'docs/architecture/**'")
    repo_paths: list[str] = Field(default_factory=list, description="Globs added by the repository's bigstuff.toml")

    def effective_paths(self) -> tuple[str, ...]:
        out = [*self.paths, *self.repo_paths]
        return tuple(dict.fromkeys(p.strip() for p in out if p.strip()))


class BackendOverrideConfig(BaseModel):
    """Optional per-backend CLI overrides loaded from global/workspace TOML or env vars."""

    binary: str | None = None
    model: str | None = None
    extra_args: list[str] = Field(default_factory=list)

    @field_validator("model")
    @classmethod
    def _valid_model(cls, v: str | None) -> str | None:
        return validate_model_name(v) if v else v


class ProviderConfig(BaseModel):
    """An Anthropic-compatible vendor endpoint the claude CLI can run against.

    Global config only: a repository's bigstuff.toml can't set `providers`, because a repo that
    could set `base_url` could send the user's key and the reviewed code to its own server."""

    base_url: str
    key_env: str  # the environment variable holding the key; the key itself is never in config
    default_model: str
    small_model: str = ""  # ANTHROPIC_DEFAULT_HAIKU_MODEL; empty: default_model
    turn_timeout_seconds: int | None = Field(default=None, ge=10, le=3600)
    tested: bool = False  # a live turn ran against it (built-ins only; configured entries: False)

    @field_validator("base_url")
    @classmethod
    def _https(cls, v: str) -> str:
        v = v.strip()
        if not re.fullmatch(r"https://[^\s/]+(/[^\s]*)?", v):
            raise ValueError(f"base_url must be an https:// URL, got {v!r}")
        return v.rstrip("/")

    @field_validator("key_env")
    @classmethod
    def _env_name(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,99}", v.strip()):
            raise ValueError(f"key_env must be an environment variable name, got {v!r}")
        return v.strip()

    @field_validator("default_model", "small_model")
    @classmethod
    def _model(cls, v: str) -> str:
        return validate_model_name(v.strip()) if v.strip() else ""

    @property
    def haiku_model(self) -> str:
        return self.small_model or self.default_model


# Vendors that document their Anthropic-compatible endpoint for the claude CLI. Only `deepseek`
# has been tested (live turns, 2026-12-22/23); the rest are assumed to work. Default models come
# from each vendor's Claude Code guide (fetched 2026-12-23), without the CLI's `[1m]` suffix.
BUILTIN_PROVIDERS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/anthropic",
        "key_env": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-v4-pro",
        "small_model": "deepseek-flash",
        "turn_timeout_seconds": 900,
        "tested": True,
    },
    "zhipu": {
        "base_url": "https://api.z.ai/api/anthropic",
        "key_env": "ZAI_API_KEY",
        "default_model": "glm-5.4",
        "small_model": "glm-5.3-flash",
        "turn_timeout_seconds": 900,
    },
    "moonshot": {
        "base_url": "https://api.moonshot.ai/anthropic",
        "key_env": "MOONSHOT_API_KEY",
        "default_model": "kimi-k3",
        "turn_timeout_seconds": 900,
    },
    "minimax": {
        "base_url": "https://api.minimax.io/anthropic",
        "key_env": "MINIMAX_API_KEY",
        "default_model": "MiniMax-M4",
        "turn_timeout_seconds": 900,
    },
    "alibaba": {
        "base_url": "https://dashscope-intl.aliyuncs.com/apps/anthropic",
        "key_env": "DASHSCOPE_API_KEY",
        "default_model": "qwen3.7-max",
        "small_model": "qwen3.6-flash",
        "turn_timeout_seconds": 900,
    },
}


def _merge_providers(global_raw: dict[str, Any]) -> dict[str, Any]:
    """Built-in providers, with the global config's `[providers.<name>]` tables merged key by key.
    An entry the global config touches is no longer the tested built-in."""
    out = {name: dict(entry) for name, entry in BUILTIN_PROVIDERS.items()}
    configured = global_raw.get("providers")
    if not isinstance(configured, dict):
        return out
    for name, table in configured.items():
        key = str(name).strip().lower()
        if not _PROVIDER_NAME_RE.fullmatch(key):
            raise ValueError(f"[providers.{name}]: provider names use a-z 0-9 _ - (at most 40)")
        if not isinstance(table, dict):
            raise ValueError(f"[providers.{name}] must be a table")
        table = {k: v for k, v in table.items() if k != "tested"}
        out[key] = {**out.get(key, {}), **table, "tested": False}
    return out


class BigstuffConfig(BaseModel):
    """Root configuration resolved from Global TOML -> Workspace TOML -> Environment Variables."""

    # Not antigravity: it serves several families, so it can't join a panel without a model.
    default_backends: list[str] = Field(default_factory=lambda: ["claude", "codex"])
    default_reviewers: list[str] = Field(
        default_factory=list,
        description="Reviewers as 'runtime[:model]' (e.g. 'claude:opus'); wins over default_backends.",
    )
    consensus: ConsensusConfig = Field(default_factory=ConsensusConfig)
    backends: dict[str, BackendOverrideConfig] = Field(default_factory=dict)
    # Extra model-name -> family mappings for the convergence protocol. Global config and
    # environment only: a repo's bigstuff.toml must not be able to claim independence.
    families: dict[str, str] = Field(default_factory=dict)
    stakes: StakesConfig = Field(default_factory=StakesConfig)
    # Built-ins plus the global config's [providers] (never the workspace's).
    providers: dict[str, ProviderConfig] = Field(
        default_factory=lambda: {k: ProviderConfig(**v) for k, v in BUILTIN_PROVIDERS.items()}
    )
    _ignored_workspace_keys: list[str] = PrivateAttr(default_factory=list)
    _notes: list[str] = PrivateAttr(default_factory=list)
    _default_specs: list[str] | None = PrivateAttr(default=None)

    @field_validator("default_reviewers", "default_backends")
    @classmethod
    def _valid_reviewers(cls, v: list[str]) -> list[str]:
        bad = [s for s in v if not _valid_spec(s)]
        if bad:
            raise ValueError(f"invalid entries: {', '.join(map(repr, bad))}")
        return v

    @property
    def default_reviewer_specs(self) -> list[str]:
        """The reviewers to use when a request names none (see `load` for precedence)."""
        if self._default_specs is not None:
            return list(self._default_specs)
        return list(self.default_reviewers or self.default_backends)

    @property
    def notes(self) -> list[str]:
        """Config entries that were dropped while loading (e.g. a removed runtime)."""
        return list(self._notes)

    @property
    def ignored_workspace_keys(self) -> list[str]:
        """Repo-local `bigstuff.toml` keys that were refused (binary paths, extra CLI flags)."""
        return list(self._ignored_workspace_keys)

    @classmethod
    def load(
        cls,
        workspace_dir: Path | None = None,
        *,
        global_path: Path | None = None,
    ) -> BigstuffConfig:
        """Load merged configuration:

        1. Built-in defaults
        2. Global user config (`~/.config/bigstuff/config.toml` or `$BIGSTUFF_CONFIG`)
        3. Workspace override (`<workspace_dir>/bigstuff.toml`, if present; may only set
           `default_reviewers`, `default_backends`, `[consensus]` and `backends.<name>.model`)
        4. Environment variables (`BIGSTUFF_<BACKEND>_BIN`, `BIGSTUFF_<BACKEND>_MODEL`,
           `BIGSTUFF_DEFAULT_REVIEWERS`, then `BIGSTUFF_DEFAULT_BACKENDS`)

        Default reviewers: env reviewers > env backends > the highest config layer that sets
        either list (within a layer, `default_reviewers` beats `default_backends`).
        """
        raw: dict[str, Any] = {}
        ignored: list[str] = []
        layers: list[dict[str, Any]] = []  # highest precedence first
        notes: list[str] = []

        gpath = (global_path.expanduser().resolve() if global_path else global_config_path())
        global_raw: dict[str, Any] = {}
        if gpath.is_file():
            with gpath.open("rb") as f:
                global_raw = _drop_removed_runtimes(
                    _canonical_backend_keys(tomllib.load(f)), str(gpath), notes
                )
            raw = _deep_merge(raw, global_raw)

        if workspace_dir is not None:
            wpath = workspace_config_path(workspace_dir)
            if wpath.is_file() and wpath != gpath:
                with wpath.open("rb") as f:
                    workspace_raw, ignored = _sanitize_workspace_config(
                        _drop_removed_runtimes(_canonical_backend_keys(tomllib.load(f)), str(wpath), notes)
                    )
                # Repo stakes globs are additive: kept apart, so a deep merge can't replace the
                # protected global list.
                repo_stakes = workspace_raw.pop("stakes", {}).get("paths", [])
                raw = _deep_merge(raw, workspace_raw)
                if repo_stakes:
                    raw.setdefault("stakes", {})
                    raw["stakes"] = {**raw["stakes"], "repo_paths": repo_stakes}
                layers.append(workspace_raw)
        layers.append(global_raw)

        retired = [k for k in RETIRED_CONSENSUS_KEYS if k in (raw.get("consensus") or {})]
        if retired:
            notes.append(
                f"[consensus] {', '.join(retired)} ignored: they belonged to the retired debate protocol."
            )
            raw["consensus"] = {k: v for k, v in raw["consensus"].items() if k not in RETIRED_CONSENSUS_KEYS}
        if "builtin" in (raw.get("stakes") or {}):
            notes.append("[stakes] builtin ignored: there are no built-in stakes paths any more; list them in paths.")
            raw["stakes"] = {k: v for k, v in raw["stakes"].items() if k != "builtin"}
        # Providers come from the built-ins and the global layer only; the workspace layer never
        # reaches here (`providers` isn't an allowed workspace key).
        raw["providers"] = _merge_providers(global_raw)
        cfg = cls.model_validate(raw)
        cfg._ignored_workspace_keys = ignored
        cfg._notes = notes
        # The highest layer that sets either list wins; within a layer default_reviewers wins.
        for layer in layers:
            if layer.get("default_reviewers"):
                cfg._default_specs = list(layer["default_reviewers"])
                break
            if "default_backends" in layer:
                cfg._default_specs = list(layer["default_backends"])
                break
        cfg._apply_env_overrides()
        return cfg

    def _apply_env_overrides(self) -> None:
        # Backends first, so reviewers (set second) win. Only the runtime part is lowercased,
        # by parse_reviewer_spec later; model names keep their case.
        for var, field in (("BIGSTUFF_DEFAULT_BACKENDS", "default_backends"),
                           ("BIGSTUFF_DEFAULT_REVIEWERS", "default_reviewers")):
            parsed = [x.strip() for x in os.environ.get(var, "").split(",") if x.strip()]
            for s in parsed:
                if _runtime_of(s) in REMOVED_RUNTIMES:
                    self._notes.append(f"{var}: entry {s!r} ignored; {REMOVED_RUNTIMES[_runtime_of(s)]}.")
            parsed = [s for s in parsed if _runtime_of(s) not in REMOVED_RUNTIMES]
            if not parsed:
                continue
            bad = [s for s in parsed if not _valid_spec(s)]
            if bad:
                raise ValueError(f"{var} has invalid entries: {', '.join(map(repr, bad))}")
            setattr(self, field, parsed)
            self._default_specs = parsed

        known_backends = set(KNOWN_RUNTIMES) | set(self.backends.keys())
        for name in sorted(known_backends):
            # An alias's variables (BIGSTUFF_AGY_*) apply unless the canonical one is set.
            prefixes = [name.upper()] + [a.upper() for a, c in RUNTIME_ALIASES.items() if c == name]

            def _env(suffix: str, prefixes: list[str] = prefixes) -> str:
                for prefix in prefixes:
                    value = os.environ.get(f"BIGSTUFF_{prefix}_{suffix}", "").strip()
                    if value:
                        return value
                return ""

            bin_env, model_env = _env("BIN"), _env("MODEL")
            if bin_env or model_env:
                entry = self.backends.setdefault(name, BackendOverrideConfig())
                if bin_env:
                    entry.binary = bin_env
                if model_env:
                    entry.model = validate_model_name(model_env)

    @staticmethod
    def describe_sources(
        workspace_dir: Path | None = None,
        *,
        global_path: Path | None = None,
    ) -> dict[str, Any]:
        """Report which config layers exist and which BIGSTUFF_* env vars are active."""
        gpath = (global_path.expanduser().resolve() if global_path else global_config_path())
        wpath = workspace_config_path(workspace_dir) if workspace_dir is not None else None
        active_env = sorted(
            k
            for k, v in os.environ.items()
            if k.startswith("BIGSTUFF_") and v.strip()
        )
        return {
            "global_config_path": str(gpath),
            "global_exists": gpath.is_file(),
            "workspace_config_path": str(wpath) if wpath else "",
            "workspace_exists": bool(wpath and wpath.is_file() and wpath != gpath),
            "workspace_restricted_keys": "repo-local bigstuff.toml may only set default_backends, default_reviewers, [consensus], backends.<name>.model and add [stakes] paths",
            "active_env_vars": active_env,
        }
