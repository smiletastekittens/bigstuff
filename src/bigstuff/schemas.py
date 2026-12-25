"""Shared models: verdicts and severities, strict JSON Schema for ballots, reviewer identities
and artifact metadata."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Verdict = Literal["APPROVE", "APPROVE_WITH_NITS", "REVISE", "REDESIGN"]
Severity = Literal["blocker", "major", "minor", "nit"]

SEVERITY_RANK: dict[Severity, int] = {
    "blocker": 4,
    "major": 3,
    "minor": 2,
    "nit": 1,
}


class StrictBallotModel(BaseModel):
    """Base model configured for strict LLM structured output compatibility."""

    model_config = ConfigDict(extra="forbid")


class RubricScores(StrictBallotModel):
    correctness: int = Field(ge=1, le=10, description="Technical soundness and absence of bugs/flaws (1-10)")
    completeness: int = Field(ge=1, le=10, description="Coverage of requirements, edge cases, and failure modes (1-10)")
    simplicity: int = Field(ge=1, le=10, description="Clarity, minimal complexity, avoidance of over-engineering (1-10)")
    maintainability: int = Field(ge=1, le=10, description="Modularity, testability, and operational safety (1-10)")

    @property
    def overall(self) -> float:
        return round(
            (self.correctness + self.completeness + self.simplicity + self.maintainability) / 4.0,
            2,
        )


# Keywords rejected by strict structured-output validators (OpenAI strict mode, Anthropic
# structured outputs). Pydantic still enforces the constraints locally after parsing.
_UNSUPPORTED_SCHEMA_KEYWORDS = (
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minItems",
    "maxItems",
    "default",
)


def to_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a strict JSON Schema compatible with OpenAI Codex and Claude structured output.

    Recursively enforces `additionalProperties: false` and ensures all properties
    are present in `required` on every object node, and removes keywords that strict
    validators reject (the constraints are still enforced by Pydantic on the parsed ballot).
    """
    raw = deepcopy(model_cls.model_json_schema())

    def _tighten(node: Any, *, is_properties_map: bool = False) -> None:
        if isinstance(node, dict):
            if not is_properties_map:
                for kw in _UNSUPPORTED_SCHEMA_KEYWORDS:
                    node.pop(kw, None)
                if node.get("type") == "object" or "properties" in node:
                    props = node.get("properties", {})
                    node["additionalProperties"] = False
                    node["required"] = list(props.keys())
            for key, value in node.items():
                _tighten(value, is_properties_map=(not is_properties_map and key in ("properties", "$defs")))
        elif isinstance(node, list):
            for item in node:
                _tighten(item)

    _tighten(raw)
    return raw


# ---------------------------------------------------------------- reviewers
def reviewer_id_for(runtime: str, requested_model: str = "", provider: str = "") -> str:
    """A reviewer's stable key: `runtime[@provider]:model`, or the bare runtime when no model was
    requested. A provider seat always has a model, and its ID always names the provider."""
    head = f"{runtime}@{provider}" if provider else runtime
    return f"{head}:{requested_model}" if requested_model else head


class ReviewerSlotIdentity(BaseModel):
    """Maps an anonymized slot ('Reviewer A') to a reviewer: a runtime plus a model."""

    slot: str  # e.g. "Reviewer A"
    short_code: str  # e.g. "A"
    backend: str  # the runtime, e.g. "claude"
    model_hint: str = ""  # kept for older readers; equals requested_model
    reviewer_id: str = ""  # e.g. "claude:opus"; derived from `backend` for older archives
    requested_model: str = ""
    reported_model: str = ""  # what the runtime said it ran, when it says
    provider: str = ""  # vendor endpoint the runtime ran against (claude@deepseek); "" = the runtime's own

    @model_validator(mode="after")
    def _derive(self) -> "ReviewerSlotIdentity":
        # Older archives: `backend` was the key, and the model (if any) was `model_hint`.
        if not self.reviewer_id:
            self.reviewer_id = self.backend
        if not self.requested_model and self.model_hint:
            self.requested_model = self.model_hint
        return self

    @property
    def model_label(self) -> str:
        return self.reported_model or self.requested_model or "default model"

    @property
    def label(self) -> str:
        """Presentation only (never a key): the most specific model known, then the runtime."""
        runtime = f"{self.backend}@{self.provider}" if self.provider else self.backend
        return f"{self.model_label} ({runtime})"


def reviewer_labels(identities: list[ReviewerSlotIdentity]) -> dict[str, str]:
    """reviewer_id -> display label, with the ID appended where two labels would be equal."""
    base = {i.reviewer_id: i.label for i in identities}
    counts: dict[str, int] = {}
    for label in base.values():
        counts[label] = counts.get(label, 0) + 1
    return {rid: (f"{label} [{rid}]" if counts[label] > 1 else label) for rid, label in base.items()}


# ---------------------------------------------------------------- artifacts
class FilePointer(BaseModel):
    """Lightweight codebase/git pointer for a reviewed file without copying its contents."""

    path: str
    sha256: str
    line_count: int
    git_blob_sha: str = ""
    git_dirty: bool = False


class ArtifactMetadataModel(BaseModel):
    source_kind: Literal["files", "inline"]
    storage_mode: Literal["pointer", "snapshot"] = "pointer"
    title: str
    workspace_dir: str
    source_paths: list[str] = Field(default_factory=list)
    file_pointers: list[FilePointer] = Field(default_factory=list)
    git_branch: str = ""
    git_head_commit: str = ""
    git_dirty_worktree: bool = False
    char_count: int
    line_count: int
    sha256: str
