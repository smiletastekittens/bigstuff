"""Scriptable deterministic backend for unit, CLI, and MCP integration testing."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from bigstuff.backends.base import (
    BackendHealth,
    BackendTurnRequest,
    BackendTurnResponse,
)

TurnResponder = Callable[[BackendTurnRequest], dict[str, Any]]


class MockReviewerBackend:
    """In-memory reviewer backend accepting per-round dicts or a dynamic callback."""

    needs_embedded_schema = False

    def __init__(
        self,
        name: str,
        *,
        rounds: list[dict[str, Any]] | None = None,
        responder: TurnResponder | None = None,
        model_hint: str = "",
        duration_ms: int = 42,
        reported_model: str | Callable[[BackendTurnRequest], str] = "",
    ) -> None:
        self.name = name
        self.model_hint = model_hint
        self._reported_model = reported_model
        self._rounds = list(rounds or [])
        self._responder = responder
        self._duration_ms = duration_ms
        self.received_requests: list[BackendTurnRequest] = []

    async def check_health(self) -> BackendHealth:
        return BackendHealth(
            name=self.name,
            available=True,
            binary_path="<in-memory-mock>",
            version_hint=self.model_hint,
            detail="Ready (scripted mock backend)",
        )

    async def run_turn(self, request: BackendTurnRequest) -> BackendTurnResponse:
        self.received_requests.append(request)
        if self._responder is not None:
            payload = self._responder(request)
        else:
            idx = min(request.round_number - 1, len(self._rounds) - 1)
            payload = self._rounds[idx]

        raw = json.dumps(payload, indent=2)
        return BackendTurnResponse(
            parsed_payload=payload,
            raw_output=raw,
            duration_ms=self._duration_ms,
            command_summary=["mock", self.name],
            reported_model=(
                self._reported_model(request) if callable(self._reported_model) else self._reported_model
            ),
        )
