"""Structured run logging: every agent run emits a list of events."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class RunEvent:
    """One structured event from an agent run.

    Attributes:
        type: Event kind, e.g. ``run_started``, ``model_response``,
            ``tool_call``, ``tool_result``, ``retry``, ``run_finished``,
            or ``run_failed``.
        step: 1-based model-call step the event belongs to (0 before the
            first model call).
        data: JSON-serializable details specific to the event type.
        timestamp: ISO-8601 UTC time the event was emitted.
    """

    type: str
    step: int = 0
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "step": self.step,
            "timestamp": self.timestamp,
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


class RunLogger:
    """Collects :class:`RunEvent` objects, optionally forwarding to a sink.

    Args:
        sink: Optional callable invoked with each event as it is emitted,
            for example ``lambda e: print(e.to_json())``.
    """

    def __init__(self, sink: Callable[[RunEvent], None] | None = None) -> None:
        self._events: list[RunEvent] = []
        self._sink = sink

    def emit(
        self, type: str, *, step: int = 0, **data: Any
    ) -> RunEvent:
        """Record an event and forward it to the sink, if any."""
        event = RunEvent(type=type, step=step, data=data)
        self._events.append(event)
        if self._sink is not None:
            self._sink(event)
        return event

    @property
    def events(self) -> tuple[RunEvent, ...]:
        """All events emitted so far, in order."""
        return tuple(self._events)

    def to_json_lines(self) -> str:
        """Render all events as newline-delimited JSON (one per line)."""
        return "\n".join(event.to_json() for event in self._events)

    def clear(self) -> None:
        self._events.clear()
