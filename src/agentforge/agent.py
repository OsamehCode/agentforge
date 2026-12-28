"""The agent loop: model call -> tool calls -> repeat, with guardrails."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .client import ChatClient
from .errors import MaxStepsExceeded
from .events import RunEvent, RunLogger
from .memory import ConversationMemory
from .tools import ToolRegistry
from .types import ChatResponse, Message


@dataclass(frozen=True)
class AgentResult:
    """Outcome of one :meth:`Agent.run` call."""

    content: str
    steps: int
    messages: tuple[Message, ...]
    events: tuple[RunEvent, ...]
    tool_calls_made: int = 0

    def __str__(self) -> str:
        return self.content


class Agent:
    """A minimal tool-using agent over any :class:`ChatClient`.

    Each step is one model call. If the model requests tool calls, they
    are validated and executed through the registry, their results are
    appended to memory as ``tool`` messages, and the loop continues.
    The run ends when the model replies with plain text.

    Args:
        client: The chat client (real HTTP client or :class:`MockClient`).
        tools: Registry of callable tools. ``None`` means no tools.
        memory: Conversation memory. A fresh one is created when omitted;
            pass your own to keep history across runs.
        system_prompt: Convenience shortcut used only when ``memory`` is
            not supplied.
        max_steps: Hard cap on model calls per run.
        max_retries: Retries per model call after a client error, with
            exponential backoff (``backoff_seconds * 2**attempt``).
        backoff_seconds: Base delay before the first retry.
        sleep: Injectable sleep function, so tests never actually wait.
        logger: Optional :class:`RunLogger`; a fresh one is created per
            run when omitted. Events are also on the returned result.
    """

    def __init__(
        self,
        client: ChatClient,
        *,
        tools: ToolRegistry | None = None,
        memory: ConversationMemory | None = None,
        system_prompt: str | None = None,
        max_steps: int = 8,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        logger: RunLogger | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        if memory is not None and system_prompt is not None:
            raise ValueError("pass either memory or system_prompt, not both")
        self.client = client
        self.tools = tools or ToolRegistry()
        self.memory = memory or ConversationMemory(system_prompt=system_prompt)
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep
        self._logger = logger

    def _call_model(self, logger: RunLogger, step: int) -> ChatResponse:
        """Call the client, retrying transient failures with backoff."""
        specs = self.tools.specs() or None
        attempt = 0
        while True:
            try:
                return self.client.chat(self.memory.messages, tools=specs)
            except Exception as exc:
                if attempt >= self.max_retries:
                    raise
                delay = self.backoff_seconds * (2**attempt)
                logger.emit(
                    "retry",
                    step=step,
                    attempt=attempt + 1,
                    delay_seconds=delay,
                    error=f"{type(exc).__name__}: {exc}",
                )
                self._sleep(delay)
                attempt += 1

    def _execute_tool(self, logger: RunLogger, step: int, call: Any) -> None:
        """Execute one tool call and record its result in memory.

        Tool failures are returned to the model as an error payload
        instead of crashing the run, so the model can recover or explain.
        """
        logger.emit(
            "tool_call", step=step, tool=call.name, arguments=call.arguments
        )
        try:
            result = self.tools.call(call.name, call.arguments)
            payload: dict[str, Any] = {"result": result}
            is_error = False
        except Exception as exc:
            payload = {"error": f"{type(exc).__name__}: {exc}"}
            is_error = True
        content = json.dumps(payload, default=str)
        logger.emit(
            "tool_result", step=step, tool=call.name, error=is_error, content=content
        )
        self.memory.add_tool_result(
            content, tool_call_id=call.id, name=call.name
        )

    def run(self, user_input: str) -> AgentResult:
        """Run the loop for one user message and return the final answer.

        Raises:
            MaxStepsExceeded: If the model keeps requesting tools past
                ``max_steps`` model calls.
            Exception: Whatever the client raises after retries run out.
        """
        logger = self._logger or RunLogger()
        start_event_count = len(logger.events)
        self.memory.add_user(user_input)
        logger.emit("run_started", user_input=user_input, max_steps=self.max_steps)
        tool_calls_made = 0
        try:
            for step in range(1, self.max_steps + 1):
                response = self._call_model(logger, step)
                self.memory.add(response.to_message())
                logger.emit(
                    "model_response",
                    step=step,
                    content=response.content,
                    tool_calls=[call.name for call in response.tool_calls],
                    model=response.model,
                )
                if not response.has_tool_calls:
                    logger.emit(
                        "run_finished", step=step, content=response.content
                    )
                    return AgentResult(
                        content=response.content,
                        steps=step,
                        messages=self.memory.messages,
                        events=logger.events[start_event_count:],
                        tool_calls_made=tool_calls_made,
                    )
                for call in response.tool_calls:
                    tool_calls_made += 1
                    self._execute_tool(logger, step, call)
            raise MaxStepsExceeded(self.max_steps)
        except Exception as exc:
            logger.emit(
                "run_failed", error=f"{type(exc).__name__}: {exc}"
            )
            raise
