"""Core data types shared by clients, tools, memory, and the agent loop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by a model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize in the OpenAI-compatible ``tool_calls`` shape."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        """Parse one entry from an OpenAI-compatible ``tool_calls`` list.

        ``arguments`` may be a JSON string (the wire format) or an
        already-decoded mapping (convenient for mocks and tests).
        """
        function = data.get("function") or {}
        raw_arguments = function.get("arguments", {})
        if isinstance(raw_arguments, str):
            arguments = json.loads(raw_arguments) if raw_arguments.strip() else {}
        else:
            arguments = dict(raw_arguments)
        if not isinstance(arguments, dict):
            raise ValueError("tool call arguments must decode to an object")
        return cls(
            id=str(data.get("id") or ""),
            name=str(function.get("name") or ""),
            arguments=arguments,
        )


@dataclass(frozen=True)
class Message:
    """One conversation message.

    Attributes:
        role: One of ``system``, ``user``, ``assistant``, or ``tool``.
        content: Text content. May be empty for an assistant message that
            only carries tool calls.
        name: Optional tool name, used on ``tool`` messages.
        tool_call_id: Id of the :class:`ToolCall` a ``tool`` message answers.
        tool_calls: Tool calls requested by an ``assistant`` message.
    """

    role: str
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in VALID_ROLES:
            raise ValueError(
                f"invalid role {self.role!r}; expected one of {sorted(VALID_ROLES)}"
            )

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role="user", content=content)

    @classmethod
    def assistant(
        cls, content: str = "", tool_calls: tuple[ToolCall, ...] = ()
    ) -> "Message":
        return cls(role="assistant", content=content, tool_calls=tool_calls)

    @classmethod
    def tool(cls, content: str, *, tool_call_id: str, name: str | None = None) -> "Message":
        return cls(role="tool", content=content, tool_call_id=tool_call_id, name=name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize in the OpenAI-compatible chat message shape."""
        data: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name is not None:
            data["name"] = self.name
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            data["tool_calls"] = [call.to_dict() for call in self.tool_calls]
        return data


@dataclass(frozen=True)
class ChatResponse:
    """A model's reply: final text, tool calls, or both."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    model: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def to_message(self) -> Message:
        """Convert this response into an assistant :class:`Message`."""
        return Message.assistant(self.content, tool_calls=self.tool_calls)
