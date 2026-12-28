"""Conversation memory: an ordered, optionally trimmed message history."""

from __future__ import annotations

from typing import Any

from .types import Message


class ConversationMemory:
    """Stores the messages of one conversation.

    Args:
        system_prompt: Optional system message kept at the head of the
            history. It survives :meth:`clear` and trimming.
        max_messages: Optional cap on stored messages (excluding the
            system message). When exceeded, the oldest messages are
            dropped. ``None`` means unbounded.

    Example:
        >>> memory = ConversationMemory(system_prompt="Be brief.")
        >>> memory.add_user("Hi")
        >>> [m.role for m in memory.messages]
        ['system', 'user']
    """

    def __init__(
        self,
        system_prompt: str | None = None,
        *,
        max_messages: int | None = None,
    ) -> None:
        if max_messages is not None and max_messages < 1:
            raise ValueError("max_messages must be at least 1")
        self._system = Message.system(system_prompt) if system_prompt else None
        self._max_messages = max_messages
        self._messages: list[Message] = []

    @property
    def system_prompt(self) -> str | None:
        return self._system.content if self._system else None

    def add(self, message: Message) -> Message:
        """Append a message, trimming the oldest ones if over the cap."""
        if message.role == "system":
            self._system = message
            return message
        self._messages.append(message)
        if self._max_messages is not None:
            overflow = len(self._messages) - self._max_messages
            if overflow > 0:
                del self._messages[:overflow]
        return message

    def add_user(self, content: str) -> Message:
        return self.add(Message.user(content))

    def add_assistant(self, content: str = "", **kwargs: Any) -> Message:
        return self.add(Message.assistant(content, **kwargs))

    def add_tool_result(
        self, content: str, *, tool_call_id: str, name: str | None = None
    ) -> Message:
        return self.add(
            Message.tool(content, tool_call_id=tool_call_id, name=name)
        )

    @property
    def messages(self) -> tuple[Message, ...]:
        """The full history, system message first, as an immutable tuple."""
        head = (self._system,) if self._system else ()
        return head + tuple(self._messages)

    def to_dicts(self) -> list[dict[str, Any]]:
        """The history in OpenAI-compatible wire format."""
        return [message.to_dict() for message in self.messages]

    def clear(self, *, keep_system: bool = True) -> None:
        """Drop the conversation, optionally keeping the system prompt."""
        self._messages.clear()
        if not keep_system:
            self._system = None

    def __len__(self) -> int:
        return len(self.messages)

    def __repr__(self) -> str:
        return f"ConversationMemory(messages={len(self)})"
