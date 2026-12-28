"""Chat clients: a protocol, an HTTP implementation, and an offline mock.

Nothing in this module touches the network at import or construction
time. :class:`OpenAICompatibleClient` only performs a request when
:meth:`~OpenAICompatibleClient.chat` is called, and its transport can be
injected so tests never need a network.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from .errors import APIError
from .types import ChatResponse, Message, ToolCall

# A transport takes (url, headers, JSON body bytes, timeout) and returns
# (HTTP status, response body bytes).
Transport = Callable[[str, Mapping[str, str], bytes, float], tuple[int, bytes]]


@runtime_checkable
class ChatClient(Protocol):
    """Anything that can answer a chat request.

    Implementations receive the conversation and the tool specs in
    OpenAI-compatible wire format, and return a :class:`ChatResponse`.
    """

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        """Return the model's next response for ``messages``."""
        ...


def _urllib_transport(
    url: str, headers: Mapping[str, str], body: bytes, timeout: float
) -> tuple[int, bytes]:
    """Default transport, built only on :mod:`urllib.request`."""
    request = urllib.request.Request(url, data=body, method="POST")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        # An HTTP error status is still a response we can report cleanly.
        return exc.code, exc.read()


class OpenAICompatibleClient:
    """Client for OpenAI-compatible ``/chat/completions`` endpoints.

    Works with any provider exposing that shape (hosted APIs or a local
    server). Uses only the standard library.

    Args:
        base_url: API root, e.g. ``"https://api.openai.com/v1"`` or a
            local ``"http://localhost:11434/v1"``.
        model: Model name sent with every request.
        api_key: Optional bearer token. Read it from your environment;
            never hard-code secrets in source.
        timeout: Per-request timeout in seconds.
        temperature: Optional sampling temperature, sent when set.
        transport: Optional injected transport (mainly for tests).
            Defaults to a :mod:`urllib` based implementation.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        temperature: float | None = None,
        transport: Transport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self._transport = transport or _urllib_transport

    def build_payload(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build the JSON payload for one chat-completions request."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.to_dict() for message in messages],
        }
        if tools:
            payload["tools"] = list(tools)
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        return payload

    @staticmethod
    def parse_response(data: Mapping[str, Any]) -> ChatResponse:
        """Parse a decoded chat-completions response body."""
        choices = data.get("choices") or []
        if not choices:
            raise APIError("response contained no choices")
        message = choices[0].get("message") or {}
        tool_calls = tuple(
            ToolCall.from_dict(call) for call in message.get("tool_calls") or []
        )
        return ChatResponse(
            content=message.get("content") or "",
            tool_calls=tool_calls,
            model=data.get("model"),
            usage=dict(data.get("usage") or {}),
        )

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        """Send one request and return the parsed response.

        Raises:
            APIError: On a non-2xx status, a network failure, or a
                response body that is not valid chat-completions JSON.
        """
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body = json.dumps(self.build_payload(messages, tools)).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        try:
            status, raw = self._transport(url, headers, body, self.timeout)
        except OSError as exc:  # DNS, connection, timeout, ...
            raise APIError(f"request to {url} failed: {exc}") from exc
        text = raw.decode("utf-8", errors="replace")
        if not 200 <= status < 300:
            raise APIError(
                f"endpoint returned HTTP {status}: {text[:500]}", status=status
            )
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise APIError(f"endpoint returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise APIError("endpoint returned a non-object JSON body")
        return self.parse_response(data)


# A handler receives (messages, tool specs) and returns the next response.
MockHandler = Callable[
    [Sequence[Message], Sequence[dict[str, Any]] | None], ChatResponse
]


class MockClient:
    """Offline, deterministic client for tests and demos.

    Provide either a script of responses consumed in order, or a handler
    function computing each response from the conversation. With neither,
    it echoes the last user message back. Every call is recorded in
    :attr:`calls` for assertions. No network is ever used.

    Args:
        responses: Scripted replies; plain strings become text responses.
        handler: Callable computing a response per call. Takes precedence
            over ``responses``.
    """

    def __init__(
        self,
        responses: Sequence[ChatResponse | str] | None = None,
        *,
        handler: MockHandler | None = None,
    ) -> None:
        self._queue: list[ChatResponse] = [
            ChatResponse(content=item) if isinstance(item, str) else item
            for item in responses or []
        ]
        self._handler = handler
        self.calls: list[tuple[tuple[Message, ...], list[dict[str, Any]] | None]] = []

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        self.calls.append((tuple(messages), list(tools) if tools else None))
        if self._handler is not None:
            return self._handler(messages, tools)
        if self._queue:
            return self._queue.pop(0)
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        return ChatResponse(content=f"echo: {last_user}", model="mock")
