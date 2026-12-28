import json

import pytest

from agentforge import APIError, Message, MockClient, OpenAICompatibleClient


def test_mock_client_consumes_script_then_echoes():
    client = MockClient(["first"])
    assert client.chat([Message.user("hi")]).content == "first"
    assert client.chat([Message.user("again")]).content == "echo: again"
    assert len(client.calls) == 2


def test_mock_client_handler_receives_tools():
    seen = {}

    def handler(messages, tools=None):
        seen["tools"] = tools
        from agentforge import ChatResponse

        return ChatResponse(content="handled")

    client = MockClient(handler=handler)
    tools = [{"type": "function", "function": {"name": "add"}}]
    assert client.chat([Message.user("hi")], tools=tools).content == "handled"
    assert seen["tools"] == tools


def test_http_client_builds_payload_without_network():
    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1/",
        model="demo-model",
        temperature=0.2,
    )
    payload = client.build_payload([Message.user("Hi")], tools=[])
    assert payload == {
        "model": "demo-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.2,
    }
    # Trailing slash is normalized; construction alone made no request.
    assert client.base_url == "https://example.invalid/v1"


def test_http_client_parses_tool_calls_via_fake_transport():
    captured = {}

    def fake_transport(url, headers, body, timeout):
        captured.update(url=url, headers=headers, body=json.loads(body))
        response = {
            "model": "demo-model",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_9",
                                "type": "function",
                                "function": {
                                    "name": "add",
                                    "arguments": '{"a": 2, "b": 3}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"total_tokens": 12},
        }
        return 200, json.dumps(response).encode()

    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1",
        model="demo-model",
        api_key="test-key-not-a-real-secret",
        transport=fake_transport,
    )
    response = client.chat([Message.user("2+3?")])
    assert captured["url"] == "https://example.invalid/v1/chat/completions"
    assert captured["headers"]["Authorization"].startswith("Bearer ")
    assert response.tool_calls[0].name == "add"
    assert response.tool_calls[0].arguments == {"a": 2, "b": 3}
    assert response.usage == {"total_tokens": 12}


def test_http_client_raises_api_error_on_http_failure():
    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1",
        model="demo-model",
        transport=lambda *args: (503, b"service unavailable"),
    )
    with pytest.raises(APIError) as excinfo:
        client.chat([Message.user("Hi")])
    assert excinfo.value.status == 503
    assert excinfo.value.retryable is True


def test_http_client_raises_api_error_on_bad_json():
    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1",
        model="demo-model",
        transport=lambda *args: (200, b"not json"),
    )
    with pytest.raises(APIError, match="invalid JSON"):
        client.chat([Message.user("Hi")])


def test_http_client_wraps_network_errors():
    def broken_transport(*args):
        raise ConnectionError("dns failed")

    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1",
        model="demo-model",
        transport=broken_transport,
    )
    with pytest.raises(APIError, match="failed"):
        client.chat([Message.user("Hi")])
