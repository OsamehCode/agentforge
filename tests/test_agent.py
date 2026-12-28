import json

import pytest

from agentforge import (
    Agent,
    ChatResponse,
    MaxStepsExceeded,
    MockClient,
    RunLogger,
    ToolCall,
    ToolRegistry,
)


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(
        name="add",
        description="Add two integers.",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
    )
    def add(a: int, b: int) -> int:
        return a + b

    return registry


def test_agent_answers_without_tools():
    agent = Agent(MockClient(["Hello."]), system_prompt="Be brief.")
    result = agent.run("Hi")
    assert result.content == "Hello."
    assert result.steps == 1
    assert result.tool_calls_made == 0
    assert [m.role for m in result.messages] == ["system", "user", "assistant"]
    assert [e.type for e in result.events] == [
        "run_started",
        "model_response",
        "run_finished",
    ]


def test_agent_executes_tool_then_answers():
    client = MockClient(
        [
            ChatResponse(
                tool_calls=(
                    ToolCall(id="c1", name="add", arguments={"a": 2, "b": 3}),
                )
            ),
            "The answer is 5.",
        ]
    )
    agent = Agent(client, tools=make_registry())
    result = agent.run("What is 2 + 3?")
    assert result.content == "The answer is 5."
    assert result.steps == 2
    assert result.tool_calls_made == 1
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert json.loads(tool_messages[0].content) == {"result": 5}
    assert tool_messages[0].tool_call_id == "c1"
    # The tool specs were offered to the model on the first call.
    assert client.calls[0][1][0]["function"]["name"] == "add"


def test_agent_returns_tool_errors_to_model_instead_of_crashing():
    client = MockClient(
        [
            ChatResponse(
                tool_calls=(
                    ToolCall(id="c1", name="add", arguments={"a": "x", "b": 3}),
                )
            ),
            "Sorry, that tool call was invalid.",
        ]
    )
    result = Agent(client, tools=make_registry()).run("add x and 3")
    assert result.content == "Sorry, that tool call was invalid."
    tool_message = next(m for m in result.messages if m.role == "tool")
    assert "error" in json.loads(tool_message.content)


def test_agent_enforces_max_steps():
    always_tool = MockClient(
        handler=lambda messages, tools=None: ChatResponse(
            tool_calls=(ToolCall(id="c", name="add", arguments={"a": 1, "b": 1}),)
        )
    )
    agent = Agent(always_tool, tools=make_registry(), max_steps=3)
    with pytest.raises(MaxStepsExceeded) as excinfo:
        agent.run("loop forever")
    assert excinfo.value.max_steps == 3
    assert len(always_tool.calls) == 3


class FlakyClient:
    """Fails a fixed number of times, then answers. No network."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.attempts = 0

    def chat(self, messages, tools=None):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise ConnectionError("temporary failure")
        return ChatResponse(content="recovered")


def test_agent_retries_with_exponential_backoff():
    delays: list[float] = []
    client = FlakyClient(failures=2)
    agent = Agent(
        client,
        max_retries=2,
        backoff_seconds=0.25,
        sleep=delays.append,
    )
    result = agent.run("Hi")
    assert result.content == "recovered"
    assert delays == [0.25, 0.5]
    assert [e.type for e in result.events].count("retry") == 2


def test_agent_gives_up_after_retries():
    client = FlakyClient(failures=10)
    agent = Agent(client, max_retries=1, sleep=lambda _: None)
    with pytest.raises(ConnectionError):
        agent.run("Hi")
    assert client.attempts == 2  # initial attempt + one retry


def test_agent_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        Agent(MockClient(), max_steps=0)
    with pytest.raises(ValueError):
        Agent(MockClient(), max_retries=-1)


def test_run_logger_sink_and_json_lines():
    lines: list[str] = []
    logger = RunLogger(sink=lambda event: lines.append(event.to_json()))
    Agent(MockClient(["ok"]), logger=logger).run("Hi")
    assert len(lines) == len(logger.events) == 3
    parsed = [json.loads(line) for line in logger.to_json_lines().splitlines()]
    assert parsed[0]["type"] == "run_started"
    assert parsed[-1]["type"] == "run_finished"


def test_memory_persists_across_runs_when_shared():
    agent = Agent(MockClient(["one", "two"]))
    agent.run("first")
    result = agent.run("second")
    assert [m.content for m in result.messages if m.role == "user"] == [
        "first",
        "second",
    ]
