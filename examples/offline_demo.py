"""Offline example: agent + calculator tool + scripted mock model.

Run from the repository root after ``pip install -e .``:

    python examples/offline_demo.py

No API key and no network are needed; the "model" is a MockClient.
"""

from agentforge import Agent, ChatResponse, MockClient, ToolCall, ToolRegistry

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


def mock_model(messages, tools=None):
    """First ask for the tool, then answer from its result."""
    tool_results = [m for m in messages if m.role == "tool"]
    if tool_results:
        return ChatResponse(content=f"2 + 3 = {tool_results[-1].content}")
    return ChatResponse(
        tool_calls=(ToolCall(id="call_1", name="add", arguments={"a": 2, "b": 3}),)
    )


def main() -> None:
    agent = Agent(MockClient(handler=mock_model), tools=registry)
    result = agent.run("What is 2 + 3?")
    print(result.content)
    print(f"steps={result.steps} tool_calls={result.tool_calls_made}")
    for event in result.events:
        print(event.to_json())


if __name__ == "__main__":
    main()
