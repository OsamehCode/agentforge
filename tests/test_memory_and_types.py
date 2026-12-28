import pytest

from agentforge import ConversationMemory, Message, ToolCall


def test_memory_keeps_system_first_and_serializes():
    memory = ConversationMemory(system_prompt="Be brief.")
    memory.add_user("Hi")
    memory.add_assistant("Hello.")
    assert [m.role for m in memory.messages] == ["system", "user", "assistant"]
    assert memory.to_dicts()[0] == {"role": "system", "content": "Be brief."}
    assert len(memory) == 3


def test_memory_trims_oldest_but_keeps_system():
    memory = ConversationMemory(system_prompt="sys", max_messages=2)
    for text in ("one", "two", "three"):
        memory.add_user(text)
    assert [m.content for m in memory.messages] == ["sys", "two", "three"]


def test_memory_clear_options():
    memory = ConversationMemory(system_prompt="sys")
    memory.add_user("Hi")
    memory.clear()
    assert [m.role for m in memory.messages] == ["system"]
    memory.clear(keep_system=False)
    assert memory.messages == ()


def test_memory_rejects_bad_cap():
    with pytest.raises(ValueError):
        ConversationMemory(max_messages=0)


def test_message_rejects_unknown_role():
    with pytest.raises(ValueError, match="invalid role"):
        Message(role="narrator", content="...")


def test_tool_call_round_trip_through_wire_format():
    call = ToolCall(id="call_1", name="add", arguments={"a": 2, "b": 3})
    wire = call.to_dict()
    assert wire["function"]["arguments"] == '{"a": 2, "b": 3}'
    assert ToolCall.from_dict(wire) == call


def test_assistant_message_with_tool_calls_serializes():
    message = Message.assistant(
        "", tool_calls=(ToolCall(id="c1", name="add", arguments={"a": 1}),)
    )
    data = message.to_dict()
    assert data["tool_calls"][0]["function"]["name"] == "add"
