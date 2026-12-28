import pytest

from agentforge import ToolError, ToolRegistry, ToolValidationError

ADD_PARAMS = {
    "type": "object",
    "properties": {
        "a": {"type": "integer"},
        "b": {"type": "integer", "minimum": 0},
        "mode": {"type": "string", "enum": ["sum", "diff"]},
    },
    "required": ["a", "b"],
    "additionalProperties": False,
}


@pytest.fixture()
def registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(name="add", description="Add two integers.", parameters=ADD_PARAMS)
    def add(a: int, b: int, mode: str = "sum") -> int:
        return a + b if mode == "sum" else a - b

    return reg


def test_call_valid_arguments(registry):
    assert registry.call("add", {"a": 2, "b": 3}) == 5
    assert registry.call("add", {"a": 2, "b": 3, "mode": "diff"}) == -1


def test_specs_use_openai_function_shape(registry):
    (spec,) = registry.specs()
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "add"
    assert spec["function"]["parameters"]["required"] == ["a", "b"]


def test_missing_required_argument_rejected(registry):
    with pytest.raises(ToolValidationError, match="missing required"):
        registry.call("add", {"a": 1})


def test_wrong_type_rejected(registry):
    with pytest.raises(ToolValidationError, match="expected integer"):
        registry.call("add", {"a": "1", "b": 2})


def test_bool_is_not_an_integer(registry):
    with pytest.raises(ToolValidationError, match="expected integer"):
        registry.call("add", {"a": True, "b": 2})


def test_enum_and_minimum_enforced(registry):
    with pytest.raises(ToolValidationError, match="not one of"):
        registry.call("add", {"a": 1, "b": 2, "mode": "mul"})
    with pytest.raises(ToolValidationError, match="minimum"):
        registry.call("add", {"a": 1, "b": -1})


def test_unexpected_argument_rejected(registry):
    with pytest.raises(ToolValidationError, match="unexpected"):
        registry.call("add", {"a": 1, "b": 2, "c": 3})


def test_unknown_tool_and_duplicate_registration(registry):
    with pytest.raises(ToolError, match="unknown tool"):
        registry.call("nope", {})
    with pytest.raises(ToolError, match="already registered"):
        registry.register(lambda: None, name="add")


def test_invalid_tool_name_rejected():
    registry = ToolRegistry()
    with pytest.raises(ToolError, match="invalid tool name"):
        registry.register(lambda: None, name="has spaces!")


def test_register_defaults_from_function():
    registry = ToolRegistry()

    def greet(name: str) -> str:
        """Greet someone by name."""
        return f"hello {name}"

    tool = registry.register(
        greet,
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 1}},
            "required": ["name"],
        },
    )
    assert tool.name == "greet"
    assert tool.spec.description == "Greet someone by name."
    assert registry.call("greet", {"name": "Ava"}) == "hello Ava"
    with pytest.raises(ToolValidationError):
        registry.call("greet", {"name": ""})


def test_nested_array_and_object_validation():
    registry = ToolRegistry()
    registry.register(
        lambda values: sum(values),
        name="total",
        description="Sum numbers.",
        parameters={
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": "number"}}
            },
            "required": ["values"],
        },
    )
    assert registry.call("total", {"values": [1, 2.5]}) == 3.5
    with pytest.raises(ToolValidationError, match=r"values\[1\]"):
        registry.call("total", {"values": [1, "x"]})
