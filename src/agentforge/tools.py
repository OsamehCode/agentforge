"""Tool registry with JSON-schema-ish parameter specs and validation.

A tool is a plain Python callable plus a declared parameter schema, for
example::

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

    registry.call("add", {"a": 2, "b": 3})  # -> 5

The supported schema subset is deliberately small: ``type`` (``string``,
``integer``, ``number``, ``boolean``, ``array``, ``object``),
``properties``, ``required``, ``additionalProperties``, ``items``,
``enum``, ``minimum``/``maximum``, and ``minLength``/``maxLength``.
It is not a full JSON Schema implementation.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .errors import ToolError, ToolValidationError

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    # bool is a subclass of int in Python, so exclude it explicitly.
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


@dataclass(frozen=True)
class ToolSpec:
    """The declared interface of a tool, as shown to the model."""

    name: str
    description: str
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise ToolError(
                f"invalid tool name {self.name!r}: use 1-64 letters, digits, "
                "'_' or '-'"
            )
        if self.parameters.get("type", "object") != "object":
            raise ToolError("tool parameters schema must have type 'object'")

    def to_dict(self) -> dict[str, Any]:
        """Serialize in the OpenAI-compatible function-tool shape."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class Tool:
    """A callable bound to its :class:`ToolSpec`."""

    spec: ToolSpec
    func: Callable[..., Any]

    @property
    def name(self) -> str:
        return self.spec.name


def _validate_value(path: str, value: Any, schema: Mapping[str, Any]) -> None:
    """Validate ``value`` against one schema node, raising on mismatch."""
    expected = schema.get("type")
    if expected is not None:
        check = _TYPE_CHECKS.get(str(expected))
        if check is None:
            raise ToolValidationError(f"{path}: unsupported schema type {expected!r}")
        if not check(value):
            raise ToolValidationError(
                f"{path}: expected {expected}, got {type(value).__name__}"
            )
    if "enum" in schema and value not in schema["enum"]:
        raise ToolValidationError(f"{path}: {value!r} is not one of {schema['enum']!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolValidationError(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolValidationError(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ToolValidationError(f"{path}: shorter than minLength")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ToolValidationError(f"{path}: longer than maxLength")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            _validate_value(f"{path}[{index}]", item, schema["items"])
    if isinstance(value, dict):
        _validate_object(path, value, schema)


def _validate_object(
    path: str, value: Mapping[str, Any], schema: Mapping[str, Any]
) -> None:
    properties: Mapping[str, Any] = schema.get("properties") or {}
    for required in schema.get("required") or []:
        if required not in value:
            raise ToolValidationError(f"{path}: missing required property {required!r}")
    if schema.get("additionalProperties") is False:
        extra = sorted(set(value) - set(properties))
        if extra:
            raise ToolValidationError(f"{path}: unexpected properties {extra}")
    for key, item in value.items():
        if key in properties:
            _validate_value(f"{path}.{key}", item, properties[key])


def validate_arguments(spec: ToolSpec, arguments: Mapping[str, Any]) -> None:
    """Raise :class:`ToolValidationError` if arguments break the spec."""
    if not isinstance(arguments, Mapping):
        raise ToolValidationError("tool arguments must be an object")
    _validate_object(spec.name, arguments, spec.parameters)


class ToolRegistry:
    """Holds the tools an agent may call, keyed by name."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> Tool:
        """Register ``func`` as a tool and return the created :class:`Tool`.

        ``name`` defaults to the function name and ``description`` to the
        first line of its docstring.
        """
        tool_name = name or func.__name__
        if tool_name in self._tools:
            raise ToolError(f"tool {tool_name!r} is already registered")
        doc = (func.__doc__ or "").strip().splitlines()
        spec = ToolSpec(
            name=tool_name,
            description=description or (doc[0] if doc else ""),
            parameters=parameters or {"type": "object", "properties": {}},
        )
        tool = Tool(spec=spec, func=func)
        self._tools[tool_name] = tool
        return tool

    def tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator form of :meth:`register`; returns the function itself."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self.register(
                func, name=name, description=description, parameters=parameters
            )
            return func

        return decorator

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            known = ", ".join(sorted(self._tools)) or "(none)"
            raise ToolError(f"unknown tool {name!r}; registered: {known}") from None

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        """All tool specs in OpenAI-compatible wire format."""
        return [tool.spec.to_dict() for tool in self._tools.values()]

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> Any:
        """Validate ``arguments`` against the spec, then invoke the tool."""
        tool = self.get(name)
        args = dict(arguments or {})
        validate_arguments(tool.spec, args)
        return tool.func(**args)
