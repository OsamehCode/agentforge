"""Command-line interface, including a fully offline demo.

The demo uses :class:`~agentforge.client.MockClient`, so it needs no API
key and no network: the mock model asks for the ``calculator`` tool,
the real agent loop executes it, and the mock phrases the final answer
from the tool result.
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__
from .agent import Agent
from .client import MockClient
from .events import RunLogger
from .tools import ToolRegistry
from .types import ChatResponse, Message, ToolCall

_OPERATORS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _eval_node(node: ast.AST) -> float:
    """Evaluate an arithmetic AST node; reject anything non-arithmetic."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return float(
            _OPERATORS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
        )
    raise ValueError("only arithmetic expressions are allowed")


def evaluate_expression(expression: str) -> int | float:
    """Safely evaluate an arithmetic expression without ``eval``.

    >>> evaluate_expression("6 * 7")
    42
    """
    result = _eval_node(ast.parse(expression, mode="eval"))
    return int(result) if result.is_integer() else result


def build_demo_registry() -> ToolRegistry:
    """Tools available to the offline demo agent."""
    registry = ToolRegistry()

    @registry.tool(
        name="calculator",
        description="Evaluate an arithmetic expression such as '6 * 7'.",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string", "minLength": 1}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    )
    def calculator(expression: str) -> int | float:
        return evaluate_expression(expression)

    @registry.tool(
        name="word_count",
        description="Count the words in a piece of text.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )
    def word_count(text: str) -> int:
        return len(text.split())

    return registry


def _demo_handler(
    messages: Sequence[Message],
    tools: Sequence[dict[str, Any]] | None = None,
) -> ChatResponse:
    """Scripted mock-model behavior for the demo (not a real LLM)."""
    tool_results = [m for m in messages if m.role == "tool"]
    if tool_results:
        payload = json.loads(tool_results[-1].content)
        if "result" in payload:
            return ChatResponse(
                content=f"The calculator returned {payload['result']}.",
                model="mock",
            )
        return ChatResponse(
            content=f"The tool reported an error: {payload.get('error')}",
            model="mock",
        )
    return ChatResponse(
        content="",
        tool_calls=(
            ToolCall(
                id="call_1",
                name="calculator",
                arguments={"expression": "6 * 7"},
            ),
        ),
        model="mock",
    )


def run_demo(*, as_json: bool = False) -> int:
    """Run the offline mock demo and print the result. Returns exit code."""
    logger = RunLogger()
    agent = Agent(
        MockClient(handler=_demo_handler),
        tools=build_demo_registry(),
        system_prompt="You are a helpful assistant. Use tools when needed.",
        logger=logger,
    )
    result = agent.run("What is 6 * 7?")
    if as_json:
        print(
            json.dumps(
                {
                    "answer": result.content,
                    "steps": result.steps,
                    "tool_calls_made": result.tool_calls_made,
                    "events": [event.to_dict() for event in result.events],
                },
                indent=2,
            )
        )
    else:
        print("agentforge demo (offline, mock model - no network, no API key)")
        print("user: What is 6 * 7?")
        for event in result.events:
            if event.type == "tool_call":
                print(
                    f"tool_call: {event.data['tool']}"
                    f"({json.dumps(event.data['arguments'])})"
                )
            elif event.type == "tool_result":
                print(f"tool_result: {event.data['content']}")
        print(f"assistant: {result.content}")
        print(f"steps: {result.steps}, tool_calls: {result.tool_calls_made}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentforge",
        description="Lightweight LLM agent toolkit (stdlib-first).",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command")

    demo = subparsers.add_parser(
        "demo", help="run the offline demo with the mock model"
    )
    demo.add_argument(
        "--json", action="store_true", help="print answer and events as JSON"
    )

    subparsers.add_parser("tools", help="list the demo tools and their specs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m agentforge`` and ``agentforge``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return run_demo(as_json=args.json)
    if args.command == "tools":
        print(json.dumps(build_demo_registry().specs(), indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
