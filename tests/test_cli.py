import json

import pytest

from agentforge.cli import evaluate_expression, main


def test_demo_runs_offline_and_prints_answer(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "mock model" in out
    assert 'tool_call: calculator({"expression": "6 * 7"})' in out
    assert 'tool_result: {"result": 42}' in out
    assert "assistant: The calculator returned 42." in out
    assert "steps: 2, tool_calls: 1" in out


def test_demo_json_output(capsys):
    assert main(["demo", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["answer"] == "The calculator returned 42."
    assert payload["steps"] == 2
    assert payload["tool_calls_made"] == 1
    assert [e["type"] for e in payload["events"]] == [
        "run_started",
        "model_response",
        "tool_call",
        "tool_result",
        "model_response",
        "run_finished",
    ]


def test_tools_command_lists_demo_tools(capsys):
    assert main(["tools"]) == 0
    specs = json.loads(capsys.readouterr().out)
    assert [s["function"]["name"] for s in specs] == ["calculator", "word_count"]


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "agentforge" in capsys.readouterr().out


def test_calculator_arithmetic_and_safety():
    assert evaluate_expression("6 * 7") == 42
    assert evaluate_expression("(2 + 3) / 2") == 2.5
    assert evaluate_expression("-3 + 1") == -2
    with pytest.raises(ValueError):
        evaluate_expression("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        evaluate_expression("open('/etc/passwd')")
