<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:000000,100:1a1a1a&height=180&section=header&text=agentforge&fontSize=48&fontColor=ffffff&animation=fadeIn" alt="agentforge" width="100%" />

<a href="https://readme-typing-svg.demolab.com">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=18&pause=1000&color=FFFFFF&center=true&vCenter=true&width=700&lines=Lightweight+LLM+agent+toolkit;OpenAI-compatible+client+%2B+validated+tools;Agent+loop+%2B+memory+%2B+structured+logging;Offline+mock+client+for+tests+and+demos" alt="Lightweight LLM agent toolkit" />
</a>

<br/>

<img src="https://img.shields.io/badge/Python-3.11%2B-000000?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
<img src="https://img.shields.io/badge/License-MIT-1a1a1a?style=for-the-badge" alt="MIT License" />
<img src="https://img.shields.io/badge/Status-Early%20development-333333?style=for-the-badge" alt="Status: early development" />
<img src="https://img.shields.io/badge/Dependencies-Stdlib%20only-000000?style=for-the-badge" alt="Dependencies: standard library only" />

</div>

---

## Overview

**agentforge** is a small, original, standard-library-first Python toolkit for building LLM agents without a heavy framework. It provides the pieces most agent projects need — a chat client interface, a validated tool registry, an agent loop with guardrails, conversation memory, and structured run logging — in a codebase you can read end to end.

It is in **early development**. The core loop, tool validation, mock client, and offline CLI demo work and are covered by tests; it is not presented as a production platform.

## Features

- **OpenAI-compatible client** — `OpenAICompatibleClient` talks to any `/chat/completions` endpoint (hosted API or local server) using only `urllib`. Construction is lazy: no network happens until `chat()` is called, and the transport is injectable for tests.
- **Client protocol** — anything implementing `chat(messages, tools=None) -> ChatResponse` can drive the agent; no inheritance required.
- **Tool registry with validation** — register plain Python functions with JSON-schema-ish parameter specs (`type`, `required`, `enum`, `minimum`/`maximum`, `minLength`/`maxLength`, nested `array`/`object`, `additionalProperties`). Arguments are validated before your function runs.
- **Agent loop with guardrails** — configurable `max_steps`, retries with exponential backoff on client errors, and tool failures returned to the model as error payloads instead of crashing the run.
- **Conversation memory** — ordered history with an optional system prompt and an optional message cap that trims the oldest messages while keeping the system prompt.
- **Structured run logging** — every run emits typed events (`run_started`, `model_response`, `tool_call`, `tool_result`, `retry`, `run_finished`, `run_failed`) that serialize to JSON lines.
- **Offline mock client** — `MockClient` replays scripted responses or a handler function, records every call, and never touches the network. The test suite and CLI demo run fully offline.
- **Typed, documented, dependency-free** — type hints and docstrings throughout; zero runtime dependencies; Python 3.11+.

## Quickstart

From a local checkout of this repository:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

Run the offline demo — it uses the mock model, so **no API key and no network** are needed:

```bash
python -m agentforge demo
```

Real output:

```text
agentforge demo (offline, mock model - no network, no API key)
user: What is 6 * 7?
tool_call: calculator({"expression": "6 * 7"})
tool_result: {"result": 42}
assistant: The calculator returned 42.
steps: 2, tool_calls: 1
```

The mock model requests the real `calculator` tool, the real agent loop validates and executes it, and the mock phrases the final answer from the tool result. Other CLI commands:

```bash
python -m agentforge demo --json   # answer + structured events as JSON
python -m agentforge tools         # demo tool specs in wire format
agentforge --help                  # console script (after install)
```

## Usage

### Offline, with a tool and the mock client

```python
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

agent = Agent(MockClient(handler=mock_model), tools=registry)
result = agent.run("What is 2 + 3?")
print(result.content)        # 2 + 3 = {"result": 5}
print(result.steps)          # 2
print(result.tool_calls_made)  # 1
for event in result.events:
    print(event.type)        # run_started, model_response, tool_call, ...
```

A runnable version lives in [`examples/offline_demo.py`](examples/offline_demo.py).

### With a real OpenAI-compatible endpoint

The same agent works against a real endpoint. Keep the key in an environment variable, never in source code:

```python
import os
from agentforge import Agent, OpenAICompatibleClient

client = OpenAICompatibleClient(
    base_url=os.environ["AGENTFORGE_BASE_URL"],   # e.g. https://api.openai.com/v1
    model=os.environ["AGENTFORGE_MODEL"],
    api_key=os.environ.get("AGENTFORGE_API_KEY"),
)
result = Agent(client, system_prompt="Be concise.").run("Say hello in one sentence.")
print(result.content)
```

See [`examples/openai_compatible.py`](examples/openai_compatible.py). That example makes a real network request when you run it; nothing in the test suite does.

### Guardrails and logging

```python
agent = Agent(
    client,
    tools=registry,
    system_prompt="Use tools when needed.",
    max_steps=8,          # hard cap on model calls per run
    max_retries=2,        # retries per model call, exponential backoff
    backoff_seconds=0.5,  # first retry waits 0.5s, then 1.0s, ...
)
result = agent.run("...")
print(result.events[0].to_json())  # structured, JSON-serializable events
```

## Project structure

```text
agentforge/
├── src/agentforge/
│   ├── __init__.py     # public API surface
│   ├── __main__.py     # python -m agentforge
│   ├── agent.py        # agent loop: max steps, retry/backoff, tool dispatch
│   ├── cli.py          # CLI + offline mock demo (calculator / word_count tools)
│   ├── client.py       # ChatClient protocol, HTTP client, MockClient
│   ├── errors.py       # APIError, ToolError, MaxStepsExceeded, ...
│   ├── events.py       # RunEvent / RunLogger structured logging
│   ├── memory.py       # ConversationMemory with trimming
│   ├── tools.py        # ToolRegistry + schema validation
│   └── types.py        # Message, ToolCall, ChatResponse
├── examples/
│   ├── offline_demo.py         # mock model + tool, no network
│   └── openai_compatible.py    # real endpoint via environment variables
├── tests/                      # pytest suite, fully offline
├── .github/workflows/ci.yml    # pytest on Python 3.11 / 3.12
├── pyproject.toml
└── LICENSE
```

## Development

```bash
pip install -e . pytest
python -m pytest
python -m agentforge demo
```

Tests use the mock client and injected fake transports only — no network, no API keys.

## Limitations

- The parameter validator implements a deliberate subset of JSON Schema, not the full specification.
- Requests are synchronous; there is no streaming or async client yet.
- Memory trimming is message-count based, not token based.

## Roadmap

- [ ] Streaming responses for the HTTP client
- [ ] Async client and agent loop
- [ ] Token-aware memory trimming
- [ ] Broader JSON Schema coverage (e.g. `pattern`, `oneOf`)
- [ ] More examples: multi-tool agents, structured output

Roadmap items are planned work, not shipped features.

## Author

**Osameh Zabihizadeh** — Software Engineer at Vision Vanguard, based in Qeshm, Iran.

- LinkedIn: [linkedin.com/in/osameh-zabihizadeh](https://www.linkedin.com/in/osameh-zabihizadeh)
- GitHub: [github.com/OsamehCode](https://github.com/OsamehCode)

## License

Released under the [MIT License](LICENSE).

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:000000,100:1a1a1a&height=120&section=footer" alt="" width="100%" />
</div>
