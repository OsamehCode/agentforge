"""agentforge: a lightweight, stdlib-first LLM agent toolkit.

Quick start (offline, with the mock client)::

    from agentforge import Agent, MockClient

    agent = Agent(MockClient(["Hello from the mock model."]))
    print(agent.run("Hi").content)
"""

from .agent import Agent, AgentResult
from .client import ChatClient, MockClient, OpenAICompatibleClient
from .errors import (
    APIError,
    AgentForgeError,
    MaxStepsExceeded,
    ToolError,
    ToolValidationError,
)
from .events import RunEvent, RunLogger
from .memory import ConversationMemory
from .tools import Tool, ToolRegistry, ToolSpec, validate_arguments
from .types import ChatResponse, Message, ToolCall

__version__ = "0.1.0"

__all__ = [
    "APIError",
    "Agent",
    "AgentForgeError",
    "AgentResult",
    "ChatClient",
    "ChatResponse",
    "ConversationMemory",
    "MaxStepsExceeded",
    "Message",
    "MockClient",
    "OpenAICompatibleClient",
    "RunEvent",
    "RunLogger",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "ToolSpec",
    "ToolValidationError",
    "__version__",
    "validate_arguments",
]
