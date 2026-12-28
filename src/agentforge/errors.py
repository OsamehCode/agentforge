"""Exception types raised by agentforge."""

from __future__ import annotations


class AgentForgeError(Exception):
    """Base class for all agentforge errors."""


class APIError(AgentForgeError):
    """An OpenAI-compatible endpoint returned an error or bad payload.

    Attributes:
        status: HTTP status code when the error came from a response,
            otherwise ``None`` (for example, a malformed payload).
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def retryable(self) -> bool:
        """Whether retrying the same request could plausibly succeed."""
        return self.status is None or self.status == 429 or self.status >= 500


class ToolError(AgentForgeError):
    """A tool was unknown, mis-registered, or failed validation."""


class ToolValidationError(ToolError):
    """Tool arguments did not match the tool's declared parameters."""


class MaxStepsExceeded(AgentForgeError):
    """The agent loop reached ``max_steps`` without a final answer."""

    def __init__(self, max_steps: int) -> None:
        super().__init__(
            f"agent did not finish within max_steps={max_steps} model calls"
        )
        self.max_steps = max_steps
