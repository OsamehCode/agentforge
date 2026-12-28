"""Example: point the same agent at a real OpenAI-compatible endpoint.

This file is not run by the test suite and makes a network request when
you run it yourself. Configuration comes from environment variables so
no secret is ever written into source code:

    AGENTFORGE_BASE_URL=https://api.openai.com/v1 \
    AGENTFORGE_MODEL=<model-name> \
    AGENTFORGE_API_KEY=<your-key> \
    python examples/openai_compatible.py "Explain tool calling briefly."
"""

import os
import sys

from agentforge import Agent, OpenAICompatibleClient


def main() -> int:
    base_url = os.environ.get("AGENTFORGE_BASE_URL")
    model = os.environ.get("AGENTFORGE_MODEL")
    if not base_url or not model:
        print(
            "Set AGENTFORGE_BASE_URL and AGENTFORGE_MODEL first "
            "(see the docstring at the top of this file).",
            file=sys.stderr,
        )
        return 2
    client = OpenAICompatibleClient(
        base_url=base_url,
        model=model,
        api_key=os.environ.get("AGENTFORGE_API_KEY"),
    )
    prompt = " ".join(sys.argv[1:]) or "Say hello in one sentence."
    result = Agent(client, system_prompt="Be concise.").run(prompt)
    print(result.content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
