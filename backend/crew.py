#!/usr/bin/env python3
"""Run a two-agent CrewAI crew for the Crew page, printing its work as it goes.

The page streams this script's stdout line by line, the same way it streams
limo_jev.py's: the crew's verbose console output (panels, task and agent
progress, final answers) is what the reader watches.

Two simple agents, one sequential process:

    Writer   writes a reply to the dispatcher's message
    Checker  reads that reply and either approves it or rewrites it

The crew is deliberately small. The point is to prove the pin, the LLM
connection and the streaming work end to end; a bigger crew is a later step.

The LLM is built from the same environment the Fan-out page reads — see
fanout.llm_settings(). crewai's LiteLLM path cannot infer a provider from a
gateway model name like "alibaba/deepseek-v4.1-flash", so the LLM is built
against the gateway's OpenAI-compatible endpoint natively.

The message arrives on stdin, not as an argument, so nothing the reader types
shows up in the process list. crewai is pinned to the version in
requirements.txt; this file refuses to run on any other, because an unpinned
crewai is exactly what a "pinned" dependency is meant to prevent.
"""

from __future__ import annotations

import os
import sys

# Imported before crewai, so the pins below are in force while it loads.
# crewai's telemetry sends traces to telemetry.crewai.com; the version check
# phones PyPI on every verbose run. Neither belongs in this app.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_VERSION_CHECK", "true")

import crewai  # noqa: E402
from crewai import Agent, Crew, LLM, Process, Task  # noqa: E402

PINNED_CREWAI = "1.15.44"

# The page refuses a message longer than this too; the check here keeps the
# script honest if it is ever run from a terminal.
MAX_MESSAGE_CHARS = 2000


def fail(text: str) -> int:
    print(f"error: {text}", file=sys.stderr)
    return 2


def build_llm(settings) -> LLM:
    """The gateway, as crewai's native OpenAI-compatible LLM.

    `provider="openai"` with an explicit `base_url` is what the gateway's
    OpenAI-compatible /v1 accepts. The model name is passed through unchanged;
    the gateway is what decides which model it names.
    """
    return LLM(
        model=settings.model,
        provider="openai",
        base_url=settings.openai_base_url,
        api_key=settings.api_key,
        temperature=0.2,
        # The gateway's models are reasoning models; an 8k default context would
        # be assumed otherwise, and the console says so on every run.
        context_window_size=128_000,
    )


def build_crew(llm, message: str) -> Crew:
    writer = Agent(
        role="Reply writer",
        goal=(
            "Write one short, clear reply to the dispatcher's message, using "
            "only the facts in the message."
        ),
        backstory=(
            "You draft replies for a limousine company's dispatch team. You are "
            "concise and you never invent a phone number, a price or a booking "
            "detail that is not in the message."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
    checker = Agent(
        role="Reply checker",
        goal=(
            "Check the drafted reply against the original message and either "
            "approve it or return a corrected version."
        ),
        backstory=(
            "You are a careful editor. You check that a reply answers the "
            "message, invents no phone number or price, and says nothing the "
            "message does not support."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    draft = Task(
        description=(
            "Write a reply to this message from the dispatch team:\n\n"
            f"{message}\n\n"
            "Keep it to a few sentences. Use only the facts in the message."
        ),
        expected_output="A short reply of a few sentences.",
        agent=writer,
    )
    review = Task(
        description=(
            "Read the drafted reply above and check it: does it answer the "
            "message, does it invent any phone number or price, does it state "
            "anything the message does not support? If it is fine, reply with "
            "the exact word APPROVED. If not, reply with the corrected reply "
            "only, with no commentary."
        ),
        expected_output=(
            "Either the word APPROVED, or the corrected reply on its own."
        ),
        agent=checker,
        context=[draft],
    )

    return Crew(
        agents=[writer, checker],
        tasks=[draft, review],
        process=Process.sequential,
        verbose=True,
    )


def main() -> int:
    if crewai.__version__ != PINNED_CREWAI:
        return fail(
            f"crewai {crewai.__version__} is installed but this app pins "
            f"{PINNED_CREWAI}; reinstall from requirements.txt."
        )

    # Imported here, not at the top: the version gate above should be the
    # first thing a mismatch reports, and fanout imports httpx.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fanout

    settings = fanout.llm_settings()
    if settings is None:
        return fail(
            "no LLM is configured; set LLM_BASE_URL and LLM_API_KEY, or the "
            "ANTHROPIC_* gateway variables."
        )

    message = sys.stdin.read().strip()
    if not message:
        return fail("the message is empty.")
    if len(message) > MAX_MESSAGE_CHARS:
        return fail(f"the message is longer than {MAX_MESSAGE_CHARS} characters.")

    print(f"CrewAI {crewai.__version__} — two agents, sequential (model: {settings.model})")
    print(f"LLM: {settings.source} at {settings.base_url}")
    print()

    crew = build_crew(build_llm(settings), message)
    result = crew.kickoff()

    print()
    print("Nanyang Limousine — crew result")
    print(str(result).strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())