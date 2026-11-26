#!/usr/bin/env python3
"""The triage crew: Jev routes one customer message, the crew drafts a reply.

    Router        Jev (limo_jev.py) picks the intent. Below ROUTER_MIN_CONFIDENCE
                  the crew stops before any drafting and the outcome is
                  "staff decides".
    Booking clerk looks up the booking — by reference first, then by phone when
                  exactly one active booking matches. Reports the facts, or
                  "no booking found".
    Reply writer  writes a reply of at most 80 words using only the clerk's
                  facts. No tools: it cannot look anything up, so it cannot
                  invent anything the clerk did not give it.
    Checker       PASS or FAIL with reasons. On FAIL the writer gets another
                  round, at most MAX_ROUNDS in all.

The crew only drafts. Nothing here sends, books, refunds or messages anyone.

Each agent's objective is in its task's `description`; the shape of its answer is
in `expected_output`. The answer formats are machine-read where it matters — the
clerk's facts, and the checker's PASS/FAIL — and checks.py re-checks every draft
in code, so a checker that says PASS over a bad draft does not win.

The message belongs to the reader, so it reaches this script on stdin. The crew's
verbose reasoning is on stderr (one log line per event, unwrapped, see trace());
stdout carries only the trace lines and the final record the page renders.
"""

from __future__ import annotations

import json
import os
import sys

# Before crewai is imported: otherwise every verbose run traces to
# telemetry.crewai.com and checks PyPI. Same settings as crew.py.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_VERSION_CHECK", "true")

import contextlib  # noqa: E402
import time  # noqa: E402

import crewai  # noqa: E402
from crewai import Agent, Crew, LLM, Process, Task  # noqa: E402
from crewai.events.event_bus import crewai_event_bus  # noqa: E402
from crewai.events.types.task_events import TaskCompletedEvent  # noqa: E402
from crewai.tools import tool  # noqa: E402

import checks  # noqa: E402
from fanout import llm_settings  # noqa: E402

PINNED_CREWAI = "1.15.44"

HERE = os.path.dirname(os.path.abspath(__file__))
BOOKINGS_PATH = os.path.join(HERE, "data", "bookings.json")

ROUTER_MIN_CONFIDENCE = 0.8
MAX_ROUNDS = 3
MAX_MESSAGE_CHARS = 2000
NO_BOOKING = "no booking found"

INTENTS = (
    "booking", "change_booking", "fare_question", "complaint",
    "lost_item", "driver_status", "other",
)


# --------------------------------------------------------------------------
# The booking lookup — pure, so it can be tested without a model
# --------------------------------------------------------------------------


def load_bookings(path: str = BOOKINGS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_booking(query: str, bookings: list[dict]) -> dict | None:
    """By reference first, then by phone if exactly one active booking matches.

    Returns the booking, or None. A reference that matches beats a phone that
    would have matched several; an ambiguous phone (two active bookings) is no
    match at all, because the clerk must not guess which passenger this is.
    """
    text = (query or "").strip()
    if not text:
        return None

    by_ref = re_find_reference(text, bookings)
    if by_ref is not None:
        return by_ref

    digits = "".join(c for c in text if c.isdigit())
    if len(digits) >= 7:
        matches = [
            b for b in bookings
            if b.get("status") == "active"
            and "".join(c for c in b.get("phone", "") if c.isdigit()).endswith(digits[-8:])
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def re_find_reference(text: str, bookings: list[dict]) -> dict | None:
    """A booking whose reference appears in the text, ignoring case."""
    upper = text.upper()
    for booking in bookings:
        ref = booking.get("reference", "")
        if ref and ref.upper() in upper:
            return booking
    return None


BOOKING_FIELDS = (
    ("reference", "Booking reference"),
    ("passenger", "Passenger"),
    ("phone", "Phone"),
    ("pickup_time", "Pickup time"),
    ("flight_number", "Flight"),
    ("pickup_address", "Pickup"),
    ("dropoff_address", "Drop-off"),
    ("car_type", "Car"),
    ("fare", "Fare"),
    ("status", "Status"),
)


def booking_facts(booking: dict | None) -> str:
    """The clerk's answer when it found one: labelled lines, no invention."""
    if booking is None:
        return NO_BOOKING
    lines = []
    for key, label in BOOKING_FIELDS:
        value = booking.get(key)
        if value:
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Trace — one line per event, printed to stdout as it happens
# --------------------------------------------------------------------------


def trace(kind: str, **fields: object) -> None:
    """A trace event the page reads. Always one line: no newlines in values."""
    payload = {"type": "trace", "kind": kind, **fields}
    print(json.dumps(payload, ensure_ascii=False), flush=True)


# --------------------------------------------------------------------------
# The crew
# --------------------------------------------------------------------------


def build_llm(settings) -> LLM:
    return LLM(
        model=settings.model,
        provider="openai",
        base_url=settings.openai_base_url,
        api_key=settings.api_key,
        temperature=0.2,
        context_window_size=128_000,
    )


def clerk_tool(result_holder: dict):
    """A lookup tool that records what it returned.

    The agent reports the facts in its own words, and a model can drop or add a
    detail on the way. The facts the writer and the code both rely on are the
    ones recorded here, straight from the lookup.
    """

    @tool("lookup_booking")
    def lookup_booking(query: str) -> str:
        """Look up one booking by its reference (e.g. NYL-8842) or by phone number.

        Pass only the booking reference or the customer's phone number.
        Returns the booking's facts, or "no booking found".
        """
        facts = booking_facts(find_booking(query, load_bookings()))
        result_holder["facts"] = facts
        trace("tool", tool="lookup_booking", query=query,
              found=facts != NO_BOOKING)
        return facts

    return lookup_booking


def build_agents(llm, result_holder: dict) -> dict[str, Agent]:
    clerk = Agent(
        role="Booking clerk",
        goal=(
            "Look up the customer's booking and report its facts exactly as the "
            "lookup returned them, or report that no booking was found."
        ),
        backstory=(
            "You work the dispatch desk. You have one tool, lookup_booking, and "
            "you use it with the booking reference if the message gives one, "
            "otherwise with the customer's phone number. You never add a detail "
            "the lookup did not return."
        ),
        llm=llm,
        tools=[clerk_tool(result_holder)],
        verbose=False,
        allow_delegation=False,
    )
    writer = Agent(
        role="Reply writer",
        goal=(
            "Write a polite reply of at most 80 words using only the booking "
            "facts you are given."
        ),
        backstory=(
            "You write to customers for a limousine company. You are warm and "
            "brief. You never invent a phone number, a price or a date. You never "
            "confirm a booking and you never promise a refund — anything that "
            "needs doing is passed to the team."
        ),
        llm=llm,
        tools=[],  # no tools on purpose: it cannot look anything up
        verbose=False,
        allow_delegation=False,
    )
    checker = Agent(
        role="Reply checker",
        goal=(
            "Check a drafted reply against the booking facts and the rules, and "
            "answer PASS or FAIL with reasons."
        ),
        backstory=(
            "You are a careful editor. You fail a reply that invents a phone "
            "number, a price or a date, that confirms a booking or promises a "
            "refund, or that runs over 80 words."
        ),
        llm=llm,
        tools=[],
        verbose=False,
        allow_delegation=False,
    )
    return {"clerk": clerk, "writer": writer, "checker": checker}


def clerk_task(agent: Agent, message: str) -> Task:
    return Task(
        description=(
            "Objective: find the booking this customer message refers to.\n\n"
            f"Customer message:\n{message}\n\n"
            "Use the lookup_booking tool. If the message contains a booking "
            "reference (like NYL-8842), look it up by that reference. If it does "
            "not, look it up by the phone number in the message. Look it up once.\n\n"
            "Report the facts the tool returned, copied exactly, and nothing "
            "else. If the tool returned \"" + NO_BOOKING + "\", report exactly "
            f"\"{NO_BOOKING}\"."
        ),
        expected_output=(
            "Either the booking's facts copied exactly as the lookup returned "
            "them, or exactly the words: no booking found"
        ),
        agent=agent,
    )


def _rules_block() -> str:
    return (
        "Rules:\n"
        f"- At most {checks.MAX_REPLY_WORDS} words.\n"
        "- Use only the booking facts above. Do not state a phone number, a "
        "price or a date that is not in them.\n"
        "- Do not confirm a booking and do not promise a refund. Say the team "
        "will follow up.\n"
        "- Polite, Singapore English, addressed to the customer."
    )


def writer_task(agent: Agent, message: str, intent: str, facts: str,
                previous: str | None, feedback: str | None, round_no: int) -> Task:
    revision = ""
    if previous is not None:
        revision = (
            f"\n\nYour previous draft, which the checker rejected:\n{previous}\n\n"
            f"The checker's reason:\n{feedback or 'no reason given'}\n\n"
            "Write a new draft that fixes that. Do not repeat the mistake."
        )
    return Task(
        description=(
            f"Objective: write the customer a reply (round {round_no}).\n\n"
            f"Customer message:\n{message}\n\n"
            f"What Jev decided this message is about: {intent}\n\n"
            f"Booking facts (the only facts you may use):\n{facts}\n\n"
            + _rules_block() + revision
        ),
        expected_output=(
            "The reply text only — no preamble, no notes, no quotation marks, "
            f"at most {checks.MAX_REPLY_WORDS} words."
        ),
        agent=agent,
    )


def checker_task(agent: Agent, message: str, facts: str, draft_task: Task) -> Task:
    return Task(
        description=(
            "Objective: check the drafted reply against the rules.\n\n"
            f"Original customer message:\n{message}\n\n"
            f"Booking facts:\n{facts}\n\n"
            "FAIL the draft if any of these is true:\n"
            "- it contains a phone number that is not in the booking facts;\n"
            "- it contains a price or amount that is not in the booking facts;\n"
            "- it contains a date or time that is not in the booking facts;\n"
            f"- it is longer than {checks.MAX_REPLY_WORDS} words;\n"
            "- it confirms a booking or promises a refund.\n\n"
            "Otherwise PASS."
        ),
        expected_output=(
            "The word PASS on its own if the draft is fine, or the word FAIL "
            "followed by a colon and the reasons."
        ),
        agent=agent,
        context=[draft_task],
    )


@contextlib.contextmanager
def _captured_outputs():
    """Every task's own answer, keyed by the Task object.

    Task.output survives the run, but this listener is the source when it is
    unset (a task that raised, or a crew that ended early). Both point at the
    same string in the normal case.
    """
    captured: dict[int, str] = {}

    def on_task_completed(source, event: TaskCompletedEvent) -> None:
        task = getattr(event, "task", None)
        if task is not None:
            captured[id(task)] = _text(getattr(event, "output", None))

    # scoped_handlers() yields nothing; handlers are registered with @on inside it.
    with crewai_event_bus.scoped_handlers():
        crewai_event_bus.on(TaskCompletedEvent)(on_task_completed)
        yield captured


def _output_of(task: Task, captured: dict[int, str]) -> str:
    return _text(task.output) or captured.get(id(task), "")


def run_round(llm, message: str, intent: str, facts: str, result_holder: dict,
              round_no: int, previous: str | None, feedback: str | None) -> tuple[str, str]:
    """One writer + checker round. Returns (draft, checker_verdict_text)."""
    agents = build_agents(llm, result_holder)
    draft_task = writer_task(agents["writer"], message, intent, facts,
                             previous, feedback, round_no)
    check_task = checker_task(agents["checker"], message, facts, draft_task)
    crew = Crew(
        agents=[agents["writer"], agents["checker"]],
        tasks=[draft_task, check_task],
        process=Process.sequential,
        verbose=False,
    )
    with _captured_outputs() as captured:
        crew.kickoff()

    return _output_of(draft_task, captured), _output_of(check_task, captured)


def _text(output) -> str:
    if output is None:
        return ""
    raw = getattr(output, "raw", None)
    if raw is not None:
        return str(raw).strip()
    return str(output).strip()


def route(settings, message: str) -> tuple[str, float] | None:
    """Jev's intent and confidence, or None when Jev cannot be asked."""
    import limo_jev

    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not key:
        return None
    try:
        answers = limo_jev.ask_jev(key, message, None, False, timeout=60.0)
    except limo_jev.JevError as exc:
        trace("router_error", message=str(exc)[:300])
        return None
    intent = answers["intent"]
    confidence = intent.confidence if intent.confidence is not None else 0.0
    return str(intent.value), float(confidence)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def emit_record(record: dict) -> None:
    print(json.dumps({"type": "record", **record}, ensure_ascii=False), flush=True)


def main() -> int:
    if crewai.__version__ != PINNED_CREWAI:
        print(
            f"error: crewai {crewai.__version__} is installed but this app pins "
            f"{PINNED_CREWAI}; reinstall from requirements.txt.",
            file=sys.stderr,
        )
        return 2

    settings = llm_settings()
    if settings is None:
        print("error: no LLM is configured (LLM_* or ANTHROPIC_*).", file=sys.stderr)
        return 2

    message = sys.stdin.read().strip()
    if not message:
        print("error: the message is empty.", file=sys.stderr)
        return 2
    if len(message) > MAX_MESSAGE_CHARS:
        print(f"error: the message is longer than {MAX_MESSAGE_CHARS} characters.",
              file=sys.stderr)
        return 2

    started = time.monotonic()

    # 1. Route.
    routed = route(settings, message)
    if routed is None:
        emit_record({
            "outcome": "staff decides",
            "reason": "Jev could not be asked, so no intent was decided.",
            "intent": None,
            "confidence": None,
            "facts": None,
            "reply": None,
            "rounds": [],
            "seconds": round(time.monotonic() - started, 1),
        })
        return 0
    intent, confidence = routed
    trace("route", intent=intent, confidence=round(confidence, 2),
          threshold=ROUTER_MIN_CONFIDENCE)

    if intent not in INTENTS:
        intent = "other"
    if confidence < ROUTER_MIN_CONFIDENCE:
        emit_record({
            "outcome": "staff decides",
            "reason": (
                f"Jev answered {intent} with confidence {confidence:.2f}, below "
                f"the {ROUTER_MIN_CONFIDENCE} threshold, so the crew did not draft."
            ),
            "intent": intent,
            "confidence": round(confidence, 3),
            "facts": None,
            "reply": None,
            "rounds": [],
            "seconds": round(time.monotonic() - started, 1),
        })
        return 0

    # 2. The clerk looks the booking up. Its tool records the exact facts.
    llm = build_llm(settings)
    holder: dict = {}
    agents = build_agents(llm, holder)
    lookup = clerk_task(agents["clerk"], message)
    trace("agent", role="Booking clerk", status="started")
    Crew(agents=[agents["clerk"]], tasks=[lookup], process=Process.sequential,
         verbose=False).kickoff()
    facts = holder.get("facts") or booking_facts(None)
    trace("agent", role="Booking clerk", status="done",
          found=facts != NO_BOOKING)
    emit_record({"phase": "clerk", "facts": facts, "intent": intent,
                 "confidence": round(confidence, 3)})

    # 3. Writer and checker, up to MAX_ROUNDS.
    rounds: list[dict] = []
    previous: str | None = None
    feedback: str | None = None
    reply: str | None = None
    for round_no in range(1, MAX_ROUNDS + 1):
        trace("round", round=round_no, of=MAX_ROUNDS, status="started")
        draft, verdict = run_round(llm, message, intent, facts, holder,
                                   round_no, previous, feedback)
        model_passed, model_reason = checks.parse_verdict(verdict)
        code_checks = checks.check_reply(draft, facts)
        code_passed = all(c.ok for c in code_checks)
        passed = model_passed and code_passed

        rounds.append({
            "round": round_no,
            "draft": draft,
            "verdict": verdict,
            "model_passed": model_passed,
            "code_passed": code_passed,
            "passed": passed,
            "checks": [
                {"key": c.key, "label": c.label, "ok": c.ok} for c in code_checks
            ],
        })
        trace("round", round=round_no, of=MAX_ROUNDS,
              status="passed" if passed else "failed",
              words=checks.word_count(draft),
              model_passed=model_passed, code_passed=code_passed)
        emit_record({"phase": "round", "round": round_no, "draft": draft,
                     "verdict": verdict, "passed": passed,
                     "checks": rounds[-1]["checks"]})

        if passed:
            reply = draft
            break
        previous = draft
        feedback = model_reason if not model_passed else "; ".join(
            c.label for c in code_checks if not c.ok
        )

    emit_record({
        "outcome": "pass" if reply is not None else "staff decides",
        "reason": (
            "the checker passed the draft and the code checks agreed"
            if reply is not None
            else f"no draft passed within {MAX_ROUNDS} rounds"
        ),
        "intent": intent,
        "confidence": round(confidence, 3),
        "facts": facts,
        "reply": reply,
        "rounds": [
            {k: v for k, v in r.items() if k != "draft"} for r in rounds
        ],
        "seconds": round(time.monotonic() - started, 1),
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())