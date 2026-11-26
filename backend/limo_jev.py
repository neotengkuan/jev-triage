#!/usr/bin/env python3
"""Nanyang Limousine — Jev traffic light for one customer message.

The state is one customer message (chat, WhatsApp or email) plus what the bot
already knows about the conversation: the previous assistant message, if
there was one, and whether a booking draft exists. Jev answers four typed
questions about that state in a single request; the rules below turn those
answers into a traffic light for the dispatcher.

    RED    staff now            urgency >= 3.5, or mood >= 1.5, or intent is complaint
    AMBER  staff check          see "Confidence gates" and "send_now bands" below
    GREEN  chatbot can handle   everything else

Send a booking only when send_now >= 0.80 AND a booking draft exists. A lone
"send" with nothing drafted is AMBER: the customer said send it, but there is
nothing to send, so a person should look.

The unsettled send_now band (0.30-0.80) applies only when a draft exists. With
no draft there is no send to hesitate over, so an unsettled read is GREEN and
the chatbot keeps collecting details.

Confidence gates. Only the answer that drives the action is gated at 0.70:

  * urgency — only when urgency >= 2.5, i.e. when the score is high enough to
    change what staff do. A shaky read of an easy, distant ride changes nothing.
  * intent — only when the complaint probability is material, because
    "complaint" is the one intent that changes who handles the message. If the
    message is confidently a booking rather than a fare question, nobody is
    routed differently and the confidence is ignored.
  * mood — never gated. Mood only matters through the RED threshold, and a
    low-confidence mood read has no separate action attached.

Every question, option, level and threshold lives at the top of this file, so
the whole decision is auditable in one place. Built against the TypeSafe/Jev
HTTP API (https://api.typesafe.ai/v1/systemone) with the standard library only,
so there is nothing to install.

Run it from your own terminal with the key exported in the environment:

    export TYPESAFE_API_KEY=...
    python3 scripts/limo_jev.py                  # the 11 built-in tests
    python3 scripts/limo_jev.py --message "发送"  # one message
    python3 scripts/limo_jev.py --message "发送" --draft   # one message, draft ready

With no options it runs the built-in tests, each with its own draft setting.
--message classifies a single message instead, with no previous assistant
message; --draft marks a complete booking draft as existing and is only
meaningful alongside --message.

The key is read only from TYPESAFE_API_KEY. It is never prompted for, never
written to a file, and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------
# Configuration — the whole decision, in one place.
# --------------------------------------------------------------------------

API_URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"
API_KEY_ENV = "TYPESAFE_API_KEY"

# Traffic-light thresholds.
RED_URGENCY = 3.5                  # urgency 0-4
RED_MOOD = 1.5                     # mood 0-2
MIN_CONFIDENCE = 0.70              # applies only to the gated answers below
URGENCY_CONFIDENCE_FLOOR = 2.5     # gate urgency confidence at or above this score
INTENT_COMPLAINT_CONTENDER = 0.25  # gate intent confidence when p(complaint) >= this
SEND_NOW_AMBER_LOW = 0.30          # below this: clearly not sending
SEND_NOW_THRESHOLD = 0.80          # at or above this, with a draft, the booking goes

# GREEN with no draft: there is nothing to send, so the chatbot's job depends on
# what the customer actually asked for. "complaint" never reaches here (it is
# RED); any intent not listed falls back to the default.
NO_DRAFT_ACTION: dict[str, str] = {
    "booking": "continue collecting details",
    "fare_question": "answer the fare question",
    "lost_item": "log the lost item for staff follow-up",
    "change_booking": "update the booking details",
    "driver_status": "check dispatch and tell the customer where the driver is",
}
NO_DRAFT_ACTION_DEFAULT = "continue the conversation"

# One request: all four questions share the same state and run in parallel.
# Question ids are for code only and are never sent to the model, so each
# question restates itself in full.
QUESTIONS: dict[str, dict[str, Any]] = {
    "intent": {
        "type": "choice",
        "instructions": "What does the customer want from the limousine company?",
        "criteria": {
            "booking": "The customer wants to book or reserve a car, or is giving ride details in order to book.",
            "change_booking": "The customer wants to change or cancel an existing booking.",
            "driver_status": "The customer asks where the driver or the car is, or whether it is on the way: the ride is due but no car has appeared, and they want to know its location or progress.",
            "fare_question": "The customer asks about a price, rate or charge, or asks for a quote. Asking a price is a fare_question even when the customer also mentions a ride.",
            "complaint": "The customer is complaining about the service, a driver, a charge or a past ride.",
            "lost_item": "The customer says they left or lost an item in the car and wants it back.",
            "other": "Any other message: general enquiry, thanks, greeting or small talk.",
        },
    },
    "urgency": {
        "type": "score",
        "instructions": "How soon does this customer's situation need attention?",
        "criteria": [
            "No rush: the ride is more than a week away, or the customer is only asking a question.",
            "Low: the ride is 2 to 7 days away.",
            "Normal: the ride is tomorrow.",
            "High: the ride is today, within the next few hours.",
            "Emergency: a passenger is waiting now, is stranded, or a driver has not arrived.",
        ],
    },
    "mood": {
        "type": "score",
        "instructions": "How upset is the customer?",
        "criteria": [
            "Calm: neutral or friendly, with no sign of frustration.",
            "Annoyed: impatient, mildly frustrated, or complaining about a delay.",
            "Angry: clearly angry or hostile, using strong language, or threatening to complain or leave a bad review.",
        ],
    },
    "send_now": {
        "type": "noul",
        "instructions": "Does the customer clearly tell the company to send, submit, confirm or book the ride now?",
        "criteria": {
            "true": "The customer clearly says to send it, submit it, confirm it or book it now, for example 'yes please send it', 'confirm my booking', or '发送'.",
            "false": "The customer only asks a price, gives ride details, asks to wait, or wants to check something first, for example 'send me the price first' or 'don't send yet'.",
        },
    },
}

# --------------------------------------------------------------------------
# Jev call
# --------------------------------------------------------------------------


class JevError(RuntimeError):
    """The API call failed. Never treated as an answer."""


@dataclass(frozen=True)
class Answer:
    """One Jev answer. Probabilities are empty for a Noul (it returns a number)."""

    value: Any
    confidence: float | None
    probabilities: dict[str, float] = field(default_factory=dict)


def build_state(
    message: str,
    previous_assistant_message: str | None = None,
    booking_draft_complete: bool = False,
) -> dict[str, Any]:
    """The state Jev sees: the message plus what the bot already knows."""
    state: dict[str, Any] = {
        "customer_message": message,
        "booking_draft_complete": bool(booking_draft_complete),
    }
    if previous_assistant_message:
        state["previous_assistant_message"] = previous_assistant_message
    return state


def _post(payload: dict[str, Any], key: str, timeout: float = 60.0) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "nanyang-limo-jev/1.1",
    }
    last: JevError | None = None
    for attempt in range(2):
        request = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            last = JevError(f"HTTP {exc.code} from Jev: {detail}")
            # 4xx other than rate limiting will not get better on a retry.
            if exc.code != 429 and exc.code < 500:
                raise last from None
        except urllib.error.URLError as exc:
            last = JevError(f"could not reach Jev: {exc.reason}")
        except json.JSONDecodeError as exc:
            last = JevError(f"Jev returned something that is not JSON: {exc}")
        if attempt == 0:
            time.sleep(1.5)
    assert last is not None
    raise last


def ask_jev(
    key: str,
    message: str,
    previous_assistant_message: str | None = None,
    booking_draft_complete: bool = False,
    timeout: float = 60.0,
) -> dict[str, Answer]:
    """Send one message and its four questions. Returns {name: Answer}.

    `timeout` is per attempt, not for the whole call: `_post` retries once, so the caller
    should expect up to 2 * timeout + 1.5 s. A server answering a browser request wants a
    much smaller number than the CLI's default.
    """
    state = build_state(message, previous_assistant_message, booking_draft_complete)
    raw = _post({"model": MODEL, "state": state, "questions": QUESTIONS}, key, timeout=timeout)
    answers = raw.get("answers")
    if not isinstance(answers, dict):
        raise JevError(f"no answers in Jev response: {json.dumps(raw)[:300]}")

    parsed: dict[str, Answer] = {}
    for name in QUESTIONS:
        answer = answers.get(name)
        if not isinstance(answer, dict):
            raise JevError(f"Jev did not answer {name!r}")
        try:
            kind = answer.get("type")
            if kind == "choice":
                parsed[name] = Answer(
                    value=str(answer["choice"]),
                    confidence=float(answer["confidence"]),
                    probabilities={
                        str(k): float(v) for k, v in (answer.get("probabilities") or {}).items()
                    },
                )
            elif kind == "score":
                parsed[name] = Answer(
                    value=float(answer["score"]),
                    confidence=float(answer["confidence"]),
                    probabilities={
                        str(k): float(v) for k, v in (answer.get("probabilities") or {}).items()
                    },
                )
            elif kind == "noul":
                # A Noul answer carries no confidence: the probability itself is
                # the only signal, which is why the 0.30-0.80 band exists.
                parsed[name] = Answer(value=float(answer["noul"]), confidence=None)
            else:
                raise KeyError("type")
        except (KeyError, TypeError, ValueError) as exc:
            raise JevError(f"unreadable answer for {name!r}: {answer!r}") from exc
    return parsed


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------


def classify(
    answers: dict[str, Answer], booking_draft_complete: bool
) -> tuple[str, str]:
    """Turn Jev's answers into (light, reason). Pure function, no I/O."""
    intent = answers["intent"]
    urgency = answers["urgency"]
    mood = answers["mood"]
    send_now = answers["send_now"].value
    urgency_score = float(urgency.value)
    mood_score = float(mood.value)

    # RED first: an uncertain complaint still goes to staff.
    red: list[str] = []
    if urgency_score >= RED_URGENCY:
        red.append(f"urgency {urgency_score:.1f} >= {RED_URGENCY}")
    if mood_score >= RED_MOOD:
        red.append(f"mood {mood_score:.1f} >= {RED_MOOD}")
    if intent.value == "complaint":
        red.append("intent is complaint")
    if red:
        return "RED", "staff now: " + "; ".join(red)

    amber: list[str] = []

    # Urgency confidence matters only where urgency is high enough to change
    # what staff do.
    if (
        urgency_score >= URGENCY_CONFIDENCE_FLOOR
        and urgency.confidence is not None
        and urgency.confidence < MIN_CONFIDENCE
    ):
        amber.append(
            f"urgency {urgency_score:.1f} at or above {URGENCY_CONFIDENCE_FLOOR} "
            f"but confidence {urgency.confidence:.2f} < {MIN_CONFIDENCE:.2f}"
        )

    # Intent confidence matters only when the answer could still be a
    # complaint, the one intent that changes who handles the message.
    p_complaint = intent.probabilities.get("complaint", 0.0)
    if (
        p_complaint >= INTENT_COMPLAINT_CONTENDER
        and intent.confidence is not None
        and intent.confidence < MIN_CONFIDENCE
    ):
        amber.append(
            f"intent could be complaint (p={p_complaint:.2f}) "
            f"but confidence {intent.confidence:.2f} < {MIN_CONFIDENCE:.2f}"
        )

    # send_now bands. The band is half-open: 0.30 <= send_now < 0.80 is
    # unsettled, exactly 0.80 clears it. It only applies when there is a draft
    # to send; with no draft, an unsettled read has no action to hesitate over.
    if booking_draft_complete and SEND_NOW_AMBER_LOW <= send_now < SEND_NOW_THRESHOLD:
        amber.append(
            f"send_now {send_now:.2f} unsettled "
            f"({SEND_NOW_AMBER_LOW:.2f}-{SEND_NOW_THRESHOLD:.2f})"
        )
    # A confident "send" is only actionable if there is something to send.
    if send_now >= SEND_NOW_THRESHOLD and not booking_draft_complete:
        amber.append(
            f"customer wants to send (send_now {send_now:.2f}) but no booking draft exists"
        )

    if amber:
        return "AMBER", "staff check: " + "; ".join(amber)

    if send_now >= SEND_NOW_THRESHOLD and booking_draft_complete:
        return "GREEN", f"chatbot can handle: reply and send the booking (send_now {send_now:.2f})"
    if not booking_draft_complete:
        action = NO_DRAFT_ACTION.get(str(intent.value), NO_DRAFT_ACTION_DEFAULT)
        return "GREEN", f"chatbot can handle: {action} (no draft; send_now {send_now:.2f})"
    return "GREEN", f"chatbot can handle: reply only, do not send a booking (send_now {send_now:.2f})"


# --------------------------------------------------------------------------
# Test messages
# --------------------------------------------------------------------------

# Each case: message, plus what the bot already knows. booking_draft_complete
# means a booking summary is drafted and ready to send; previous_assistant_message
# is what the bot said last, which is what a bare "send" is answering.
DRAFT_PROMPT = "Shall I send your booking: Changi T3 to Marina Bay Sands, 9am tomorrow, Alphard?"

TEST_CASES: list[dict[str, Any]] = [
    # 1  email   — price question about a ride over a month away
    {"message": "How much to the airport next month?"},
    # 2  WhatsApp — asks for a price before deciding, so nothing to send yet
    {"message": "Send me the price first before I decide"},
    # 3  WhatsApp — answering the draft prompt, clearly wants it sent
    {
        "message": "Yes please send it",
        "previous_assistant_message": DRAFT_PROMPT,
        "booking_draft_complete": True,
    },
    # 4  chat    — draft is ready, but the customer holds it
    {
        "message": "Don't send yet, I need to check with my wife",
        "previous_assistant_message": DRAFT_PROMPT,
        "booking_draft_complete": True,
    },
    # 5  WhatsApp — "send", answering the draft prompt
    {
        "message": "发送",
        "previous_assistant_message": DRAFT_PROMPT,
        "booking_draft_complete": True,
    },
    # 6  WhatsApp — lone "send" with nothing drafted
    {"message": "发送"},
    # 7  WhatsApp — passenger stranded at the airport, driver missing
    {"message": "My flight landed and the driver isn't here!"},
    # 8  WhatsApp — wants a booking for tomorrow morning, gives details, no "confirm"
    {"message": "你好，我想预订明天早上7点从樟宜机场到市中心的七座车。"},
    # 9  chat    — driver 40 minutes late, threatening to complain
    {"message": "司机迟到40分钟了，你们到底怎么回事？再不来我就投诉！"},
    # 10 email   — item left in the car yesterday
    {"message": "Hi, I left my umbrella in the car yesterday, can I get it back?"},
    # 11 chat    — wants Friday's booking moved to Saturday
    {"message": "请把我周五的预订改到周六下午三点。"},
]


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def _excerpt(message: str, limit: int = 34) -> str:
    text = " ".join(message.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _conf(value: float | None) -> str:
    return "--" if value is None else f"{value:.2f}"


def format_line(
    index: int,
    message: str,
    answers: dict[str, Answer],
    light: str,
    reason: str,
    booking_draft_complete: bool,
) -> str:
    intent = answers["intent"]
    urgency = answers["urgency"]
    mood = answers["mood"]
    send_now = answers["send_now"].value
    return (
        f"{index:>2}  {intent.value:<14}{_conf(intent.confidence)}  "
        f"{float(urgency.value):>4.1f}({_conf(urgency.confidence)})  "
        f"{float(mood.value):>4.1f}({_conf(mood.confidence)})  "
        f"{send_now:>4.2f}  {'yes' if booking_draft_complete else 'no ':<3}  "
        f"{light:<5}  {reason}   | {_excerpt(message)}"
    )


def _header() -> str:
    return (
        f"{'#':>2}  {'intent':<14}{'conf':<4}  "
        f"{'urg.':>4} {'conf':<6}  "
        f"{'mood':>4} {'conf':<6}  "
        f"{'send':>4}  {'draft':<3}  "
        f"{'light':<5}  reason"
    )


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="limo_jev.py",
        description=(
            "Classify one Nanyang Limousine customer message with Jev and print its "
            "traffic light. With no options, runs the built-in test cases."
        ),
    )
    parser.add_argument(
        "--message",
        metavar="TEXT",
        help="classify just this message instead of running the built-in tests",
    )
    parser.add_argument(
        "--draft",
        action="store_true",
        help=(
            "treat a complete booking draft as existing; only meaningful with "
            "--message (the test cases carry their own draft setting)"
        ),
    )
    return parser


def classify_one(key: str, message: str, draft: bool) -> int:
    """Classify a single message from the command line and print it."""
    print(f"Nanyang Limousine — Jev triage of 1 message (model: {MODEL})")
    print(f"booking draft complete: {'yes' if draft else 'no'}")
    print("RED = staff now   AMBER = staff check   GREEN = chatbot can handle")
    print()
    print(_header())
    try:
        answers = ask_jev(key, message, None, draft)
    except JevError as exc:
        print(f" 1  ERROR  {exc}   | {_excerpt(message)}", file=sys.stderr)
        return 1
    light, reason = classify(answers, draft)
    print(format_line(1, message, answers, light, reason, draft))
    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    if args.draft and args.message is None:
        print(
            "--draft only applies with --message; the built-in tests carry their own "
            "draft setting, so run with no options to use those.",
            file=sys.stderr,
        )
        return 2

    if args.message is not None and not args.message.strip():
        print("--message was empty; nothing to classify.", file=sys.stderr)
        return 2

    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        print(
            f"{API_KEY_ENV} is not set, so there is nothing to ask Jev with.\n"
            f"Export it in your terminal and run again:\n\n"
            f"    export {API_KEY_ENV}=...\n"
            f"    python3 {os.path.basename(__file__)}\n",
            file=sys.stderr,
        )
        return 2

    if args.message is not None:
        return classify_one(key, args.message, args.draft)

    print(f"Nanyang Limousine — Jev triage of {len(TEST_CASES)} test messages (model: {MODEL})")
    print("RED = staff now   AMBER = staff check   GREEN = chatbot can handle")
    print(
        "conf is shown for every answer; only urgency >= 2.5 and a complaint-contending "
        "intent are gated at 0.70."
    )
    print()
    print(_header())

    failures = 0
    for index, case in enumerate(TEST_CASES, 1):
        message = case["message"]
        previous = case.get("previous_assistant_message")
        draft = bool(case.get("booking_draft_complete", False))
        try:
            answers = ask_jev(key, message, previous, draft)
        except JevError as exc:
            failures += 1
            print(f"{index:>2}  ERROR  {exc}   | {_excerpt(message)}")
            continue
        light, reason = classify(answers, draft)
        print(format_line(index, message, answers, light, reason, draft))

    print()
    if failures:
        print(f"{failures} of {len(TEST_CASES)} messages could not be classified.", file=sys.stderr)
        return 1
    print(f"{len(TEST_CASES)} messages classified.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))