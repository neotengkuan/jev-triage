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
import re
import sys

# Before crewai is imported: otherwise every verbose run traces to
# telemetry.crewai.com and checks PyPI. Same settings as crew.py.
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_VERSION_CHECK", "true")

import contextlib  # noqa: E402
import datetime  # noqa: E402
import time  # noqa: E402

import crewai  # noqa: E402
from crewai import Agent, Crew, LLM, Process, Task  # noqa: E402
from crewai.events.event_bus import crewai_event_bus  # noqa: E402
from crewai.events.types.task_events import TaskCompletedEvent  # noqa: E402
from crewai.tools import tool  # noqa: E402

import checks  # noqa: E402
from fanout import find_phones, llm_settings  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from decimal import Decimal  # noqa: E402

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


# Where the clerk's bookings come from. "sample" is the made-up file above; "live" asks the booking app
# (nanyanglimousine-substrait, backend/triage_feed.py) over the server's private network. The page's
# Sample / Live switch sets TRIAGE_BOOKINGS for one run; the live rows have the sample file's exact shape.
SOURCE_ENV = "TRIAGE_BOOKINGS"
LIVE_URL_ENV = "TRIAGE_LIVE_URL"
LIVE_TOKEN_ENV = "CREW_LOOKUP_TOKEN"
_live_cache: list[dict] | None = None


def bookings_source() -> str:
    return "live" if os.environ.get(SOURCE_ENV, "").strip().lower() == "live" else "sample"


def live_configured() -> bool:
    return bool(os.environ.get(LIVE_URL_ENV, "").strip() and os.environ.get(LIVE_TOKEN_ENV, "").strip())


def load_live_bookings(timeout: float = 10.0) -> list[dict]:
    """The booking app's recent bookings, once per run. Raises RuntimeError rather than guessing."""
    global _live_cache
    if _live_cache is not None:
        return _live_cache
    import urllib.request

    url = os.environ.get(LIVE_URL_ENV, "").strip()
    token = os.environ.get(LIVE_TOKEN_ENV, "").strip()
    if not (url and token):
        raise RuntimeError("live bookings are not configured (TRIAGE_LIVE_URL, CREW_LOOKUP_TOKEN)")
    request = urllib.request.Request(url, headers={"X-Crew-Token": token, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed internal URL
            data = json.load(response)
    except Exception as exc:  # noqa: BLE001 - any failure means "no live data", said plainly
        raise RuntimeError(f"the booking app did not answer ({type(exc).__name__})") from exc
    rows = data.get("bookings") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise RuntimeError("the booking app sent an unexpected answer")
    _live_cache = [r for r in rows if isinstance(r, dict)]
    return _live_cache


def load_bookings(path: str = BOOKINGS_PATH) -> list[dict]:
    if path == BOOKINGS_PATH and bookings_source() == "live":
        return load_live_bookings()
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
# The booking path — a NEW booking, so the clerk must not look one up.
# --------------------------------------------------------------------------
#
# A "booking" message is someone asking to book a ride they do not have yet.
# Looking up an existing booking for it would be answering a different question.
# Instead the clerk reads the message and reports which of the details are
# present and which are missing; the writer asks only for the missing ones.
#
# The exception the spec calls out: a "booking" message that quotes an existing
# reference is not a new booking at all — that booking already exists, and the
# reply says so and asks whether to change it or start a new one.

# (key, the label shown to the customer). The order is the order asked in.
BOOKING_DETAILS: tuple[tuple[str, str], ...] = (
    ("name", "name"),
    ("contact", "contact number"),
    ("date", "travel date"),
    ("pickup_time", "pickup time"),
    ("pickup_address", "pickup address"),
    ("dropoff_address", "drop-off address"),
    ("passengers", "number of passengers"),
)

_ROUTE_HINT = re.compile(
    r"\bfrom\s+(?P<a>[^,.;!?]+?)\s+to\s+(?P<b>[^,.;!?]+)",
    re.IGNORECASE,
)

# A place as people write it: a capitalised name, or one of the places this
# operator actually drives to. `(?-i:...)` is needed inside the case-insensitive
# patterns below — under re.IGNORECASE a bare [A-Z] matches any letter, which
# would read "to book a car" as a drop-off.
_PLACE_WORD = (
    r"(?-i:[A-Z][a-z]+(?:[ -][A-Z]?[a-z]+)*)"
    r"|(?:the\s+airport|airport|changi|jewel|sentosa|orchard|raffles|"
    r"marina\s+bay\s+sands|fullerton|shangri-la|novotel|hotel|terminal\s+\d|"
    r"cbd|downtown\s+core)"
)
# The route is delimited by a word, so a greedy multi-word place stops at the
# first " to ". Requiring the connector first is what keeps it honest.
_PICKUP_ONLY = re.compile(
    rf"\b(?:from|pick\s*-?\s*up\s+at|pickup\s+at|"
    rf"collect(?:ed)?\s+(?:me\s+)?(?:from|at)|pick\s+me\s+up\s+(?:from|at))\s+"
    rf"(?P<a>{_PLACE_WORD})",
    re.IGNORECASE,
)
_DROPOFF_ONLY = re.compile(
    rf"\b(?:to|drop\s*-?\s*off\s+at|dropoff\s+at|going\s+to|heading\s+to)\s+"
    rf"(?P<b>{_PLACE_WORD})",
    re.IGNORECASE,
)

_PASSENGER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_PASSENGERS = re.compile(
    r"\b(?:for\s+)?(\d{1,2})\s*(?:passengers?|people|persons?|pax|adults?)\b"
    r"|\b(one|two|three|four|five|six|seven|eight|nine|ten)\s*(?:passengers?|people|persons?|adults?)\b",
    re.IGNORECASE,
)

_PICKUP_TIME = re.compile(
    r"\b(?:at\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b",
    re.IGNORECASE,
)
_DATE_WORDS = re.compile(
    r"\b(?:today|tonight|tomorrow|this\s+(?:morning|afternoon|evening|week|weekend))"
    r"|\b(?:mon|tue|wed|thu|fri|sat|sun)(?:day|sday|nesday|rsday|urday)?\b"
    r"|\bnext\s+(?:week|weekend)\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}\b"
    r"|\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    re.IGNORECASE,
)
_TIMED_DATE_WORDS = re.compile(
    r"\b(?:today|tonight|tomorrow)\b|\bthis\s+(?:morning|afternoon|evening)\b"
    r"|\b(?:mon|tue|wed|thu|fri|sat|sun)(?:day|sday|nesday|rsday|urday)?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
    re.IGNORECASE,
)

_CONTACT = re.compile(r"\+\d[\d\s()-]{6,}\d|\b[689]\d{3}\s?\d{4}\b")
_CAR_TYPE = re.compile(
    r"\b(?:alphard|vellfire|mercedes|s-class|e-class|bmw|mpv|saloon|sedan|"
    r"seven-seater|7-seater|six-seater|6-seater|estate)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BookingDetail:
    key: str
    label: str
    present: bool


@dataclass(frozen=True)
class BookingPlan:
    """What the clerk found in a message that asks for a new booking.

    `referred` is set when the message quotes a reference for a booking that
    already exists — the one case where a "booking" message is not a new booking.
    """

    details: list[BookingDetail]
    referred: dict | None

    @property
    def missing(self) -> list[BookingDetail]:
        return [d for d in self.details if not d.present]

    @property
    def present(self) -> list[BookingDetail]:
        return [d for d in self.details if d.present]


def assess_booking(message: str, bookings: list[dict]) -> BookingPlan:
    """Which details a new-booking message already has, and which it lacks."""
    text = message or ""
    found_ref = re_find_reference(text, bookings)

    present: dict[str, bool] = {}

    # Name: an explicit "my name is X" / "this is X", or a signature-style
    # introduction. A reference's passenger name is not the sender's word.
    present["name"] = name_in_message(text)

    present["contact"] = bool(_CONTACT.search(text))

    present["date"] = bool(_DATE_WORDS.search(text))
    # A pickup time needs a clock time, or a date word that is already a moment
    # ("tomorrow", "Friday morning"). "27 Nov 2026" with no time is a date only.
    has_clock = re.search(r"\b\d{1,2}[:.]\d{2}\s*(?:am|pm)?\b", text, re.IGNORECASE) \
        or re.search(r"\b\d{1,2}\s*(?:am|pm)\b", text, re.IGNORECASE)
    present["pickup_time"] = bool(has_clock or _TIMED_DATE_WORDS.search(text))

    # Pickup and drop-off: an explicit route ("from A to B"), or one of the two
    # named on its own ("from Changi", "to the airport", "drop-off at Jewel").
    route = _ROUTE_HINT.search(text)
    if route:
        present["pickup_address"] = True
        present["dropoff_address"] = True
    else:
        present["pickup_address"] = bool(_PICKUP_ONLY.search(text))
        present["dropoff_address"] = bool(_DROPOFF_ONLY.search(text))

    present["passengers"] = bool(_PASSENGERS.search(text))

    details = [
        BookingDetail(key, label, present[key]) for key, label in BOOKING_DETAILS
    ]
    return BookingPlan(details=details, referred=found_ref)


def name_in_message(text: str) -> bool:
    """Whether the sender gave their name.

    "My name is Alice Wong", "This is Alice", "It's Alice speaking", and the
    signature form "Alice Wong here" all count. The first letter is matched in
    either case: people type "my name is alice" as often as "My name is Alice".
    """
    if re.search(
        r"\b(?:my\s+name\s+is|this\s+is|i\s+am|i'm|it'?s|it\s+is)\s+"
        r"[A-Za-z][a-z]+(?:\s+[A-Za-z][a-z]+){0,2}\b",
        text,
        re.IGNORECASE,
    ):
        return True
    # "Tan Wei Ming here" / "Priya speaking"
    return bool(re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\s+(?:here|speaking)\b", text))


def plan_facts(plan: BookingPlan) -> str:
    """The clerk's answer for a new-booking message."""
    lines = [
        "Details present: " + (", ".join(d.label for d in plan.present) or "none"),
        "Details missing: " + (", ".join(d.label for d in plan.missing) or "none"),
    ]
    if plan.referred is not None:
        lines.append("")
        lines.append(
            "The message quotes an existing booking reference. "
            "That booking already exists:"
        )
        lines.append(booking_facts(plan.referred))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Privacy — a reference alone does not prove who is writing
# --------------------------------------------------------------------------
#
# Anyone can type "NYL-8842". The booking's details and the passenger's name
# are only for someone who has shown they are that passenger, which here means
# a phone number in the message that matches the booking's. Short of that the
# reply may acknowledge that the reference exists and ask what is wanted, and
# nothing else.


def _digits(text: str) -> str:
    return "".join(c for c in (text or "") if c.isdigit())


def phone_matches_booking(message: str, booking: dict) -> bool:
    """Whether the message carries the booking's own phone number."""
    booked = _digits(booking.get("phone", ""))
    if len(booked) < 8:
        return False
    for found in find_phones(message or ""):
        got = _digits(found)
        if got and (booked.endswith(got[-8:]) or got.endswith(booked[-8:])):
            return True
    return False


def verify_reference(message: str, booking: dict) -> dict:
    """The facts to give, or a locked-down answer, for a quoted reference."""
    if phone_matches_booking(message, booking):
        return {"verified": True, "facts": booking_facts(booking)}
    return {
        "verified": False,
        "facts": (
            "The message quotes booking reference "
            f"{booking.get('reference', '')}, which exists.\n"
            "The sender's phone number does not match the booking's, so no "
            "booking details and no passenger name may be given.\n"
            "Say only that the reference exists, and ask whether they want to "
            "change it or make a new booking. Ask for the contact number on the "
            "booking so the team can verify."
        ),
    }


# --------------------------------------------------------------------------
# Driver status — a flight number and today's date can identify a booking
# --------------------------------------------------------------------------

_FLIGHT_CANDIDATES = (
    re.compile(r"\b([A-Z]{2})\s?(\d{1,4})\b"),           # SQ 638, MH611
    re.compile(r"\b([A-Z]\d)\s?(\d{1,4})\b"),            # TR808, 3K 123
)


def flight_numbers(message: str) -> list[tuple[str, str]]:
    """Airline-and-number pairs found in a message, normalised to "SQ 638"."""
    found: list[tuple[str, str]] = []
    text = message or ""
    taken: list[tuple[int, int]] = []
    for pattern in _FLIGHT_CANDIDATES:
        for match in pattern.finditer(text):
            if any(start <= match.start() < end for start, end in taken):
                continue
            taken.append((match.start(), match.end()))
            found.append((match.group(1).upper(), match.group(2)))
    return found


def _booking_flight(booking: dict) -> tuple[str, str] | None:
    raw = (booking.get("flight_number") or "").strip().upper().replace(" ", "")
    match = re.fullmatch(r"([A-Z]{2}|[A-Z]\d)(\d{1,4})", raw)
    return (match.group(1), match.group(2)) if match else None


def _booking_date(booking: dict):
    """The booking's pickup date as a date, from "Fri 27 Nov 2026, 06:15"."""
    text = booking.get("pickup_time") or ""
    match = re.search(r"(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(\d{4})", text)
    if not match:
        return None
    months = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    month = months.get(match.group(2)[:3].lower())
    if month is None:
        return None
    try:
        return datetime.date(int(match.group(3)), month, int(match.group(1)))
    except ValueError:
        return None


def find_by_flight(
    message: str, bookings: list[dict], today: "datetime.date"
) -> dict | None:
    """The one active booking matching the message's flight number and today.

    Exactly one, or nothing: two bookings on the same flight today is no match,
    because the crew must not pick which passenger is writing.
    """
    flights = flight_numbers(message)
    if not flights:
        return None
    matches = []
    for booking in bookings:
        if booking.get("status") != "active":
            continue
        booking_flight = _booking_flight(booking)
        if booking_flight is None or booking_flight not in flights:
            continue
        if _booking_date(booking) != today:
            continue
        matches.append(booking)
    return matches[0] if len(matches) == 1 else None


# --------------------------------------------------------------------------
# Fares — quoted only from data/fares.json
# --------------------------------------------------------------------------

FARES_PATH = os.path.join(HERE, "data", "fares.json")


def load_fares(path: str = FARES_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_FARE_ROUTES: tuple[tuple[str, re.Pattern], ...] = (
    ("airport_sentosa", re.compile(
        r"\bairport\b.*\bsentosa\b|\bsentosa\b.*\bairport\b", re.IGNORECASE)),
    ("city_hourly", re.compile(
        r"\b(?:per|an|by\s+the|each)\s+hour\b|\bhourly\b|\bhourly\s+hire\b"
        r"|\bhire\s+(?:for|by)\s+(?:the\s+)?hour\b", re.IGNORECASE)),
    ("airport_city", re.compile(
        r"\bairport\b", re.IGNORECASE)),
)

# What the customer called the car, and the table's name for it. The template's
# two cars plus the two the table has that the bookings do not.
_FARE_CARS: tuple[tuple[str, re.Pattern], ...] = (
    ("Mercedes V-Class", re.compile(r"v[\s-]?class|vito", re.IGNORECASE)),
    ("Vellfire", re.compile(r"\bvellfire\b", re.IGNORECASE)),
    ("Alphard", re.compile(r"\balphard\b", re.IGNORECASE)),
)


def fare_route(message: str) -> str | None:
    for key, pattern in _FARE_ROUTES:
        if pattern.search(message or ""):
            return key
    return None


def fare_car(message: str) -> str | None:
    for name, pattern in _FARE_CARS:
        if pattern.search(message or ""):
            return name
    return None


def fare_quote(message: str, table: dict) -> dict:
    """What the table can say about this message, and what it cannot.

    Returns {"route", "car", "amount", "label", "basis"} on a match, and the
    same shape with amount None when either is missing — in which case staff
    quote, because a guessed fare is worse than no fare.
    """
    route = fare_route(message)
    car = fare_car(message)
    quote = {
        "route": route,
        "car": car,
        "amount": None,
        "label": None,
        "basis": None,
    }
    if route is None or car is None:
        return quote
    amount = (table.get("fares", {}).get(route, {}) or {}).get(car)
    if amount is None:
        return quote
    meta = (table.get("routes", {}) or {}).get(route, {}) or {}
    quote.update(
        amount=f"{Decimal(str(amount)):.2f}",
        label=meta.get("label"),
        basis=meta.get("basis"),
    )
    return quote


# --------------------------------------------------------------------------
# Live quote (6 Dec 2026): the chatbot's own price engine — knowledge.json prices and
# Google road distance — through its POST /quote (CHAT_API_URL + CHAT_API_KEY, already in
# the booking app's app.env). The made-up table above is only the fallback.
# --------------------------------------------------------------------------

QUOTE_URL_ENV = "CHAT_API_URL"
QUOTE_KEY_ENV = "CHAT_API_KEY"

# The chatbot's own "from X to Y" pattern (app/main.py ROUTE_EN / ROUTE_ZH).
_ROUTE_EN = re.compile(r"\bfrom\s+(.+?)\s+to\s+(.+?)(?:[?.!]|$)", re.IGNORECASE)
_ROUTE_ZH = re.compile(r"从(.+?)到(.+?)(?:[？?。！!]|多少|价格|$)")
# Words after the destination that are not part of the place.
_ROUTE_TAIL = re.compile(
    r",|，|\s+(?:tomorrow|today|tonight|on|at|for|with|in\s+an?|by|using|this|next|around|about)\b"
    r"|\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|明天|今天|后天|早上|上午|中午|下午|晚上|凌晨|\d+\s*[位人]",
    re.IGNORECASE)
_ORIGIN_TAIL = re.compile(r"\s+(?:in\s+an?|by|using)\s+.*$", re.IGNORECASE)


def route_from_text(message: str) -> tuple[str, list[str]] | None:
    m = _ROUTE_EN.search(message or "") or _ROUTE_ZH.search(message or "")
    if not m:
        return None
    origin = _ORIGIN_TAIL.sub("", m.group(1)).strip()
    rest = _ROUTE_TAIL.split(m.group(2), maxsplit=1)[0]
    stops = [x.strip() for x in re.split(r"\s+(?:then|and then)\s+|然后|再到", rest) if x.strip()]
    return (origin, stops) if origin and stops else None


def quote_configured() -> bool:
    return bool(os.environ.get(QUOTE_URL_ENV, "").strip() and os.environ.get(QUOTE_KEY_ENV, "").strip())


def live_fare_quote(message: str, timeout: float = 25.0) -> dict | None:
    """The chatbot's real quote for this message, or None (not configured, no route, no answer)."""
    route = route_from_text(message)
    if route is None or not quote_configured():
        return None
    import urllib.request

    car = fare_car(message)
    vehicle = "mercedes_v_series" if car == "Mercedes V-Class" else "toyota_alphard_vellfire"
    body = json.dumps({"origin": route[0], "destinations": route[1], "vehicle": vehicle}).encode()
    url = os.environ[QUOTE_URL_ENV].strip().rstrip("/") + "/quote"
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "x-api-key": os.environ[QUOTE_KEY_ENV].strip()})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed URL
            data = json.load(response)
    except Exception:  # noqa: BLE001 - no live quote: fall back to the table / staff quote
        return None
    if not isinstance(data, dict) or data.get("total_sgd") is None:
        return None
    return {
        "route": " → ".join([route[0], *route[1]]),
        "car": "Mercedes V-Class" if car == "Mercedes V-Class" else "Toyota Alphard / Vellfire",
        "amount": f"{Decimal(str(data['total_sgd'])):.2f}",
        "label": " → ".join([route[0], *route[1]]),
        "basis": "per trip",
        "live": True,
        "service": data.get("service"),
        "km": round(sum(float(k) for k in (data.get("legs_km") or [])), 1),
        "lines": [{"item": str(x.get("item")), "sgd": f"{Decimal(str(x.get('sgd'))):.2f}"}
                  for x in (data.get("lines") or []) if isinstance(x, dict)],
    }


def live_fare_facts(quote: dict) -> str:
    service = (quote.get("service") or "").replace("_", " ")
    rows = "\n".join(f"- {x['item']}: S${x['sgd']}" for x in quote["lines"])
    return (
        f"Live quote from Nanyang Limousine's price list and Google road distance: "
        f"{quote['route']}, about {quote['km']:g} km, {quote['car']}"
        f"{', ' + service if service else ''}.\n{rows}\nTotal: S${quote['amount']} per trip.\n"
        "Extras are added only if they apply: midnight surcharge (11 pm to 7 am), Meet & Greet, "
        "child seats, extra luggage. The final fare is confirmed on booking."
    )


def fare_for(message: str) -> tuple[dict, str]:
    """The fare and the clerk's facts: the live quote when possible, else the table."""
    live = live_fare_quote(message)
    if live is not None:
        return live, live_fare_facts(live)
    table = load_fares()
    quote = fare_quote(message, table)
    return quote, fare_facts(quote, table)


def fare_facts(quote: dict, table: dict) -> str:
    """The clerk's answer for a fare question: the table row, or that it has none."""
    currency = table.get("currency", "SGD")
    if quote["amount"] is not None:
        return (
            f"Fare table: {quote['label']}, {quote['car']}, "
            f"from {currency} {quote['amount']} {quote['basis']}.\n"
            "This is a starting price from the fare table. The final fare is "
            "confirmed on booking."
        )
    missing = []
    if quote["route"] is None:
        missing.append("route")
    if quote["car"] is None:
        missing.append("car type")
    return (
        "The fare table has no price for this request "
        f"(missing or unmatched: {', '.join(missing) or 'route and car'}).\n"
        "Do not state any price. Say that our staff will quote."
    )


# --------------------------------------------------------------------------
# A complaint about a pickup that has not happened yet
# --------------------------------------------------------------------------


def singapore_now():
    """The current time in Singapore, whatever the container's clock is set to."""
    try:
        from zoneinfo import ZoneInfo

        return datetime.datetime.now(ZoneInfo("Asia/Singapore"))
    except Exception:  # noqa: BLE001 - no tzdata in a slim image
        return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))


_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_PICKUP_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", re.IGNORECASE)


def booking_pickup(booking: dict, now: datetime.datetime) -> datetime.datetime | None:
    """The booking's pickup as a Singapore datetime, or None if it has none."""
    text = booking.get("pickup_time") or ""
    date_match = re.search(r"(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(\d{4})", text)
    if not date_match:
        return None
    month = _MONTHS.get(date_match.group(2)[:3].lower())
    if month is None:
        return None
    clock = _PICKUP_CLOCK.search(text)
    if not clock:
        return None
    hour, minute = int(clock.group(1)), int(clock.group(2))
    meridiem = (clock.group(3) or "").lower()
    if meridiem == "pm" and hour < 12:
        hour += 12
    if meridiem == "am" and hour == 12:
        hour = 0
    try:
        return datetime.datetime(
            int(date_match.group(3)), month, int(date_match.group(1)),
            hour, minute, tzinfo=now.tzinfo,
        )
    except ValueError:
        return None


def pickup_still_ahead(booking: dict, now: datetime.datetime) -> bool | None:
    """True when the booking's pickup is in the future, None when unknown."""
    pickup = booking_pickup(booking, now)
    return None if pickup is None else pickup > now


# --------------------------------------------------------------------------
# Hand-off — who the customer has to give a name and number to
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Handoff:
    """What the writer must ask for beyond the facts.

    `missing` holds the labels of the details no source supplies; `extra` holds
    the asks an intent adds on top (a trip date, where an item was left, ...).
    """

    missing: list[str]
    extra: list[str] = field(default_factory=list)

    @property
    def labels(self) -> list[str]:
        return self.missing + self.extra


_CONTACT_ASK = "contact number"
_NAME_ASK = "name"


def handoff_for(
    intent: str,
    message: str,
    booking: dict | None,
    verified: bool,
) -> Handoff:
    """The asks a reply needs, given what the customer already gave.

    The rule the spec sets: a reply that hands off to staff must ask for a name
    and a contact number if neither the message nor the booking provides one.
    Here the booking only counts when the sender has actually shown they are
    that passenger — an unverified reference is not proof of a name or a phone.
    """
    have_name = name_in_message(message) or (
        verified and bool(booking and booking.get("passenger"))
    )
    have_contact = bool(find_phones(message)) or (
        verified and bool(booking and booking.get("phone"))
    )

    missing: list[str] = []
    if not have_name:
        missing.append(_NAME_ASK)
    if not have_contact:
        missing.append(_CONTACT_ASK)

    extra: list[str] = []
    if intent == "lost_item" and booking is None:
        extra += ["trip date and time or booking reference",
                  "where the item was left"]
        if not have_contact:
            extra += [_CONTACT_ASK]
    if intent == "driver_status" and booking is None:
        extra += ["passenger name", "phone number", "booking reference"]
    if intent == "compliment":
        extra += ["trip date or booking reference"]

    # An intent that lists its own asks replaces the generic name/contact pair,
    # so nothing is asked twice.
    if intent in ("lost_item", "driver_status") and booking is None:
        missing = []
    if intent == "compliment":
        missing = []

    return Handoff(missing=missing, extra=extra)


def analyse(
    intent: str,
    message: str,
    booking: dict | None,
    verified: bool,
    plan: BookingPlan | None,
    fare: dict | None,
    pickup_ahead: bool | None,
    now: datetime.datetime,
) -> dict:
    """Everything the writer is told and the code checks, in one place.

    Kept pure so the tests can drive every intent without a model.
    """
    handoff = handoff_for(intent, message, booking, verified)

    blocked_confirmation = False
    if intent == "complaint" and pickup_ahead is True:
        blocked_confirmation = True

    # Facts, per intent.
    if plan is not None:
        facts = plan_facts(plan)
    elif intent == "fare_question" and fare is not None:
        facts = live_fare_facts(fare) if fare.get("live") else fare_facts(fare, load_fares())
    elif booking is None:
        facts = NO_BOOKING
    elif verified:
        facts = booking_facts(booking)
    else:
        facts = verify_reference(message, booking)["facts"]

    return {
        "facts": facts,
        "handoff": handoff,
        "blocked_confirmation": blocked_confirmation,
        "pickup_ahead": pickup_ahead,
        "fare": fare,
        "now": now,
    }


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


SIGN_OFF = "Nanyang Limousine"


def _common_rules() -> str:
    return (
        "Rules that apply to every reply:\n"
        f"- At most {checks.MAX_REPLY_WORDS} words.\n"
        "- Do not state a phone number, a price or a date that is not in the "
        "reference material above.\n"
        "- Never say you did something you did not do. The team has not "
        "changed, booked, cancelled, refunded, updated or checked anything. Say "
        "“our team will contact you”; do not claim an action.\n"
        f"- End the reply with the signature line: {SIGN_OFF}\n"
        "- Polite, Singapore English, addressed to the customer.\n"
    )


def _handoff_rules(result: dict) -> str:
    handoff: Handoff = result["handoff"]
    if not handoff.labels:
        return ""
    if not handoff.missing:
        # The intent already lists its own asks; do not add the generic pair.
        return (
            "- Ask the customer for: " + ", ".join(handoff.extra) + ".\n"
        )
    lines = (
        "- If you say staff will follow up or contact the customer, you must "
        "also ask for: " + ", ".join(handoff.labels) + ".\n"
    )
    return lines


def _intent_rules(intent: str, result: dict) -> str:
    """The rules specific to one intent."""
    if intent == "booking":
        return _booking_rules_block(result["plan"])

    if intent == "fare_question":
        fare = result.get("fare") or {}
        if fare.get("live"):
            return (
                "Rules for a fare question:\n"
                "- Quote the live quote above: give the total exactly as written "
                f"(S${fare['amount']}), and you may list its breakdown lines. Do not "
                "change, round or add any amount.\n"
                "- Mention that extras such as the midnight surcharge or Meet & Greet are added only if they apply, "
                "without stating their amounts unless they are in the breakdown.\n"
                "- Say the final fare is confirmed on booking.\n"
            )
        if fare.get("amount") is not None:
            return (
                "Rules for a fare question:\n"
                "- Quote the price from the fare table above as a starting "
                "price: write it as “from S$...”. Do not change the amount.\n"
                "- Say the final fare is confirmed on booking.\n"
            )
        return (
            "Rules for a fare question:\n"
            "- The fare table has no price for this route or car. State no "
            "price at all. Say that our staff will quote.\n"
        )

    if intent == "lost_item":
        if result["booking"] is None:
            return (
                "Rules for a lost item with no booking found:\n"
                "- Ask for the trip date and time or the booking reference, a "
                "contact number, and where in the car the item was left.\n"
            )
        return (
            "Rules for a lost item:\n"
            "- Do not say the item has been found or that anyone has looked "
            "for it. Say the team will contact the customer.\n"
        )

    if intent == "complaint":
        if result["blocked_confirmation"]:
            return (
                "Rules for this complaint:\n"
                "- The pickup in this booking is still in the future. Do not "
                "apologise for a missed pickup or a late driver, because it has "
                "not happened.\n"
                "- Ask the customer to confirm the date and the booking "
                "reference so the team can check.\n"
            )
        return (
            "Rules for this complaint:\n"
            "- Acknowledge the problem without admitting fault or promising "
            "compensation. Say the team will contact the customer.\n"
        )

    if intent == "driver_status":
        if result["booking"] is None:
            return (
                "Rules for a driver-status question with no booking found:\n"
                "- Do not say where the driver is; the booking could not be "
                "found.\n"
                "- Ask for the passenger's name, phone number and booking "
                "reference.\n"
                "- Say the team will contact the customer.\n"
            )
        return (
            "Rules for a driver-status question:\n"
            "- Do not invent a driver location, a car plate or an arrival "
            "time. You may state the pickup details from the booking.\n"
            "- Say the team will contact the customer.\n"
        )

    if intent == "compliment":
        return (
            "Rules for a compliment:\n"
            "- Do not promise any follow-up or contact.\n"
            "- Say you would be glad to pass the thanks on if the customer "
            "shares the trip date or booking reference.\n"
        )

    return ""


def _booking_rules_block(plan: BookingPlan) -> str:
    """The rules for a message that asks for a NEW booking."""
    missing = [d.label for d in plan.missing]
    rules = (
        "Rules for a new booking:\n"
        "- Nothing has been booked. Do not confirm a booking, do not say it is "
        "done, and do not promise a refund.\n"
    )
    if plan.referred is not None:
        rules += (
            "- The message quotes a booking reference that already exists. Follow "
            "the clerk's report above exactly: it says whether the details may "
            "be given. If they may not, say only that the reference exists and "
            "ask whether the customer wants to change that booking or make a new "
            "one, and ask for the contact number on the booking so the team can "
            "verify. Do not confirm anything.\n"
        )
    if missing:
        rules += (
            "- Ask for the missing details below, and only those. Do not ask "
            "again for anything listed as present.\n"
            f"- Missing: {', '.join(missing)}.\n"
            "- Make the reply read as a question or a short list of what you "
            "still need.\n"
        )
    elif plan.referred is None:
        rules += (
            "- Every detail is present. Do not confirm the booking; say the team "
            "will check availability and follow up.\n"
        )
    rules += (
        "- You may repeat a detail the customer already gave, but do not invent "
        "one.\n"
    )
    return rules


def writer_task(agent: Agent, message: str, intent: str, result: dict,
                previous: str | None, feedback: str | None, round_no: int) -> Task:
    revision = ""
    if previous is not None:
        revision = (
            f"\n\nYour previous draft, which the checker rejected:\n{previous}\n\n"
            f"The checker's reason:\n{feedback or 'no reason given'}\n\n"
            "Write a new draft that fixes that. Do not repeat the mistake."
        )
    facts = result["facts"]
    if result.get("plan") is not None:
        detail_block = (
            "The clerk read the message for the details a new booking needs. "
            "This is its report, and it is the only account of the details you "
            f"have:\n{facts}\n\n"
        )
    else:
        detail_block = (
            "What the clerk found (this is the only reference material you "
            f"have):\n{facts}\n\n"
        )
    rules = (
        _intent_rules(intent, result)
        + _handoff_rules(result)
        + _common_rules()
    )
    return Task(
        description=(
            f"Objective: write the customer a reply (round {round_no}).\n\n"
            f"Customer message:\n{message}\n\n"
            f"What Jev decided this message is about: {intent}\n\n"
            + detail_block + rules + revision
        ),
        expected_output=(
            "The reply text only — no preamble, no notes, no quotation marks, "
            f"at most {checks.MAX_REPLY_WORDS} words, ending with the signature "
            f"line {SIGN_OFF}."
        ),
        agent=agent,
    )


def checker_task(agent: Agent, message: str, intent: str, result: dict,
                 draft_task: Task) -> Task:
    intent_rules = _intent_rules(intent, result)
    handoff: Handoff = result["handoff"]
    extra = ""
    if handoff.labels:
        extra += (
            "- it does not ask for: " + ", ".join(handoff.labels) + ";\n"
        )
    return Task(
        description=(
            "Objective: check the drafted reply against the rules.\n\n"
            f"Original customer message:\n{message}\n\n"
            f"The clerk's report:\n{result['facts']}\n\n"
            "FAIL the draft if any of these is true:\n"
            "- it contains a phone number that is not in the clerk's report;\n"
            "- it contains a price or amount that is not in the clerk's report;\n"
            "- it contains a date or time that is not in the clerk's report;\n"
            f"- it is longer than {checks.MAX_REPLY_WORDS} words;\n"
            "- it claims an action the team has not taken (changed, booked, "
            "checked, updated, contacted);\n"
            f"- it is not signed {SIGN_OFF};\n"
            + extra
            + intent_rules +
            "\nOtherwise PASS."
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


def run_round(llm, message: str, intent: str, result: dict, result_holder: dict,
              round_no: int, previous: str | None,
              feedback: str | None) -> tuple[str, str]:
    """One writer + checker round. Returns (draft, checker_verdict_text)."""
    agents = build_agents(llm, result_holder)
    draft_task = writer_task(agents["writer"], message, intent, result,
                             previous, feedback, round_no)
    check_task = checker_task(agents["checker"], message, intent, result, draft_task)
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


@dataclass(frozen=True)
class Route:
    intent: str
    confidence: float
    urgency: float


def route(settings, message: str) -> Route | None:
    """Jev's intent, its confidence and its urgency, or None if Jev is unreachable.

    Urgency is read here, not only the intent: an urgent message that Jev is
    unsure about still needs a person now, and main() marks that URGENT.
    """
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
    urgency = answers["urgency"]
    confidence = intent.confidence if intent.confidence is not None else 0.0
    return Route(
        intent=str(intent.value),
        confidence=float(confidence),
        urgency=float(urgency.value),
    )


# --------------------------------------------------------------------------
# URGENT — a message a person has to pick up now
# --------------------------------------------------------------------------

URGENT_URGENCY = 3.5
URGENT_INTENTS = ("driver_status", "complaint")


_COMPLIMENT = re.compile(
    r"\b(?:thank\s+you|thanks|praise|compliment|excellent|outstanding|"
    r"very\s+professional|brilliant|fantastic|great\s+job|went\s+above)\b",
    re.IGNORECASE,
)
# A message can be "thank you" and still be a complaint ("thanks, but ...").
_COMPLAINT_MARKERS = re.compile(
    r"\b(?:complain\w*|unacceptable|terrible|awful|late|no\s+driver|"
    r"didn'?t\s+arrive|worst)\b",
    re.IGNORECASE,
)


def refine_intent(intent: str, message: str) -> str:
    """Jev has no "compliment" intent, so recognise one inside "other".

    A compliment is thanks without a complaint attached — "thanks, but the
    driver was late" is still a complaint, and Jev already routes that one.
    """
    if intent == "other" and _COMPLIMENT.search(message or "") \
            and not _COMPLAINT_MARKERS.search(message or ""):
        return "compliment"
    return intent


def is_urgent(intent: str, urgency: float, outcome: str) -> bool:
    """Whether the run must be flagged URGENT, staff now, in red.

    Two routes to URGENT: a message that could not be routed confidently and is
    about a driver or a complaint, or any message Jev scores at 3.5 or above.
    """
    if urgency >= URGENT_URGENCY:
        return True
    return outcome == "staff decides" and intent in URGENT_INTENTS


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

    if bookings_source() == "live":
        try:
            live = load_bookings()
        except RuntimeError as exc:
            print(f"error: live bookings are unavailable: {exc}. Switch to Sample, or try again.",
                  file=sys.stderr)
            return 2
        print(f"Bookings: live, {len(live)} recent bookings from the booking app.", flush=True)
    else:
        print("Bookings: sample (made up, no real customer).", flush=True)

    started = time.monotonic()
    now = singapore_now()

    def finish(record: dict, intent: str, urgency: float) -> int:
        """Emit the final record with the URGENT flag filled in."""
        outcome = record.get("outcome", "staff decides")
        urgent = is_urgent(intent, urgency, outcome)
        record.update(
            urgent=urgent,
            urgency=round(urgency, 2),
            seconds=round(time.monotonic() - started, 1),
        )
        emit_record(record)
        return 0

    # 1. Route.
    routed = route(settings, message)
    if routed is None:
        return finish({
            "outcome": "staff decides",
            "reason": "Jev could not be asked, so no intent was decided.",
            "intent": None,
            "confidence": None,
            "facts": None,
            "reply": None,
            "rounds": [],
        }, "", 0.0)

    intent = routed.intent if routed.intent in INTENTS else "other"
    intent = refine_intent(intent, message)
    confidence = routed.confidence
    trace("route", intent=intent, confidence=round(confidence, 2),
          urgency=round(routed.urgency, 2), threshold=ROUTER_MIN_CONFIDENCE)

    if confidence < ROUTER_MIN_CONFIDENCE:
        return finish({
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
        }, intent, routed.urgency)

    # 2. The clerk's stage, per intent. Only booking and fare_question skip the
    #    lookup; every other intent looks a booking up as before.
    llm = build_llm(settings)
    holder: dict = {}
    bookings = load_bookings()
    plan: BookingPlan | None = None
    fare: dict | None = None
    booking: dict | None = None
    verified = False
    pickup_ahead: bool | None = None

    if intent == "booking":
        plan = assess_booking(message, bookings)
        trace("clerk", intent="booking", present=[d.key for d in plan.present],
              missing=[d.key for d in plan.missing],
              referred=(plan.referred or {}).get("reference"))
        emit_record({"phase": "clerk", "intent": intent,
                     "confidence": round(confidence, 3),
                     "facts": plan_facts(plan),
                     "booking": {
                         "present": [{"key": d.key, "label": d.label} for d in plan.present],
                         "missing": [{"key": d.key, "label": d.label} for d in plan.missing],
                         "referred": (plan.referred or {}).get("reference"),
                     }})

    elif intent == "fare_question":
        fare, fare_text = fare_for(message)
        trace("fare", route=fare["route"], car=fare["car"], amount=fare["amount"],
              source="live quote" if fare.get("live") else "fare table")
        emit_record({"phase": "clerk", "intent": intent,
                     "confidence": round(confidence, 3),
                     "facts": fare_text,
                     "fare": fare})

    elif intent == "driver_status" and flight_numbers(message):
        # A flight number and today's date can identify the booking without a
        # reference. Exactly one match, or no booking at all.
        booking = find_by_flight(message, bookings, now.date())
        trace("flight", numbers=[" ".join(f) for f in flight_numbers(message)],
              today=str(now.date()), found=(booking or {}).get("reference"))
        emit_record({"phase": "clerk", "intent": intent,
                     "confidence": round(confidence, 3),
                     "facts": booking_facts(booking),
                     "found": booking is not None,
                     "via": "flight"})

    else:
        agents = build_agents(llm, holder)
        lookup = clerk_task(agents["clerk"], message)
        trace("agent", role="Booking clerk", status="started")
        Crew(agents=[agents["clerk"]], tasks=[lookup], process=Process.sequential,
             verbose=False).kickoff()
        found_facts = holder.get("facts") or booking_facts(None)
        booking = re_find_reference(message, bookings) if found_facts != NO_BOOKING else None
        if booking is None and found_facts != NO_BOOKING:
            # The tool may have matched on phone; recover which booking it was.
            booking = next(
                (b for b in bookings if booking_facts(b) == found_facts), None
            )
        trace("agent", role="Booking clerk", status="done",
              found=booking is not None)

        # Privacy: a booking is only revealed to someone who proved they are
        # that passenger. A reference alone is not proof.
        if booking is not None:
            verified = phone_matches_booking(message, booking)
            if not verified:
                trace("privacy", reference=booking.get("reference"), verified=False)
        emit_record({"phase": "clerk", "intent": intent,
                     "confidence": round(confidence, 3),
                     "facts": found_facts if booking is None or verified
                     else verify_reference(message, booking)["facts"],
                     "found": booking is not None,
                     "verified": verified})

    # A pickup that has not happened yet must not be apologised for.
    if intent == "complaint" and booking is not None:
        pickup_ahead = pickup_still_ahead(booking, now)

    result = analyse(intent, message, booking, verified, plan, fare, pickup_ahead, now)
    result["plan"] = plan
    result["booking"] = booking
    result["intent"] = intent
    facts = result["facts"]

    # 3. Writer and checker, up to MAX_ROUNDS.
    rounds: list[dict] = []
    previous: str | None = None
    feedback: str | None = None
    reply: str | None = None
    for round_no in range(1, MAX_ROUNDS + 1):
        trace("round", round=round_no, of=MAX_ROUNDS, status="started")
        draft, verdict = run_round(llm, message, intent, result, holder,
                                   round_no, previous, feedback)
        model_passed, model_reason = checks.parse_verdict(verdict)
        code_checks = checks.check_reply(draft, facts)
        code_checks += checks.check_wording(draft, message, facts)
        if plan is not None:
            code_checks += checks.check_booking_reply(
                draft, [d.label for d in plan.missing]
            )
        if intent == "fare_question" and fare is not None:
            quoted = (
                [Decimal(fare["amount"])] if fare.get("amount") is not None else []
            )
            if fare.get("live"):
                # Any amount in the live breakdown may be stated; the total must be.
                quoted += [p for p in checks.prices_in(facts) if p not in quoted]
            code_checks += checks.check_fare_reply(
                draft, quoted,
                confirmed_lines=bool(quoted),
                offered_quote=not quoted,
                live_total=Decimal(fare["amount"]) if fare.get("live") else None,
            )
        if pickup_ahead is True:
            code_checks += checks.check_no_missed_pickup(draft)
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

    return finish({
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
    }, intent, routed.urgency)


if __name__ == "__main__":
    sys.exit(main())