"""Checks for the triage crew's reply: facts, limits, phone numbers, prices, dates.

Pure functions, no model and no I/O, so the rules the checker agent is told to
apply are also the rules the code enforces — and both are tested directly.

The two sides must agree: the checker agent is given these same rules in its
task, and triage.py calls these functions on the checker's verdict and on each
draft. When a model says PASS but the code finds a problem, the code wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from fanout import find_phones, find_prices

MAX_REPLY_WORDS = 80

# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------

_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
_MONTH_RE = "|".join(_MONTHS)
_MONTH_ABBR = "|".join(m[:3] for m in _MONTHS)

# "27 Nov 2026", "27 November", "Nov 27", "27th Nov 2026"
_DATE_TEXT = re.compile(
    rf"\b(?:{_MONTH_RE}|{_MONTH_ABBR})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH_RE}|{_MONTH_ABBR})\.?\b",
    re.IGNORECASE,
)
# "2026-11-27", "27/11/2026", "27-11-26"
_DATE_NUMERIC = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
# "6:15", "06:15", "6.15pm" — a clock time is a date-like fact and is treated
# as one: a reply may not invent a pickup time any more than a date.
_TIME = re.compile(r"\b\d{1,2}[:.]\d{2}\s*(?:am|pm)?\b", re.IGNORECASE)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def find_dates(text: str) -> list[str]:
    """Every date-like or time-like fragment in `text`, normalised."""
    found: list[str] = []
    for pattern in (_DATE_TEXT, _DATE_NUMERIC, _TIME):
        found.extend(_norm(m.group(0)) for m in pattern.finditer(text))
    return found


def _date_tokens(text: str) -> set[str]:
    """The words and numbers a date is made of, so "27 Nov 2026" matches
    "27 November 2026" without insisting on identical spelling."""
    tokens: set[str] = set()
    for fragment in find_dates(text):
        for token in re.split(r"[\s,./:-]+", fragment):
            token = token.rstrip(".")
            if token:
                # "nov" matches "november" and "2026" matches itself.
                tokens.add(token[:3] if token[:3] in [m[:3] for m in _MONTHS] else token)
    return tokens


def invented_dates(reply: str, facts: str) -> list[str]:
    """Date-like fragments in the reply whose words are not all in the facts."""
    allowed = _date_tokens(facts)
    invented: list[str] = []
    for fragment in find_dates(reply):
        tokens = re.split(r"[\s,./:-]+", fragment)
        parts = []
        for token in tokens:
            token = token.rstrip(".")
            if not token:
                continue
            parts.append(token[:3] if token[:3] in [m[:3] for m in _MONTHS] else token)
        if parts and not set(parts) <= allowed:
            invented.append(fragment)
    return invented


# --------------------------------------------------------------------------
# Words, phones, prices
# --------------------------------------------------------------------------


def word_count(text: str) -> int:
    return len(text.split())


def check_phones(reply: str, facts: str) -> list[str]:
    """Phone numbers in the reply that the facts do not also contain."""
    allowed = {re.sub(r"\D", "", p) for p in find_phones(facts)}
    return [p for p in find_phones(reply) if re.sub(r"\D", "", p) not in allowed]


def check_prices(reply: str, facts: str) -> list[str]:
    """Prices in the reply that the facts do not also contain."""
    allowed = set(find_prices(facts))
    return [str(p) for p in find_prices(reply) if p not in allowed]


# --------------------------------------------------------------------------
# The verdict
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    key: str
    label: str
    ok: bool
    detail: str = ""


def check_reply(reply: str, facts: str) -> list[Check]:
    """Every rule the checker enforces, in code.

    `facts` is what the booking clerk returned. With no booking the facts are
    the "no booking found" text, which contains no phone, price or date — so
    any such thing in the reply is correctly an invention.
    """
    checks: list[Check] = []

    words = word_count(reply)
    checks.append(
        Check(
            key="words",
            label=f"{words}/{MAX_REPLY_WORDS} words",
            ok=words <= MAX_REPLY_WORDS,
            detail=f"at most {MAX_REPLY_WORDS} words",
        )
    )

    phones = check_phones(reply, facts)
    checks.append(
        Check(
            key="phone",
            label="no invented phone" if not phones else f"invented phone: {phones[0]}",
            ok=not phones,
            detail="only a phone number the booking facts contain may appear",
        )
    )

    prices = check_prices(reply, facts)
    checks.append(
        Check(
            key="price",
            label="no invented price" if not prices else "invented price: " + ", ".join(prices[:3]),
            ok=not prices,
            detail="only a price the booking facts contain may appear",
        )
    )

    dates = invented_dates(reply, facts)
    checks.append(
        Check(
            key="date",
            label="no invented date" if not dates else "invented date: " + ", ".join(dates[:3]),
            ok=not dates,
            detail="only a date the booking facts contain may appear",
        )
    )
    return checks


# --------------------------------------------------------------------------
# Reading the checker's verdict
# --------------------------------------------------------------------------

_VERDICT = re.compile(r"\b(PASS|FAIL)\b", re.IGNORECASE)


def parse_verdict(text: str) -> tuple[bool, str]:
    """Read the checker's answer as (passed, reason text).

    The checker is asked for "PASS" or "FAIL: reasons". Anything unreadable is
    treated as a FAIL — an unparseable verdict must not be mistaken for an
    approval.
    """
    match = _VERDICT.search(text or "")
    if not match:
        return False, (text or "").strip() or "the checker gave no verdict"
    passed = match.group(1).upper() == "PASS"
    reason = text[match.end():].lstrip(" :—-").strip()
    return passed, reason


# --------------------------------------------------------------------------
# The booking path — a new booking, not a lookup
# --------------------------------------------------------------------------

# Language that confirms a booking has been made. "Confirm" on its own is not
# enough, because asking the customer to confirm a detail is exactly what a
# draft should do; these are the forms that assert the booking is done.
_CONFIRMING = re.compile(
    r"\b(?:booking|reservation)\s+(?:is|has been)\s+confirmed\b"
    r"|\bbooking\s+confirmed\b"
    r"|\bis\s+confirmed\b|\bhas\s+been\s+confirmed\b"
    r"|\bwe(?:'ve| have)\s+booked\b|\bhas\s+been\s+booked\b"
    r"|\byou(?:'re| are)\s+all\s+set\b"
    r"|\byour\s+booking\s+is\s+(?:confirmed|made|complete)\b",
    re.IGNORECASE,
)


def check_booking_reply(reply: str, missing: list[str]) -> list[Check]:
    """The rules that apply only when the customer is making a new booking.

    `missing` is the labels of the details still needed. With none missing (the
    message already quoted a reference for an existing booking) only the
    no-confirmation rule applies.
    """
    checks: list[Check] = []

    found = _CONFIRMING.search(reply)
    checks.append(
        Check(
            key="confirm",
            label="does not confirm a booking"
            if not found
            else f"confirms a booking: “{found.group(0)}”",
            ok=not found,
            detail="nothing has been booked yet, so the reply may not confirm one",
        )
    )

    if missing:
        asks = "?" in reply
        checks.append(
            Check(
                key="asks",
                label="asks for the missing details" if asks else "asks nothing",
                ok=asks,
                detail="the reply must ask for: " + ", ".join(missing),
            )
        )
    return checks