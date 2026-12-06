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
from decimal import Decimal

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


# --------------------------------------------------------------------------
# Cross-cutting wording rules
# --------------------------------------------------------------------------

# "our team will contact you", "the team will be in touch", "we will follow up"
_FOLLOW_UP = re.compile(
    r"\b(?:our|the)\s+team\s+will\s+(?:contact|call|reach|follow\s+up|be\s+in\s+touch)"
    r"|\bwe(?:'ll| will)\s+(?:contact|call|reach)\s+you"
    r"|\bwe(?:'ll| will)\s+follow\s+up"
    r"|\bwill\s+be\s+in\s+touch\b"
    r"|\bteam\s+will\s+follow\s+up\b",
    re.IGNORECASE,
)

# The crew never actually does any of these, so a reply that says it did is
# claiming an action nobody took.
_CLAIMED_ACTION = re.compile(
    r"\bwe(?:'ve| have)\s+(?:noted|logged|updated|changed|amended|cancelled|booked|"
    r"reserved|arranged|confirmed|processed|escalated|passed|forwarded|informed|"
    r"notified|checked|looked|contacted|called)\b"
    r"|\bi(?:'ve| have)\s+(?:noted|logged|updated|changed|booked|confirmed|"
    r"processed|escalated|passed|forwarded|informed|notified|checked|contacted)\b"
    r"|\bhas\s+been\s+(?:noted|logged|updated|changed|amended|cancelled|booked|"
    r"arranged|confirmed|processed|escalated|forwarded)\b"
    r"|\bwe(?:'re| are)\s+(?:arranging|processing|updating|changing|booking|"
    r"checking|looking\s+into)\b"
    r"|\byour\s+(?:booking|ride|pickup|pick-up)\s+has\s+been\s+(?:changed|"
    r"updated|amended|cancelled)\b",
    re.IGNORECASE,
)

_SIGNATURE = re.compile(r"nyang\s+limousine|nanyang\s+limousine", re.IGNORECASE)

_NAME_OR_CONTACT_ASKED = re.compile(
    r"\b(?:your\s+)?(?:name|contact\s+(?:number|details?)|phone\s+number|mobile\s+number)\b",
    re.IGNORECASE,
)


def contact_provided(message: str, facts: str) -> tuple[bool, bool]:
    """(name given, contact given) by the message or the booking facts."""
    name = bool(name_in_text(message)) or bool(
        re.search(r"^Passenger:\s*\S", facts or "", re.MULTILINE)
    )
    contact = bool(find_phones(message or "")) or bool(
        re.search(r"^Phone:\s*\S", facts or "", re.MULTILINE)
    )
    return name, contact


def name_in_text(text: str) -> bool:
    """Whether the text names the sender (the same forms as triage's clerk)."""
    if re.search(
        r"\b(?:my\s+name\s+is|this\s+is|i\s+am|i'm|it'?s|it\s+is)\s+"
        r"[A-Za-z][a-z]+(?:\s+[A-Za-z][a-z]+){0,2}\b",
        text or "",
        re.IGNORECASE,
    ):
        return True
    return bool(re.search(
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\s+(?:here|speaking)\b", text or ""
    ))


def check_wording(reply: str, message: str, facts: str) -> list[Check]:
    """The rules that apply to every reply, whatever the intent."""
    checks: list[Check] = []

    # Contact: a reply that hands off to staff must have somewhere to hand off
    # to. If neither the message nor the booking gives a name and a number, the
    # reply has to ask for them.
    name, contact = contact_provided(message, facts)
    if _FOLLOW_UP.search(reply) and not (name and contact):
        asks = bool(_NAME_OR_CONTACT_ASKED.search(reply))
        missing = [
            label for label, have in (("name", name), ("contact number", contact))
            if not have
        ]
        checks.append(
            Check(
                key="contact",
                label="asks for name and contact with the follow-up"
                if asks else "hands off without asking for " + " and ".join(missing),
                ok=asks,
                detail=(
                    "a reply that says staff will follow up must ask for the "
                    "name and contact number it is missing"
                ),
            )
        )

    claimed = _CLAIMED_ACTION.search(reply)
    checks.append(
        Check(
            key="honest",
            label="claims no action it did not take"
            if not claimed else f"claims an action: “{claimed.group(0)}”",
            ok=not claimed,
            detail="the crew only drafts; it has not changed, booked or sent anything",
        )
    )

    signed = bool(_SIGNATURE.search(reply))
    checks.append(
        Check(
            key="signature",
            label="signed Nanyang Limousine" if signed else "not signed",
            ok=signed,
            detail="every reply ends as Nanyang Limousine",
        )
    )
    return checks


def check_no_missed_pickup(reply: str) -> list[Check]:
    """A complaint about a pickup that is still in the future.

    There is nothing to be sorry for yet: a driver has not failed to arrive at a
    time that has not come. Apologising for a missed pickup here would be a
    false admission, so the reply must not make one.
    """
    excuse = re.search(
        r"\b(?:sorry|apolog\w*)\b[^.!?]{0,80}\b(?:no\s+driver|driver\s+did\s+not|"
        r"didn't\s+arrive|missed\s+(?:pickup|pick-up|your\s+ride)|late\s+driver|"
        r"not\s+arrived)\b"
        r"|\bwe\s+apolog\w*\s+for\s+(?:the\s+)?(?:missed|late|delay)\b",
        reply,
        re.IGNORECASE,
    )
    return [
        Check(
            key="no_missed_pickup",
            label="does not apologise for a pickup still to come"
            if not excuse else f"apologises for a missed pickup: “{excuse.group(0)[:60]}”",
            ok=not excuse,
            detail=(
                "the pickup in this booking is in the future, so nothing has "
                "been missed; ask the customer to confirm the date and reference"
            ),
        )
    ]


# --------------------------------------------------------------------------
# The fare path — prices come only from the chatbot's live quote (knowledge.json + road distance)
# --------------------------------------------------------------------------

CONFIRMED_ON_BOOKING = re.compile(
    r"\bfinal\s+fare\s+is\s+confirmed\s+(?:up)?on\s+booking\b"
    r"|\bfare\s+(?:will\s+be\s+)?confirmed\s+(?:up)?on\s+booking\b"
    r"|\bconfirmed\s+(?:up)?on\s+booking\b",
    re.IGNORECASE,
)

_STAFF_QUOTE = re.compile(
    r"\b(?:our\s+)?(?:staff|team)\s+will\s+(?:quote|advise|confirm)"
    r"|\bwill\s+(?:provide|advise)\s+(?:you\s+)?(?:a\s+)?(?:quote|quotation)"
    r"|\bwe\s+will\s+quote\b",
    re.IGNORECASE,
)


def prices_in(text: str) -> list[Decimal]:
    """Amounts written with a currency marker or a dollar word (see find_prices)."""
    return find_prices(text or "")


def check_fare_reply(
    reply: str,
    quoted: list[Decimal],
    confirmed_lines: bool,
    offered_quote: bool,
    live_total: Decimal | None = None,
) -> list[Check]:
    """The fare rules, given what the table could and could not price.

    `quoted` is the amounts the reply is allowed to state (the "from" price
    for the matched combination, or empty). Any amount outside it is invented,
    which is what stops a model rounding S$88 up to S$90.
    """
    checks: list[Check] = []

    allowed = set(quoted)
    stated = find_prices(reply)
    stray = [p for p in stated if p not in allowed]
    checks.append(
        Check(
            key="price",
            label="no invented price" if not stray
            else "invented price: " + ", ".join(str(p) for p in stray[:3]),
            ok=not stray,
            detail=(
                "only a price from the fare table may appear"
                + ("" if allowed else "; the table could not price this, so none may")
            ),
        )
    )

    if quoted and live_total is not None:
        # A live quote (price list + road distance) is the actual estimate: state its total.
        said = live_total in stated
        checks.append(
            Check(
                key="live_total",
                label="states the quoted total" if said else "does not state the quoted total",
                ok=said,
                detail="the live quote's total must appear in the reply",
            )
        )
    if quoted:
        if live_total is None:
            from_price = bool(
                re.search(r"\bfrom\s+(?:S\$|\$|SGD)\s?\d", reply, re.IGNORECASE)
            )
            checks.append(
                Check(
                    key="from_price",
                    label="quotes it as a “from” price" if from_price else "not quoted as “from”",
                    ok=from_price,
                    detail="the table price is a starting price: say “from S$…”",
                )
            )
        final = bool(CONFIRMED_ON_BOOKING.search(reply))
        checks.append(
            Check(
                key="confirmed_on_booking",
                label="says the final fare is confirmed on booking"
                if final else "does not say the final fare is confirmed on booking",
                ok=final,
                detail="the quoted fare is not final until the booking is made",
            )
        )
    elif offered_quote:
        offered = bool(_STAFF_QUOTE.search(reply))
        checks.append(
            Check(
                key="staff_quote",
                label="says staff will quote" if offered else "does not offer a quote",
                ok=offered,
                detail=(
                    "the route or car is not in the fare table, so staff must "
                    "quote rather than the reply guessing"
                ),
            )
        )
    return checks