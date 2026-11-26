"""Tests for the Triage-crew page: the lookup, the checks, and the HTTP surface.

Nothing here calls a model or Jev. The lookup and the checks are pure
functions, tested directly; the streaming surface is tested with a stand-in
script, as the Crew page's tests are.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import checks  # noqa: E402
import fanout  # noqa: E402
import main  # noqa: E402
import triage  # noqa: E402

BOOKINGS = triage.load_bookings(str(ROOT / "backend" / "data" / "bookings.json"))


FACTS = triage.booking_facts(BOOKINGS[0])  # NYL-8842


# --------------------------------------------------------------------------
# The data files
# --------------------------------------------------------------------------


def test_ten_sample_bookings_are_made_up_and_complete() -> None:
    assert len(BOOKINGS) == 10
    refs = [b["reference"] for b in BOOKINGS]
    assert len(set(refs)) == 10
    required = {"reference", "status", "passenger", "phone", "pickup_time",
                "pickup_address", "dropoff_address", "car_type"}
    for b in BOOKINGS:
        assert required <= set(b), b["reference"]
        assert b["status"] in ("active", "completed", "cancelled")


def test_there_are_sample_messages() -> None:
    with open(ROOT / "backend" / "data" / "messages.json", encoding="utf-8") as f:
        messages = json.load(f)
    assert len(messages) == 14
    ids = [m["id"] for m in messages]
    assert len(set(ids)) == len(ids)
    for m in messages:
        assert m["message"].strip() and m["label"].strip()
    # The two booking-path cases the page must demonstrate.
    labels = {m["id"]: m["label"] for m in messages}
    assert "reference" in labels["m13"].lower()
    assert "new booking" in labels["m12"].lower() and "new booking" in labels["m14"].lower()


def test_exactly_two_active_bookings_share_a_phone() -> None:
    # m08 depends on this: the phone must match more than one ACTIVE booking so
    # the clerk cannot guess. A cancelled booking on the same phone must not
    # count toward that ambiguity.
    phones: dict[str, list[str]] = {}
    for b in BOOKINGS:
        if b["status"] == "active":
            phones.setdefault(b["phone"], []).append(b["reference"])
    assert any(len(refs) > 1 for refs in phones.values())


# --------------------------------------------------------------------------
# The lookup
# --------------------------------------------------------------------------


def test_lookup_by_reference() -> None:
    found = triage.find_booking("Hi, it's about NYL-8842 please", BOOKINGS)
    assert found is not None and found["reference"] == "NYL-8842"


def test_lookup_by_reference_is_case_insensitive() -> None:
    found = triage.find_booking("nyl-8842", BOOKINGS)
    assert found is not None and found["reference"] == "NYL-8842"


def test_reference_beats_an_ambiguous_phone() -> None:
    # The phone 9123 4567 is on two active bookings, but the reference settles it.
    found = triage.find_booking("NYL-9104, my number is 9123 4567", BOOKINGS)
    assert found is not None and found["reference"] == "NYL-9104"


def test_lookup_by_phone_needs_exactly_one_active_match() -> None:
    assert triage.find_booking("My number is 8456 7788", BOOKINGS)["reference"] == "NYL-6502"

    # 9123 4567 is on two ACTIVE bookings, so it must not resolve.
    assert triage.find_booking("My number is 9123 4567", BOOKINGS) is None

    # 9087 1122 has one active and one cancelled booking: one active match wins.
    found = triage.find_booking("call me on 9087 1122", BOOKINGS)
    assert found is not None and found["reference"] == "NYL-5218"


def test_unknown_reference_and_unknown_phone_are_no_match() -> None:
    assert triage.find_booking("NYL-0000", BOOKINGS) is None
    assert triage.find_booking("phone 6999 1234", BOOKINGS) is None
    assert triage.find_booking("", BOOKINGS) is None


def test_clerk_facts_are_labelled_and_no_booking_is_exact() -> None:
    assert triage.booking_facts(None) == "no booking found"
    facts = triage.booking_facts(BOOKINGS[0])
    assert "Booking reference: NYL-8842" in facts
    assert "Fare: S$85.00" in facts
    # A booking with no flight must not print an empty "Flight:" line.
    assert "Flight: \n" not in triage.booking_facts(
        next(b for b in BOOKINGS if not b["flight_number"])
    )


# --------------------------------------------------------------------------
# The checks
# --------------------------------------------------------------------------

GOOD = (
    "Dear Mr Tan, thank you for your request for booking NYL-8842 on 27 Nov 2026 "
    "at 06:15. The team will follow up shortly. Thank you."
)


def test_a_good_reply_passes_every_check() -> None:
    result = checks.check_reply(GOOD, FACTS)
    assert [c.key for c in result] == ["words", "phone", "price", "date"]
    assert all(c.ok for c in result), [(c.key, c.label) for c in result]


def test_over_eighty_words_fails() -> None:
    reply = " ".join(["word"] * 81)
    words = next(c for c in checks.check_reply(reply, FACTS) if c.key == "words")
    assert not words.ok and words.label == "81/80 words"


def test_eighty_words_passes() -> None:
    reply = " ".join(["word"] * 80)
    assert next(c for c in checks.check_reply(reply, FACTS) if c.key == "words").ok


def test_an_invented_phone_fails() -> None:
    reply = GOOD + " Call us on 6123 4567."
    phone = next(c for c in checks.check_reply(reply, FACTS) if c.key == "phone")
    assert not phone.ok and "6123 4567" in phone.label


def test_the_booking_phone_is_allowed() -> None:
    reply = GOOD + " You can reach us on +65 9123 4567."
    phone = next(c for c in checks.check_reply(reply, FACTS) if c.key == "phone")
    assert phone.ok


def test_an_invented_price_fails() -> None:
    reply = GOOD + " The fare is S$60."
    price = next(c for c in checks.check_reply(reply, FACTS) if c.key == "price")
    assert not price.ok


def test_the_booking_fare_is_allowed() -> None:
    reply = GOOD + " The fare is S$85.00 as booked."
    assert next(c for c in checks.check_reply(reply, FACTS) if c.key == "price").ok


def test_an_invented_date_fails() -> None:
    reply = GOOD + " We will see you on 3 December 2026."
    date = next(c for c in checks.check_reply(reply, FACTS) if c.key == "date")
    assert not date.ok


def test_an_invented_time_fails() -> None:
    reply = GOOD + " The driver will arrive at 08:30."
    assert not next(c for c in checks.check_reply(reply, FACTS) if c.key == "date").ok


def test_the_booking_date_in_another_form_is_allowed() -> None:
    # "27 November 2026" and "Friday" are the same fact as "Fri 27 Nov 2026".
    reply = "Thanks for booking NYL-8842; the team will confirm 27 November 2026."
    assert next(c for c in checks.check_reply(reply, FACTS) if c.key == "date").ok


def test_with_no_booking_any_phone_price_or_date_is_invented() -> None:
    result = checks.check_reply(
        "We will call you on 6123 4567 about the S$20 on 1 Dec 2026.", "no booking found"
    )
    by_key = {c.key: c for c in result}
    assert not by_key["phone"].ok and not by_key["price"].ok and not by_key["date"].ok


# --------------------------------------------------------------------------
# The verdict
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,passed",
    [
        ("PASS", True),
        ("pass", True),
        ("PASS: looks fine", True),
        ("FAIL: invented a price", False),
        ("fail: over 80 words", False),
        ("I think it is fine", False),  # unreadable is a FAIL, never an approval
        ("", False),
    ],
)
def test_parse_verdict(text: str, passed: bool) -> None:
    assert checks.parse_verdict(text)[0] is passed


def test_parse_verdict_keeps_the_reason() -> None:
    passed, reason = checks.parse_verdict("FAIL: the reply invents a price of $60")
    assert not passed and "invents a price" in reason


# --------------------------------------------------------------------------
# The pin, shared with crew.py
# --------------------------------------------------------------------------


def test_triage_pins_the_same_crewai_as_the_rest_of_the_app() -> None:
    assert triage.PINNED_CREWAI == main.CREW_PINNED_VERSION == "1.15.44"


def test_triage_rounds_and_threshold_match_the_main_config() -> None:
    assert triage.MAX_ROUNDS == main.TRIAGE_PINNED_MAX_ROUNDS == 3
    assert triage.ROUTER_MIN_CONFIDENCE == main.TRIAGE_ROUTER_MIN_CONFIDENCE == 0.8


# --------------------------------------------------------------------------
# The HTTP surface
# --------------------------------------------------------------------------


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway.test")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-test")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    monkeypatch.setenv("TYPESAFE_API_KEY", "jev-test")
    main._triage_limiter = fanout.RateLimiter(limit=20, window_seconds=3600)
    main._triage_busy = False
    yield TestClient(main.app)
    main._triage_busy = False


def test_config_lists_samples_and_settings(client: TestClient) -> None:
    body = client.get("/api/triage/config").json()
    assert body["llm_configured"] is True
    assert body["jev_configured"] is True
    assert body["pinned_version"] == "1.15.44"
    assert body["router_min_confidence"] == 0.8
    assert body["max_rounds"] == 3
    assert len(body["sample_messages"]) == 14
    assert body["sample_messages"][0]["id"] == "m01"


def test_config_is_honest_when_jev_is_not_configured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert client.get("/api/triage/config").json()["jev_configured"] is False


def test_run_needs_a_message_or_a_sample(client: TestClient) -> None:
    assert client.post("/api/triage/runs", json={}).status_code == 422
    assert client.post("/api/triage/runs", json={"message": "  "}).status_code == 422


def test_run_refuses_an_unknown_sample_id(client: TestClient) -> None:
    assert client.post("/api/triage/runs", json={"sample_id": "nope"}).status_code == 422


def test_run_refuses_without_jev(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway.test")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-test")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(main, "_triage_busy", False)
    response = TestClient(main.app).post("/api/triage/runs", json={"message": "hello"})
    assert response.status_code == 503
    assert "TYPESAFE_API_KEY" in response.json()["detail"]


def test_run_refuses_without_an_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TYPESAFE_API_KEY", "jev-test")
    monkeypatch.setattr(main, "_triage_busy", False)
    response = TestClient(main.app).post("/api/triage/runs", json={"message": "hello"})
    assert response.status_code == 503


def test_a_second_run_is_refused_while_one_is_in_progress(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "_triage_busy", True)
    assert client.post("/api/triage/runs", json={"message": "hello"}).status_code == 409


def _stub(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "triage_stub.py"
    path.write_text(body)
    return path


def test_stream_forwards_trace_and_record_frames(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = _stub(tmp_path, (
        "import sys, json\n"
        "msg = sys.stdin.read().strip()\n"
        "print(json.dumps({'type': 'trace', 'kind': 'route', 'intent': 'booking',"
        " 'confidence': 0.99, 'threshold': 0.8}))\n"
        "print(json.dumps({'type': 'record', 'phase': 'round', 'round': 2,"
        " 'draft': 'hello', 'passed': True, 'checks': []}))\n"
        "print('a plain line')\n"
        "print('to stderr', file=sys.stderr)\n"
    ))
    monkeypatch.setattr(main, "TRIAGE_SCRIPT", script)

    with client.stream("POST", "/api/triage/runs", json={"message": "hi there"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())

    frames = [json.loads(l[6:]) for l in body.splitlines() if l.startswith("data: ")]
    types = [f["type"] for f in frames]
    assert "trace" in types and "record" in types
    trace = next(f for f in frames if f["type"] == "trace")
    assert trace["kind"] == "route" and trace["confidence"] == 0.99
    record = next(f for f in frames if f["type"] == "record")
    assert record["round"] == 2
    assert any(f["type"] == "line" and f["text"] == "a plain line" for f in frames)
    assert any(f["type"] == "stderr" and "to stderr" in f["text"] for f in frames)
    assert frames[-1]["type"] == "exit" and frames[-1]["exit_code"] == 0


def test_a_sample_id_resolves_to_its_message(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = _stub(tmp_path, "import sys\nprint('GOT:' + sys.stdin.read().strip())\n")
    monkeypatch.setattr(main, "TRIAGE_SCRIPT", script)

    with client.stream("POST", "/api/triage/runs", json={"sample_id": "m03"}) as r:
        body = "".join(r.iter_text())
    frames = [json.loads(l[6:]) for l in body.splitlines() if l.startswith("data: ")]
    line = next(f for f in frames if f["type"] == "line")
    assert "How much will it cost" in line["text"]


def test_the_message_never_reaches_the_command_line() -> None:
    source = (ROOT / "backend" / "main.py").read_text()
    body = source.split("async def _triage_stream", 1)[1].split("def _structured_or_line", 1)[0]
    assert "str(TRIAGE_SCRIPT)" in body
    assert "proc.stdin.write(message" in body
    assert "--message" not in body


def test_page_is_served_and_links_to_the_others(client: TestClient) -> None:
    page = client.get("/triage-crew").text
    assert "Run the triage crew" in page
    assert "/api/triage/runs" in page
    for href in ('href="/"', 'href="/fanout"', 'href="/crew"'):
        assert href in page

# --------------------------------------------------------------------------
# The booking path — a new booking, never a lookup
# --------------------------------------------------------------------------


def plan_for(message: str) -> triage.BookingPlan:
    return triage.assess_booking(message, BOOKINGS)


def test_a_bare_booking_request_has_nothing_and_misses_everything() -> None:
    plan = plan_for("I want to book a limousine please.")
    assert plan.present == []
    assert [d.key for d in plan.missing] == [
        "name", "contact", "date", "pickup_time",
        "pickup_address", "dropoff_address", "passengers",
    ]
    assert plan.referred is None


def test_a_detailed_request_misses_only_name_and_contact() -> None:
    plan = plan_for(
        "Hi, I would like to book a car from Changi Airport to Marina Bay Sands "
        "tomorrow morning at 7am for 3 passengers."
    )
    assert [d.key for d in plan.missing] == ["name", "contact"]
    assert {d.key for d in plan.present} == {
        "date", "pickup_time", "pickup_address", "dropoff_address", "passengers"
    }


def test_name_in_its_various_forms_is_recognised() -> None:
    for message in (
        "My name is Alice Wong. Please book a car.",
        "my name is alice wong, please book a car",
        "This is Alice. Please book a car.",
        "It's Alice speaking. Please book a car.",
        "Alice here, please book a car.",
    ):
        plan = plan_for(message)
        assert "name" not in [d.key for d in plan.missing], message


def test_a_name_the_customer_gave_is_not_asked_for_again() -> None:
    plan = plan_for(
        "My name is Alice Wong, my number is 8111 2222. Please book a ride on "
        "2 Dec 2026 at 14:00 from Raffles Hotel to Jewel for four passengers."
    )
    assert plan.missing == []
    assert plan.referred is None


def test_contact_needs_a_phone_number() -> None:
    assert "contact" in [d.key for d in plan_for("Please book a car, my name is Alice.").missing]
    assert "contact" not in [
        d.key for d in plan_for("Please book a car, my number is 8111 2222.").missing
    ]
    assert "contact" not in [
        d.key for d in plan_for("Please book a car, +65 8111 2222.").missing
    ]


def test_a_route_needs_both_ends_but_either_can_come_alone() -> None:
    both = plan_for("Please book me from Changi to Sentosa.")
    assert "pickup_address" not in [d.key for d in both.missing]
    assert "dropoff_address" not in [d.key for d in both.missing]

    pickup = plan_for("Book me a car from Changi please.")
    assert "pickup_address" not in [d.key for d in pickup.missing]
    assert "dropoff_address" in [d.key for d in pickup.missing]

    dropoff = plan_for("I need a car to the airport.")
    assert "dropoff_address" not in [d.key for d in dropoff.missing]
    assert "pickup_address" in [d.key for d in dropoff.missing]


def test_a_date_word_is_not_read_as_a_drop_off() -> None:
    # "to book a car" must not look like a destination. The place pattern is
    # case-sensitive on purpose; under IGNORECASE any [A-Z] would match any
    # letter and "to book" would be a drop-off.
    plan = plan_for("I want to book a limousine please.")
    assert "dropoff_address" in [d.key for d in plan.missing]


def test_passenger_counts_in_digits_and_words() -> None:
    for message in ("for 3 passengers", "for 2 pax", "for four people", "for 7"):
        plan = plan_for(f"Please book a car {message}.")
        if message == "for 7":
            assert "passengers" in [d.key for d in plan.missing], message
        else:
            assert "passengers" not in [d.key for d in plan.missing], message


def test_quoting_an_existing_reference_is_flagged() -> None:
    plan = plan_for("I'd like to book NYL-8842 again for next week, same pickup if possible.")
    assert plan.referred is not None and plan.referred["reference"] == "NYL-8842"
    facts = triage.plan_facts(plan)
    assert "Booking reference: NYL-8842" in facts
    assert "already exists" in facts


def test_a_booking_without_a_reference_is_not_flagged() -> None:
    assert plan_for("Please book a car for tomorrow at 7am.").referred is None


def test_plan_facts_lists_present_and_missing() -> None:
    facts = triage.plan_facts(plan_for("Please book a car from Changi to Jewel."))
    assert "Details present: pickup address, drop-off address" in facts
    assert "Details missing: name, contact number" in facts
    assert "already exists" not in facts


def test_a_booking_reply_may_not_confirm_the_booking() -> None:
    for reply in (
        "Your booking is confirmed.",
        "Your booking has been confirmed. See you tomorrow.",
        "Booking confirmed for 7am.",
        "We have booked your ride.",
        "You're all set for tomorrow.",
    ):
        result = checks.check_booking_reply(reply, [])
        confirm = next(c for c in result if c.key == "confirm")
        assert not confirm.ok, reply


def test_a_booking_reply_may_ask_the_customer_to_confirm() -> None:
    # "Please confirm your name" is exactly what a draft should say; only
    # asserting that the booking IS confirmed is a failure.
    result = checks.check_booking_reply(
        "Could you confirm your pickup address and contact number?", ["contact"]
    )
    assert next(c for c in result if c.key == "confirm").ok


def test_a_booking_reply_must_ask_when_details_are_missing() -> None:
    result = checks.check_booking_reply(
        "Thank you for your enquiry. Our team will follow up.", ["name", "contact"]
    )
    asks = next(c for c in result if c.key == "asks")
    assert not asks.ok and "name, contact" in asks.detail


def test_a_complete_booking_needs_no_question_mark() -> None:
    result = checks.check_booking_reply(
        "Thank you. The team will check availability and follow up.", []
    )
    assert [c.key for c in result] == ["confirm"]
    assert all(c.ok for c in result)


def test_the_booking_path_does_not_look_a_booking_up() -> None:
    """The clerk's lookup is only wired for the other intents.

    main() branches on intent == "booking" before any lookup tool is built, so
    a new-booking message can never return an existing booking's facts.
    """
    source = (ROOT / "backend" / "triage.py").read_text()
    branch = source.split('if intent == "booking":', 1)[1].split("else:", 1)[0]
    assert "assess_booking" in branch
    assert "clerk_task" not in branch and "lookup" not in branch
    # And the lookup branch is the only place the clerk agent is built.
    after = source.split('if intent == "booking":', 1)[1].split("else:", 1)[1]
    assert "clerk_task" in after.split("emit_record", 1)[0]
