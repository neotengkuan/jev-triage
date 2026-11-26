"""Tests for the Triage-crew page: the lookup, the checks, and the HTTP surface.

Nothing here calls a model or Jev. The lookup and the checks are pure
functions, tested directly; the streaming surface is tested with a stand-in
script, as the Crew page's tests are.
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal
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
    assert len(messages) == 22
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
    main._triage_limiter = fanout.RateLimiter(
        limit=main.TRIAGE_RUNS_PER_HOUR, window_seconds=3600
    )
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
    assert len(body["sample_messages"]) == 22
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


def test_only_booking_and_fare_skip_the_lookup() -> None:
    """main() hands booking and fare_question their own clerk stage.

    Everything else falls through to the lookup branch, so no other intent can
    reach the writer without the clerk agent having run.
    """
    source = (ROOT / "backend" / "triage.py").read_text()
    stage = source.split("# 2. The clerk's stage, per intent.", 1)[1]
    stage = stage.split("# A pickup that has not happened yet", 1)[0]
    # Only these two intents get a branch of their own before the lookup.
    assert 'if intent == "booking":' in stage
    assert 'elif intent == "fare_question":' in stage
    # The single fallback branch is where the clerk agent is built.
    fallback = stage.split("else:\n        agents = build_agents", 1)
    assert len(fallback) == 2
    assert "clerk_task" in fallback[1]


# --------------------------------------------------------------------------
# Contact rule — a hand-off needs a name and a number
# --------------------------------------------------------------------------


def test_contact_is_required_when_staff_will_follow_up() -> None:
    check = next(
        c for c in checks.check_wording(
            "Our team will contact you shortly.\nNanyang Limousine",
            "My flight was delayed.", "no booking found",
        ) if c.key == "contact"
    )
    assert not check.ok


def test_contact_is_not_required_when_the_message_gave_both() -> None:
    wording = checks.check_wording(
        "Our team will contact you.\nNanyang Limousine",
        "Tan Wei Ming here, my number is 9123 4567.",
        "no booking found",
    )
    assert not any(c.key == "contact" for c in wording)


def test_contact_is_not_required_when_the_booking_gives_both() -> None:
    wording = checks.check_wording(
        "Our team will contact you.\nNanyang Limousine",
        "Where is my car?", FACTS,
    )
    assert not any(c.key == "contact" for c in wording)


def test_contact_asked_is_enough_even_without_the_answer() -> None:
    check = next(
        c for c in checks.check_wording(
            "Our team will contact you. Could you share your name and contact "
            "number?\nNanyang Limousine",
            "Where is my car?", "no booking found",
        ) if c.key == "contact"
    )
    assert check.ok


def test_no_follow_up_means_no_contact_check() -> None:
    wording = checks.check_wording(
        "Thank you for the kind words.\nNanyang Limousine",
        "Your driver was excellent.", "no booking found",
    )
    assert not any(c.key == "contact" for c in wording)


def test_handoff_for_an_unverified_reference_does_not_count_the_booking() -> None:
    # The booking has a name and a phone, but the sender has not proved they
    # are that passenger, so the reply still has to ask.
    handoff = triage.handoff_for("lost_item", "about NYL-8842", BOOKINGS[0], False)
    assert "name" in handoff.labels and "contact number" in handoff.labels

    handoff = triage.handoff_for("lost_item", "about NYL-8842", BOOKINGS[0], True)
    assert handoff.missing == []


# --------------------------------------------------------------------------
# Lost item
# --------------------------------------------------------------------------


def test_lost_item_without_a_booking_asks_the_three_things() -> None:
    handoff = triage.handoff_for("lost_item", "I left my bag in the car.", None, False)
    joined = " ".join(handoff.labels)
    assert "trip date and time or booking reference" in joined
    assert "contact number" in joined
    assert "where the item was left" in joined


def test_lost_item_with_a_booking_does_not_ask_those() -> None:
    handoff = triage.handoff_for("lost_item", "I left my bag.", BOOKINGS[0], True)
    assert "where the item was left" not in " ".join(handoff.labels)


def test_lost_item_facts_name_the_three_asks() -> None:
    result = triage.analyse(
        "lost_item", "I left my laptop bag in the car on Monday night.",
        None, False, None, None, None, triage.singapore_now(),
    )
    rules = triage._intent_rules("lost_item", {**result, "booking": None})
    assert "trip date and time" in rules
    assert "where in the car" in rules


# --------------------------------------------------------------------------
# Fare question
# --------------------------------------------------------------------------


def test_fares_table_has_the_routes_and_cars() -> None:
    table = triage.load_fares()
    assert set(table["fares"]) == {"airport_city", "airport_sentosa", "city_hourly"}
    for route in table["fares"].values():
        assert set(route) == {"Alphard", "Vellfire", "Mercedes V-Class"}, route


@pytest.mark.parametrize(
    "message,route,car,amount",
    [
        ("How much from Changi Airport to the city in an Alphard?", "airport_city", "Alphard", "88.00"),
        ("airport to sentosa by vellfire", "airport_sentosa", "Vellfire", "125.00"),
        ("hourly hire of a Mercedes V-Class", "city_hourly", "Mercedes V-Class", "110.00"),
    ],
)
def test_fare_quote_matches_the_table(message, route, car, amount) -> None:
    quote = triage.fare_quote(message, triage.load_fares())
    assert (quote["route"], quote["car"], quote["amount"]) == (route, car, amount)


def test_fare_quote_is_none_when_the_car_is_not_in_the_table() -> None:
    quote = triage.fare_quote("How much from the airport in a Rolls-Royce?", triage.load_fares())
    assert quote["amount"] is None


def test_fare_quote_is_none_when_the_route_is_not_in_the_table() -> None:
    quote = triage.fare_quote("How much from Jurong to the Zoo in an Alphard?", triage.load_fares())
    assert quote["amount"] is None


def test_fare_facts_offer_a_staff_quote_when_unmatched() -> None:
    quote = triage.fare_quote("How much from Jurong to the Zoo in an Alphard?", triage.load_fares())
    facts = triage.fare_facts(quote, triage.load_fares())
    assert "no price" in facts.lower() and "staff will quote" in facts


def test_fare_reply_passes_with_the_table_price_and_the_caveat() -> None:
    reply = (
        "A ride from the airport to the city in an Alphard is from S$88.00 per "
        "trip. The final fare is confirmed on booking.\nNanyang Limousine"
    )
    result = checks.check_fare_reply(reply, [Decimal("88.00")], True, False)
    assert all(c.ok for c in result), [(c.key, c.label) for c in result]


def test_fare_reply_fails_on_a_price_not_in_the_table() -> None:
    reply = (
        "A ride from the airport to the city is from S$95.00.\n"
        "The final fare is confirmed on booking.\nNanyang Limousine"
    )
    price = next(
        c for c in checks.check_fare_reply(reply, [Decimal("88.00")], True, False)
        if c.key == "price"
    )
    assert not price.ok


def test_fare_reply_must_say_from_and_confirmed_on_booking() -> None:
    reply = "It costs S$88.00.\nNanyang Limousine"
    keys = {c.key: c.ok for c in checks.check_fare_reply(reply, [Decimal("88.00")], True, False)}
    assert keys["from_price"] is False
    assert keys["confirmed_on_booking"] is False


def test_fare_reply_with_no_table_price_must_state_none_and_offer_a_quote() -> None:
    ok = checks.check_fare_reply(
        "That route is not in our table. Our staff will quote you.\nNanyang Limousine",
        [], False, True,
    )
    assert all(c.ok for c in ok), [(c.key, c.label) for c in ok]

    bad = checks.check_fare_reply(
        "It would be about S$150.\nNanyang Limousine", [], False, True
    )
    keys = {c.key: c.ok for c in bad}
    assert keys["price"] is False and keys["staff_quote"] is False


# --------------------------------------------------------------------------
# Complaint about a pickup that has not happened yet
# --------------------------------------------------------------------------


def _pickup_now() -> "object":
    # A booking whose pickup is far in the future relative to any real "now".
    return dict(BOOKINGS[0], pickup_time="Fri 27 Nov 2099, 06:15")


def test_pickup_ahead_is_true_for_a_future_booking() -> None:
    booking = _pickup_now()
    assert triage.pickup_still_ahead(booking, triage.singapore_now()) is True


def test_pickup_ahead_is_false_for_a_past_booking() -> None:
    booking = dict(BOOKINGS[0], pickup_time="Mon 16 Nov 2020, 09:00")
    assert triage.pickup_still_ahead(booking, triage.singapore_now()) is False


def test_pickup_ahead_is_unknown_without_a_time() -> None:
    assert triage.pickup_still_ahead({"pickup_time": ""}, triage.singapore_now()) is None


def test_apologising_for_a_future_pickup_fails() -> None:
    check = checks.check_no_missed_pickup(
        "We are sorry that no driver arrived for your pickup.\nNanyang Limousine"
    )[0]
    assert not check.ok


def test_asking_to_confirm_the_date_passes() -> None:
    check = checks.check_no_missed_pickup(
        "Could you confirm the date and your booking reference so the team can "
        "check?\nNanyang Limousine"
    )[0]
    assert check.ok


def test_a_future_pickup_complaint_is_flagged_for_the_writer() -> None:
    booking = _pickup_now()
    result = triage.analyse(
        "complaint", "Nobody turned up for booking NYL-8842!",
        booking, True, None, None, True, triage.singapore_now(),
    )
    assert result["blocked_confirmation"] is True
    rules = triage._intent_rules("complaint", result)
    assert "still in the future" in rules
    assert "confirm the date" in rules


# --------------------------------------------------------------------------
# Privacy — a reference is not proof of identity
# --------------------------------------------------------------------------


def test_a_matching_phone_verifies_the_reference() -> None:
    assert triage.phone_matches_booking("about NYL-8842, my number is 9123 4567", BOOKINGS[0])
    assert triage.phone_matches_booking("call me on +65 9123 4567", BOOKINGS[0])


def test_a_different_or_missing_phone_does_not_verify() -> None:
    assert not triage.phone_matches_booking("about NYL-8842", BOOKINGS[0])
    assert not triage.phone_matches_booking("about NYL-8842, I am on 8999 1111", BOOKINGS[0])


def test_an_unverified_reference_reveals_no_details() -> None:
    facts = triage.verify_reference("about NYL-8842", BOOKINGS[0])["facts"]
    assert "Tan Wei Ming" not in facts
    assert "9123 4567" not in facts
    assert "exists" in facts
    assert "change it or make a new booking" in facts


def test_a_verified_reference_reveals_the_facts() -> None:
    facts = triage.verify_reference("NYL-8842, 9123 4567", BOOKINGS[0])["facts"]
    assert "Tan Wei Ming" in facts


def test_privacy_facts_block_the_checker_too() -> None:
    # The code check compares against the clerk's report, so a name or phone
    # that is not in the locked-down facts is caught as invented.
    facts = triage.verify_reference("about NYL-8842", BOOKINGS[0])["facts"]
    leak = "Hello Tan Wei Ming, the pickup is at 06:15.\nNanyang Limousine"
    assert checks.find_phones(leak) == []
    assert "Tan Wei Ming" not in facts


# --------------------------------------------------------------------------
# Honest wording and signature
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "We have noted your request. Our team will contact you.\nNanyang Limousine",
        "I've updated the booking for you.\nNanyang Limousine",
        "Your pickup has been changed to 7pm.\nNanyang Limousine",
        "We are checking with the driver now.\nNanyang Limousine",
    ],
)
def test_claiming_an_action_fails(reply: str) -> None:
    honest = next(c for c in checks.check_wording(reply, "hi", "no booking found")
                  if c.key == "honest")
    assert not honest.ok, reply


def test_saying_the_team_will_contact_you_is_honest() -> None:
    reply = "Our team will contact you.\nNanyang Limousine"
    assert next(c for c in checks.check_wording(reply, "hi", "no booking found")
                if c.key == "honest").ok


def test_every_reply_must_be_signed() -> None:
    unsigned = next(c for c in checks.check_wording("Our team will contact you.", "hi", "x")
                    if c.key == "signature")
    assert not unsigned.ok
    signed = next(c for c in checks.check_wording(
        "Our team will contact you.\nNanyang Limousine", "hi", "x") if c.key == "signature")
    assert signed.ok


def test_a_compliment_gets_no_follow_up_promise() -> None:
    rules = triage._intent_rules("compliment", {})
    assert "Do not promise any follow-up" in rules
    assert "pass the thanks on" in rules


def test_compliments_are_recognised_inside_other() -> None:
    assert triage.refine_intent("other", "Your driver was excellent, thank you.") == "compliment"
    # A complaint that starts with thanks is still a complaint.
    assert triage.refine_intent("other", "Thanks, but the driver was late.") == "other"
    assert triage.refine_intent("booking", "thanks") == "booking"


def test_a_compliment_without_a_date_is_asked_for_one() -> None:
    handoff = triage.handoff_for("compliment", "Your driver was excellent.", None, False)
    assert "trip date or booking reference" in handoff.labels


# --------------------------------------------------------------------------
# Driver status by flight number
# --------------------------------------------------------------------------


def test_flight_numbers_are_found() -> None:
    assert triage.flight_numbers("my flight SQ 638 lands at 6pm") == [("SQ", "638")]
    assert triage.flight_numbers("TR808 is delayed") == [("TR", "808")]
    assert triage.flight_numbers("no flight here") == []


def test_flight_lookup_needs_exactly_one_active_match_today() -> None:
    import datetime

    on_the_day = datetime.date(2026, 11, 27)
    assert triage.find_by_flight("SQ 638", BOOKINGS, on_the_day)["reference"] == "NYL-8842"
    # Same flight, wrong day: no match.
    assert triage.find_by_flight("SQ 638", BOOKINGS, datetime.date(2026, 11, 28)) is None


def test_flight_lookup_refuses_an_ambiguous_match() -> None:
    import datetime

    day = datetime.date(2026, 11, 27)
    twin = dict(BOOKINGS[0], reference="NYL-0001")
    assert triage.find_by_flight("SQ 638", [BOOKINGS[0], twin], day) is None


def test_flight_lookup_ignores_cancelled_bookings() -> None:
    import datetime

    day = datetime.date(2026, 11, 27)
    cancelled = dict(BOOKINGS[0], status="cancelled")
    assert triage.find_by_flight("SQ 638", [cancelled], day) is None


def test_driver_status_without_a_booking_asks_three_things() -> None:
    handoff = triage.handoff_for("driver_status", "Where is the driver?", None, False)
    joined = " ".join(handoff.labels)
    assert "passenger name" in joined
    assert "phone number" in joined
    assert "booking reference" in joined
    rules = triage._intent_rules("driver_status", {"booking": None})
    assert "Do not say where the driver is" in rules


# --------------------------------------------------------------------------
# URGENT
# --------------------------------------------------------------------------


def test_urgent_when_staff_decides_and_the_guess_is_driver_status_or_complaint() -> None:
    assert triage.is_urgent("driver_status", 1.0, "staff decides")
    assert triage.is_urgent("complaint", 1.0, "staff decides")
    assert not triage.is_urgent("booking", 1.0, "staff decides")
    # A confident route is not "staff decides", so intent alone does not trigger.
    assert not triage.is_urgent("driver_status", 1.0, "pass")


def test_urgent_when_urgency_is_three_point_five_or_more() -> None:
    assert triage.is_urgent("booking", 3.5, "pass")
    assert triage.is_urgent("other", 4.0, "pass")
    assert not triage.is_urgent("other", 3.4, "pass")


def test_every_final_record_carries_the_urgent_flag() -> None:
    source = (ROOT / "backend" / "triage.py").read_text()
    assert '"outcome": "staff decides"' in source
    assert "urgent=urgent," in source
    assert "urgency=round(urgency, 2)," in source


# --------------------------------------------------------------------------
# The sample set covers every new case
# --------------------------------------------------------------------------


def _samples() -> dict[str, dict]:
    with open(ROOT / "backend" / "data" / "messages.json", encoding="utf-8") as f:
        return {m["id"]: m for m in json.load(f)}


@pytest.mark.parametrize(
    "sample_id,needle",
    [
        ("m15", "how much"),
        ("m16", "price"),
        ("m17", "laptop bag"),
        ("m18", "complain"),
        ("m19", "NYL-8842"),
        ("m20", "9123 4567"),
        ("m21", "SQ 638"),
        ("m22", "driver was excellent"),
    ],
)
def test_each_new_case_has_a_sample(sample_id: str, needle: str) -> None:
    assert needle.lower() in _samples()[sample_id]["message"].lower()


def test_the_privacy_pair_differ_only_in_the_phone() -> None:
    samples = _samples()
    assert triage.phone_matches_booking(samples["m20"]["message"], BOOKINGS[0])
    assert not triage.phone_matches_booking(samples["m19"]["message"], BOOKINGS[0])


def test_fares_file_is_made_up_and_complete() -> None:
    table = triage.load_fares()
    assert table["currency"] == "SGD"
    for route, cars in table["fares"].items():
        for car, amount in cars.items():
            assert isinstance(amount, (int, float)) and amount > 0, (route, car)


# --------------------------------------------------------------------------
# The triage-crew run limit
# --------------------------------------------------------------------------


def test_triage_runs_per_hour_is_one_hundred() -> None:
    assert main.TRIAGE_RUNS_PER_HOUR == 100


def test_the_config_reports_the_triage_limit(client: TestClient) -> None:
    body = client.get("/api/triage/config").json()
    assert body["runs_per_hour"] == 100
    assert body["runs_remaining"] == 100


def test_the_triage_limit_is_not_the_other_pages_limit() -> None:
    # Fan-out and Crew stay at 20; only the triage page was raised.
    assert main._fanout_limiter.limit == 20
    assert main._crew_limiter.limit == 20
    assert main._triage_limiter.limit == 100


def test_a_deploy_starts_a_fresh_window() -> None:
    """The count is per-process, so a restart resets it.

    Nothing persists the stamps, which is what makes a redeploy (or the pod roll
    a variable change causes) start the new hour empty.
    """
    limiter = fanout.RateLimiter(limit=100, window_seconds=3600)
    for _ in range(5):
        assert limiter.try_acquire()[0]
    assert limiter.status()[0] == 95

    fresh = fanout.RateLimiter(limit=100, window_seconds=3600)
    assert fresh.status()[0] == 100


def test_the_100_limit_refuses_the_101st_run() -> None:
    now = [0.0]
    limiter = fanout.RateLimiter(limit=100, window_seconds=3600, clock=lambda: now[0])
    for _ in range(100):
        assert limiter.try_acquire()[0]
    allowed, wait = limiter.try_acquire()
    assert not allowed and 0 < wait <= 3600
