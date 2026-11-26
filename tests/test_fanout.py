"""Tests for the Fan-out page's jobs, checks, scheduling and rate limit.

No model is called: a fake LLM stands in for the gateway. The tests read the
real sample booking and the real job definitions, so a change to a limit or a
regex is exercised here before it reaches the page.

Run from the repo root:

    .venv/bin/python -m pytest tests -q
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import fanout  # noqa: E402
import main  # noqa: E402

BOOKING = fanout.SAMPLE_BOOKING


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class FakeLLM:
    """Answers every job promptly, with copy that satisfies the booking."""

    def __init__(self, answers: dict[str, str] | None = None, delay: float = 0.0) -> None:
        self._answers = answers or {}
        self._delay = delay
        self.calls: list[str] = []

    async def complete(self, system: str, user: str, max_tokens: int = 700) -> fanout.Completion:
        self.calls.append(user)
        if self._delay:
            await asyncio.sleep(self._delay)
        for job in fanout.JOBS:
            if job.instruction in user:
                text = self._answers.get(
                    job.key,
                    f"{job.title} for {BOOKING['reference']}: Tan Wei Ming, "
                    f"pickup Changi T3 to Marina Bay Sands.",
                )
                return fanout.Completion(text, 100, 50, 150, "fake-model")
        raise AssertionError("prompt did not name a job")


def good_answers() -> dict[str, str]:
    return {
        "whatsapp": (
            "Hi Tan Wei Ming, your Nanyang Limousine booking NYL-8842 is confirmed "
            "for Fri 27 Nov 2026, 06:15. Driver meets you at Changi Airport "
            "Terminal 3, Arrivals Hall B in a Toyota Alphard. Flight SQ 638. "
            "Drop-off: Marina Bay Sands Tower 1."
        ),
        "job_sheet": (
            "Booking: NYL-8842\nPassenger: Tan Wei Ming\nPickup: Fri 27 Nov 2026, 06:15\n"
            "Flight: SQ 638\nFrom: Changi Airport Terminal 3, Arrivals Hall B\n"
            "To: Marina Bay Sands Tower 1, 10 Bayfront Avenue\nCar: Toyota Alphard (7-seater)\n"
            "Notes: meet at Arrivals Hall B; monitor SQ 638; contact dispatch by radio."
        ),
        "subject": "Your NYL-8842 limousine is confirmed for Friday 27 Nov",
        "summary": "Tan Wei Ming, NYL-8842: T3 arrivals to Marina Bay Sands, Fri 06:15.",
    }


# --------------------------------------------------------------------------
# Phone and price checks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Call us on 6123 4567 for changes.",
        "WhatsApp +65 9123 4567 anytime.",
        "Ring 91234567.",
        "Hotline: (65) 6123-4567",
    ],
)
def test_phone_numbers_are_found(text: str) -> None:
    assert fanout.find_phones(text)


@pytest.mark.parametrize(
    "text",
    [
        "Pickup at 06:15 sharp.",
        "Flight SQ 638 lands ahead of schedule.",
        "Terminal 3, Arrivals Hall B.",
        "Booking NYL-8842 confirmed.",
        "Fri 27 Nov 2026, 06:15 (Singapore time)",
        "10 Bayfront Avenue",
    ],
)
def test_booking_facts_are_not_read_as_phone_numbers(text: str) -> None:
    assert fanout.find_phones(text) == []


@pytest.mark.parametrize(
    "text",
    ["The fare is $85.", "Total: S$120.00", "About 90 dollars.", "RM 250 for the ride"],
)
def test_prices_are_found(text: str) -> None:
    assert fanout.find_prices(text)


def test_booking_tokens_are_not_read_as_prices() -> None:
    assert fanout.find_prices("Booking NYL-8842, flight SQ 638, terminal 3, 7-seater") == []


def test_invented_phone_fails_check() -> None:
    job = fanout.JOBS_BY_KEY["whatsapp"]
    checks = fanout.check_output(job, "Confirmed. Call 6123 4567.", BOOKING)
    phone = next(c for c in checks if c.key == "phone")
    assert not phone.ok
    assert "6123 4567" in phone.label


def test_invented_price_fails_check() -> None:
    job = fanout.JOBS_BY_KEY["whatsapp"]
    checks = fanout.check_output(job, "Confirmed, fare S$85.", BOOKING)
    price = next(c for c in checks if c.key == "price")
    assert not price.ok


def test_clean_output_passes_every_check() -> None:
    job = fanout.JOBS_BY_KEY["job_sheet"]
    checks = fanout.check_output(job, good_answers()["job_sheet"], BOOKING)
    assert [c.key for c in checks] == ["length", "phone", "price"]
    assert all(c.ok for c in checks)


def test_a_phone_in_the_booking_is_allowed() -> None:
    booking = dict(BOOKING, passenger_phone="+65 9123 4567")
    job = fanout.JOBS_BY_KEY["whatsapp"]
    checks = fanout.check_output(job, "Confirmed. Call +65 9123 4567.", booking)
    assert next(c for c in checks if c.key == "phone").ok


# --------------------------------------------------------------------------
# Length limits
# --------------------------------------------------------------------------


def test_whatsapp_over_300_chars_fails() -> None:
    job = fanout.JOBS_BY_KEY["whatsapp"]
    checks = fanout.check_output(job, "x" * 301, BOOKING)
    length = next(c for c in checks if c.key == "length")
    assert not length.ok
    assert "301/300" in length.label


def test_whatsapp_at_exactly_300_chars_passes() -> None:
    job = fanout.JOBS_BY_KEY["whatsapp"]
    checks = fanout.check_output(job, "x" * 300, BOOKING)
    assert next(c for c in checks if c.key == "length").ok


def test_subject_limit_is_words() -> None:
    job = fanout.JOBS_BY_KEY["subject"]
    checks = fanout.check_output(job, "one two three four five six seven eight nine ten extra", BOOKING)
    length = next(c for c in checks if c.key == "length")
    assert not length.ok
    assert "11/10" in length.label


def test_subject_must_be_one_line() -> None:
    job = fanout.JOBS_BY_KEY["subject"]
    checks = fanout.check_output(job, "Your booking\nconfirmed", BOOKING)
    single = next(c for c in checks if c.key == "single_line")
    assert not single.ok


def test_every_job_has_a_limit() -> None:
    for job in fanout.JOBS:
        assert job.max_chars is not None or job.max_words is not None, job.key


def test_sample_booking_passes_its_own_checks() -> None:
    # If the made-up booking ever picked up a phone or a price, every output
    # would be wrongly flagged, so the booking itself must stay clean.
    assert fanout.find_phones(fanout.booking_lines(BOOKING)) == []
    assert fanout.find_prices(fanout.booking_lines(BOOKING)) == []


# --------------------------------------------------------------------------
# Scheduling
# --------------------------------------------------------------------------


def test_sequential_runs_one_at_a_time_and_parallel_overlaps() -> None:
    async def go() -> tuple[fanout.PhaseResult, fanout.PhaseResult, FakeLLM]:
        llm = FakeLLM(good_answers(), delay=0.05)
        events: list[dict] = []
        seq, par = await fanout.run_all(llm, BOOKING, events.append)
        return seq, par, llm

    seq, par, llm = asyncio.run(go())

    # Every job ran twice, in a fixed order for the sequential pass.
    assert seq.jobs[0].job == "whatsapp"
    assert [job.job for job in seq.jobs] == [job.key for job in fanout.JOBS]
    assert sorted(job.job for job in par.jobs) == sorted(job.key for job in fanout.JOBS)
    assert len(llm.calls) == 8

    # Sequential takes about four delays, parallel about one.
    assert seq.elapsed_seconds >= 0.18
    assert par.elapsed_seconds < seq.elapsed_seconds

    # Tokens are reported per job and summed per pass.
    assert seq.total_tokens == 4 * 150
    assert par.total_tokens == 4 * 150
    for job in seq.jobs + par.jobs:
        assert job.ok, (job.job, job.checks)


def test_parallel_shows_results_as_they_land_not_in_order() -> None:
    class StaggeredLLM(FakeLLM):
        async def complete(self, system, user, max_tokens=700):
            for job in fanout.JOBS:
                if job.instruction in user:
                    if job.key == "whatsapp":
                        await asyncio.sleep(0.08)
                    return await super().complete(system, user, max_tokens)
            raise AssertionError("no job")

    async def go() -> fanout.PhaseResult:
        events: list[dict] = []
        return await fanout.run_parallel(StaggeredLLM(good_answers()), BOOKING, events.append)

    result = asyncio.run(go())
    # Final list is in job order even though results arrived out of order.
    assert [job.job for job in result.jobs] == [job.key for job in fanout.JOBS]


def test_a_failing_job_does_not_stop_the_others() -> None:
    class BreakingLLM(FakeLLM):
        async def complete(self, system, user, max_tokens=700):
            if fanout.JOBS_BY_KEY["subject"].instruction in user:
                raise fanout.LLMError("model returned HTTP 500: boom")
            return await super().complete(system, user, max_tokens)

    async def go() -> fanout.PhaseResult:
        return await fanout.run_sequential(BreakingLLM(good_answers()), BOOKING, lambda e: None)

    result = asyncio.run(go())
    subject = next(job for job in result.jobs if job.job == "subject")
    assert subject.error and "HTTP 500" in subject.error
    assert not result.all_checks_passed
    assert all(job.error is None for job in result.jobs if job.job != "subject")


def test_done_event_carries_the_comparison() -> None:
    async def go() -> list[dict]:
        events: list[dict] = []
        await fanout.run_all(FakeLLM(good_answers(), delay=0.02), BOOKING, events.append)
        return events

    events = asyncio.run(go())
    done = events[-1]
    assert done["type"] == "done"
    assert done["total_tokens"] == 8 * 150
    assert done["all_checks_passed"] is True
    assert done["speedup"] and done["speedup"] > 1
    assert len(done["sequential"]["jobs"]) == 4
    assert len(done["parallel"]["jobs"]) == 4


# --------------------------------------------------------------------------
# The HTTP client itself
# --------------------------------------------------------------------------


def test_gateway_llm_parses_usage_and_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer sk-test"
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "  hello  "}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            },
        )

    settings = fanout.LLMSettings("http://gateway.test", "sk-test", "m", "test")
    llm = fanout.GatewayLLM(settings, transport=httpx.MockTransport(handler))
    completion = asyncio.run(llm.complete("sys", "user"))
    assert completion.text == "hello"
    assert (completion.prompt_tokens, completion.completion_tokens, completion.total_tokens) == (7, 3, 10)


def test_gateway_llm_reports_a_bad_status() -> None:
    settings = fanout.LLMSettings("http://gateway.test", "sk-test", "m", "test")
    llm = fanout.GatewayLLM(
        settings,
        transport=httpx.MockTransport(lambda r: httpx.Response(500, text="nope")),
    )
    with pytest.raises(fanout.LLMError, match="HTTP 500"):
        asyncio.run(llm.complete("sys", "user"))


def test_gateway_llm_rejects_an_empty_answer() -> None:
    settings = fanout.LLMSettings("http://gateway.test", "sk-test", "m", "test")
    llm = fanout.GatewayLLM(
        settings,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})
        ),
    )
    with pytest.raises(fanout.LLMError, match="empty"):
        asyncio.run(llm.complete("sys", "user"))


def test_gateway_llm_names_the_token_budget_when_reasoning_ate_it() -> None:
    # What a reasoning model returns when max_tokens is too small: no text and
    # finish_reason "length". The error should say so, not "empty answer".
    settings = fanout.LLMSettings("http://gateway.test", "sk-test", "m", "test")
    llm = fanout.GatewayLLM(
        settings,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                json={"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
            )
        ),
    )
    with pytest.raises(fanout.LLMError, match="all 700 tokens"):
        asyncio.run(llm.complete("sys", "user"))


# --------------------------------------------------------------------------
# Configuration resolution
# --------------------------------------------------------------------------


def test_llm_settings_prefers_dedicated_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://dedicated")
    monkeypatch.setenv("LLM_API_KEY", "dedicated-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-key")
    settings = fanout.llm_settings()
    assert settings is not None
    assert (settings.base_url, settings.api_key, settings.source) == (
        "http://dedicated",
        "dedicated-key",
        "LLM_*",
    )


def test_llm_settings_falls_back_to_the_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "ANTHROPIC_BASE_URL",
                 "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert fanout.llm_settings() is None

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "gateway-model")
    settings = fanout.llm_settings()
    assert settings is not None
    assert settings.source == "workspace gateway"
    assert (settings.base_url, settings.model) == ("http://gateway", "gateway-model")


def test_a_half_set_dedicated_triple_does_not_win(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://dedicated")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-key")
    settings = fanout.llm_settings()
    assert settings is not None and settings.source == "workspace gateway"


# --------------------------------------------------------------------------
# Rate limit
# --------------------------------------------------------------------------


def test_rate_limit_allows_twenty_then_refuses() -> None:
    now = [0.0]
    limiter = fanout.RateLimiter(limit=20, window_seconds=3600, clock=lambda: now[0])
    for _ in range(20):
        assert limiter.try_acquire() == (True, 0.0)
    allowed, wait = limiter.try_acquire()
    assert not allowed
    assert 0 < wait <= 3600
    assert limiter.status()[0] == 0


def test_rate_limit_slides_with_the_clock() -> None:
    now = [0.0]
    limiter = fanout.RateLimiter(limit=2, window_seconds=100, clock=lambda: now[0])
    assert limiter.try_acquire()[0]
    now[0] = 50.0
    assert limiter.try_acquire()[0]
    now[0] = 99.0
    assert not limiter.try_acquire()[0]
    now[0] = 101.0  # the first run leaves the window
    assert limiter.try_acquire()[0]


# --------------------------------------------------------------------------
# The HTTP surface
# --------------------------------------------------------------------------


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway.test")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-test")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    main._fanout_limiter = fanout.RateLimiter(limit=20, window_seconds=3600)
    main._fanout_busy = False
    yield TestClient(main.app)
    main._fanout_busy = False


def test_fanout_config_lists_the_jobs_and_the_booking(client: TestClient) -> None:
    body = client.get("/api/fanout/config").json()
    assert body["llm_configured"] is True
    assert body["model"] == "test-model"
    assert [job["key"] for job in body["jobs"]] == ["whatsapp", "job_sheet", "subject", "summary"]
    assert body["sample_booking"]["reference"] == "NYL-8842"
    assert set(body["sample_booking"]) == set(BOOKING)


def test_fanout_config_is_honest_when_nothing_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(main, "_fanout_busy", False)
    body = TestClient(main.app).get("/api/fanout/config").json()
    assert body["llm_configured"] is False


def test_run_is_refused_with_503_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(main, "_fanout_busy", False)
    response = TestClient(main.app).post("/api/fanout/runs")
    assert response.status_code == 503


def test_run_streams_phases_and_a_done_event(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class StubLLM:
        def __init__(self, settings, **kwargs) -> None:
            self._inner = FakeLLM(good_answers())

        async def complete(self, system, user, max_tokens=700):
            return await self._inner.complete(system, user, max_tokens)

    monkeypatch.setattr(main.fanout, "GatewayLLM", StubLLM)

    with client.stream("POST", "/api/fanout/runs") as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())

    frames = [
        json.loads(line[len("data: "):])
        for line in body.splitlines()
        if line.startswith("data: ")
    ]
    types = [frame["type"] for frame in frames]
    assert types.count("phase") == 2
    assert types.count("job") == 8
    assert types.count("phase_result") == 2
    assert types[-1] == "done"

    done = frames[-1]
    assert done["all_checks_passed"] is True
    assert done["total_tokens"] == 8 * 150
    assert done["sequential"]["jobs"][0]["job"] == "whatsapp"


def test_run_is_refused_with_429_after_the_hourly_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    main._fanout_limiter = fanout.RateLimiter(limit=1, window_seconds=3600)

    class StubLLM:
        def __init__(self, settings, **kwargs) -> None:
            self._inner = FakeLLM(good_answers())

        async def complete(self, system, user, max_tokens=700):
            return await self._inner.complete(system, user, max_tokens)

    monkeypatch.setattr(main.fanout, "GatewayLLM", StubLLM)

    first = client.post("/api/fanout/runs")
    assert first.status_code == 200
    first.read()

    second = client.post("/api/fanout/runs")
    assert second.status_code == 429
    assert "Retry-After" in second.headers


def test_fanout_page_is_served(client: TestClient) -> None:
    response = client.get("/fanout")
    assert response.status_code == 200
    assert "Fan-out" in response.text
    assert "/api/fanout/runs" in response.text


def test_triage_page_still_works_and_links_to_fanout(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/fanout"' in response.text