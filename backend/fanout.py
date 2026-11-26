"""Fan-out demo — four independent copy jobs, run one by one, then all at once.

The inputs never change: one made-up limousine booking (SAMPLE_BOOKING below) and
four jobs that each write a different piece of dispatch copy from it. Nothing here
reads a real customer record, and the page has no way to type one in.

The point of the page is the clock. The same four jobs run twice:

  * sequential — one model call finishes before the next starts
  * parallel   — all four calls are in flight at once

Both passes use the same prompts and the same booking, so the only difference is
scheduling. The page shows each pass's stopwatch, token totals, and the four
outputs side by side.

Every output is checked in code immediately after the job returns:

  * the job's own length limit (characters, words, or a single line)
  * no phone number the booking does not contain
  * no price or amount the booking does not contain

A failing check does not discard the output — it is shown, flagged, so the reader
sees what the model actually wrote. Models like to invent "call us on 6123 4567"
and a fare; the check is what catches it.

The model is called through an OpenAI-compatible /v1/chat/completions endpoint.
Configuration is resolved in llm_settings(): a dedicated LLM_BASE_URL / LLM_API_KEY
/ LLM_MODEL triple wins, and the workspace gateway's ANTHROPIC_BASE_URL /
ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL is the fallback. The key is read from the
environment only, never logged, and never sent to the browser.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

import httpx

# --------------------------------------------------------------------------
# The sample booking — the only input this demo ever uses.
# --------------------------------------------------------------------------

SAMPLE_BOOKING: dict[str, str] = {
    "reference": "NYL-8842",
    "passenger": "Tan Wei Ming",
    "pickup_time": "Fri 27 Nov 2026, 06:15 (Singapore time)",
    "flight_number": "SQ 638",
    "pickup_address": "Changi Airport Terminal 3, Arrivals Hall B",
    "dropoff_address": "Marina Bay Sands Tower 1, 10 Bayfront Avenue",
    "car_type": "Toyota Alphard (7-seater)",
}

# Field order and headings for the page and for the prompts.
BOOKING_FIELDS: list[tuple[str, str]] = [
    ("reference", "Booking reference"),
    ("passenger", "Passenger"),
    ("pickup_time", "Pickup time"),
    ("flight_number", "Flight"),
    ("pickup_address", "Pickup"),
    ("dropoff_address", "Drop-off"),
    ("car_type", "Car"),
]


def booking_lines(booking: dict[str, str]) -> str:
    """The booking as labelled lines, the shape every prompt embeds."""
    return "\n".join(
        f"{heading}: {booking[key]}" for key, heading in BOOKING_FIELDS if key in booking
    )


# --------------------------------------------------------------------------
# The four jobs
# --------------------------------------------------------------------------

SHARED_RULES = (
    "You write dispatch copy for Nanyang Limousine, a chauffeur service in "
    "Singapore. Use only the facts in the booking you are given. Never invent a "
    "phone number, a price, a fare, an amount, or a booking detail that is not "
    "in the booking. Do not call the passenger by any name except the one given. "
    "Answer with the copy only: no preamble, no quotation marks, no explanation."
)


@dataclass(frozen=True)
class Job:
    key: str
    title: str
    rule: str  # how the limit is shown to a reader
    max_chars: int | None
    max_words: int | None
    single_line: bool
    instruction: str


JOBS: tuple[Job, ...] = (
    Job(
        key="whatsapp",
        title="WhatsApp confirmation",
        rule="at most 300 characters",
        max_chars=300,
        max_words=None,
        single_line=False,
        instruction=(
            "Write the WhatsApp message that confirms this booking to the passenger. "
            "Warm and professional, Singapore English. At most 300 characters. "
            "Include the booking reference, pickup time, pickup and drop-off, and "
            "the car type. Do not include a phone number or a price."
        ),
    ),
    Job(
        key="job_sheet",
        title="Driver job sheet",
        rule="at most 1200 characters",
        max_chars=1200,
        max_words=None,
        single_line=False,
        instruction=(
            "Write the driver's job sheet for this booking. Plain text, short "
            "labelled lines: booking reference, passenger, pickup time, flight, "
            "pickup, drop-off, car type. Add one line of driver notes: meet at "
            "Arrivals Hall B, monitor the flight, contact dispatch on the radio. "
            "At most 1200 characters. Do not include a phone number or a price."
        ),
    ),
    Job(
        key="subject",
        title="Email subject line",
        rule="at most 10 words",
        max_chars=None,
        max_words=10,
        single_line=True,
        instruction=(
            "Write the email subject line for this booking confirmation. At most "
            "10 words. One line. Do not include a price."
        ),
    ),
    Job(
        key="summary",
        title="Staff summary",
        rule="one line, at most 200 characters",
        max_chars=200,
        max_words=None,
        single_line=True,
        instruction=(
            "Write a one-line summary of this booking for the dispatch board: one "
            "sentence, no line breaks, at most 200 characters. Do not include a "
            "price."
        ),
    ),
)

JOBS_BY_KEY: dict[str, Job] = {job.key: job for job in JOBS}


def user_prompt(job: Job, booking: dict[str, str]) -> str:
    return f"Booking:\n{booking_lines(booking)}\n\nTask: {job.instruction}"


# --------------------------------------------------------------------------
# Checks — run in code after each job returns
# --------------------------------------------------------------------------

# A phone number, as a model would write one: an optional country prefix, then
# 7-15 digits with spaces, dots, dashes or brackets between them. Colons are
# excluded on purpose, so a time like 06:15 can never be read as a number.
_PHONE_RUN = re.compile(r"(?<![\w])(?:\+|00)?\d[\d\s().\-]{4,22}\d(?![\w])")
_DATE_LIKE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$|^\d{1,2}-\d{1,2}-\d{4}$")

# A price: a currency marker next to a number, or a number next to a currency
# word. A bare number is ambiguous (Terminal 3, SQ 638) and is not a finding.
_PRICE_SYMBOL = re.compile(
    r"(?:S\$|US\$|SGD|USD|MYR|RM|HK\$|\$|€|£)\s?\d[\d,]*(?:\.\d{1,2})?"
)
_PRICE_WORD = re.compile(
    r"(?<![\w.])\d[\d,]*(?:\.\d{1,2})?\s?(?:dollars?|bucks|ringgit|sgd|usd)(?![\w])",
    re.IGNORECASE,
)
_AMOUNT = re.compile(r"\d[\d,]*(?:\.\d{1,2})?")


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def find_phones(text: str) -> list[str]:
    """Every run of text in `text` that reads as a phone number."""
    found: list[str] = []
    for match in _PHONE_RUN.finditer(text):
        candidate = match.group(0).strip()
        if _DATE_LIKE.match(candidate):
            continue
        digits = _digits(candidate)
        if 7 <= len(digits) <= 15:
            found.append(candidate)
    return found


def _amounts(matches: list[re.Match[str]]) -> list[Decimal]:
    values: list[Decimal] = []
    for match in matches:
        amount = _AMOUNT.search(match.group(0))
        if not amount:
            continue
        try:
            values.append(Decimal(amount.group(0).replace(",", "")))
        except InvalidOperation:  # pragma: no cover - regex guarantees a number
            continue
    return values


def find_prices(text: str) -> list[Decimal]:
    """Every amount in `text` written with a currency marker."""
    return _amounts(list(_PRICE_SYMBOL.finditer(text)) + list(_PRICE_WORD.finditer(text)))


def _allowed_phones(booking: dict[str, str]) -> set[str]:
    allowed: set[str] = set()
    for value in booking.values():
        allowed.update(_digits(phone) for phone in find_phones(value))
    return allowed


def _allowed_prices(booking: dict[str, str]) -> set[Decimal]:
    allowed: set[Decimal] = set()
    for value in booking.values():
        allowed.update(find_prices(value))
    return allowed


@dataclass(frozen=True)
class Check:
    key: str
    label: str
    ok: bool
    detail: str


def check_output(job: Job, text: str, booking: dict[str, str]) -> list[Check]:
    """The length limit, then the two "nothing new" checks."""
    checks: list[Check] = []

    if job.max_words is not None:
        words = len(text.split())
        checks.append(
            Check(
                key="length",
                label=f"{words}/{job.max_words} words",
                ok=words <= job.max_words,
                detail=job.rule,
            )
        )
    elif job.max_chars is not None:
        count = len(text)
        checks.append(
            Check(
                key="length",
                label=f"{count}/{job.max_chars} characters",
                ok=count <= job.max_chars,
                detail=job.rule,
            )
        )
    if job.single_line:
        single = "\n" not in text.strip()
        checks.append(
            Check(
                key="single_line",
                label="one line",
                ok=single,
                detail="no line breaks",
            )
        )

    allowed_phones = _allowed_phones(booking)
    invented_phones = [
        phone for phone in find_phones(text) if _digits(phone) not in allowed_phones
    ]
    checks.append(
        Check(
            key="phone",
            label="no invented phone"
            if not invented_phones
            else f"invented phone: {invented_phones[0]}",
            ok=not invented_phones,
            detail="only a phone number the booking contains may appear",
        )
    )

    allowed_prices = _allowed_prices(booking)
    invented_prices = [p for p in find_prices(text) if p not in allowed_prices]
    checks.append(
        Check(
            key="price",
            label="no invented price"
            if not invented_prices
            else "invented price: " + ", ".join(str(p) for p in invented_prices[:3]),
            ok=not invented_prices,
            detail="only a price the booking contains may appear",
        )
    )
    return checks


# --------------------------------------------------------------------------
# Model access
# --------------------------------------------------------------------------

LLM_BASE_URL_ENV = "LLM_BASE_URL"
LLM_API_KEY_ENV = "LLM_API_KEY"
LLM_MODEL_ENV = "LLM_MODEL"

GATEWAY_BASE_URL_ENV = "ANTHROPIC_BASE_URL"
GATEWAY_API_KEY_ENV = "ANTHROPIC_AUTH_TOKEN"
GATEWAY_MODEL_ENV = "ANTHROPIC_MODEL"

DEFAULT_MODEL = "claude-sonnet-5-5"


class LLMError(Exception):
    """The model could not be reached or answered with nothing usable."""


@dataclass(frozen=True)
class LLMSettings:
    base_url: str
    api_key: str
    model: str
    source: str  # "LLM_*" or "workspace gateway"

    @property
    def chat_completions_url(self) -> str:
        """The OpenAI-compatible path, as fan-out calls it directly."""
        return self.base_url.rstrip("/") + "/v1/chat/completions"

    @property
    def openai_base_url(self) -> str:
        """The same endpoint as a client base URL, for the native OpenAI SDK.

        The SDK appends `/chat/completions` itself, so this stops at `/v1`.
        crew.py builds its LLM from this, which keeps the Crew page reading the
        same environment as the Fan-out page instead of a second configuration.
        """
        return self.base_url.rstrip("/") + "/v1"


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def llm_settings() -> LLMSettings | None:
    """The first complete configuration, dedicated vars before the gateway."""
    base_url = _env(LLM_BASE_URL_ENV)
    api_key = _env(LLM_API_KEY_ENV)
    model = _env(LLM_MODEL_ENV) or DEFAULT_MODEL
    if base_url and api_key:
        return LLMSettings(base_url, api_key, model, "LLM_*")

    base_url = _env(GATEWAY_BASE_URL_ENV)
    api_key = _env(GATEWAY_API_KEY_ENV)
    model = _env(GATEWAY_MODEL_ENV) or model
    if base_url and api_key:
        return LLMSettings(base_url, api_key, model, "workspace gateway")
    return None


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str


class GatewayLLM:
    """One OpenAI-compatible /v1/chat/completions call per job."""

    def __init__(
        self,
        settings: LLMSettings,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._timeout = timeout
        self._transport = transport

    async def complete(
        self, system: str, user: str, max_tokens: int = 700
    ) -> Completion:
        url = self._settings.chat_completions_url
        payload: dict[str, Any] = {
            "model": self._settings.model,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._settings.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMError(f"could not reach the model: {exc}") from None

        if response.status_code != 200:
            detail = response.text[:300]
            raise LLMError(f"model returned HTTP {response.status_code}: {detail}")
        try:
            body = response.json()
            choice = body["choices"][0]
            text = (choice["message"]["content"] or "").strip()
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError("model returned a response that is not a completion") from None
        if not text:
            # A reasoning model that runs out of budget returns an empty answer
            # with finish_reason "length": it spent every token thinking. Say
            # that, because "max_tokens too small" is the thing to fix.
            if choice.get("finish_reason") == "length":
                raise LLMError(
                    f"the model used all {max_tokens} tokens without writing an "
                    "answer (raise max_tokens for this job)"
                )
            raise LLMError("model returned an empty answer")

        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
        return Completion(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model=str(body.get("model") or self._settings.model),
        )


# --------------------------------------------------------------------------
# Running the jobs
# --------------------------------------------------------------------------

# Generous per job. A reasoning model spends this budget on hidden reasoning
# before it writes a single character of the answer — a short "one-line summary"
# burned 300 tokens on counting and still produced nothing — so these are sized
# for the reasoning, not for the copy. The length limits are enforced by
# check_output on the answer, never by starving the call.
MAX_TOKENS: dict[str, int] = {
    "whatsapp": 3000,
    "job_sheet": 3000,
    "subject": 2000,
    "summary": 2000,
}

Emit = Callable[[dict[str, Any]], None]


@dataclass
class JobResult:
    job: str
    title: str
    output: str
    error: str | None
    elapsed_ms: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    checks: list[Check]

    @property
    def ok(self) -> bool:
        return self.error is None and all(check.ok for check in self.checks)

    def event(self, phase: str) -> dict[str, Any]:
        return {
            "type": "job",
            "phase": phase,
            "job": self.job,
            "title": self.title,
            "output": self.output,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
            "tokens": {
                "prompt": self.prompt_tokens,
                "completion": self.completion_tokens,
                "total": self.total_tokens,
            },
            "checks": [
                {"key": c.key, "label": c.label, "ok": c.ok, "detail": c.detail}
                for c in self.checks
            ],
            "ok": self.ok,
        }


@dataclass
class PhaseResult:
    mode: str
    elapsed_seconds: float
    jobs: list[JobResult] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(job.total_tokens for job in self.jobs)

    @property
    def all_checks_passed(self) -> bool:
        return all(job.ok for job in self.jobs) and len(self.jobs) == len(JOBS)

    def event(self) -> dict[str, Any]:
        return {
            "type": "phase_result",
            "phase": self.mode,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "total_tokens": self.total_tokens,
            "prompt_tokens": sum(j.prompt_tokens for j in self.jobs),
            "completion_tokens": sum(j.completion_tokens for j in self.jobs),
            "checks_passed": self.all_checks_passed,
        }


class _LLMProto:
    async def complete(self, system: str, user: str, max_tokens: int = 700) -> Completion:
        raise NotImplementedError


async def run_job(llm: _LLMProto, job: Job, booking: dict[str, str]) -> JobResult:
    started = time.perf_counter()
    try:
        completion = await llm.complete(
            SHARED_RULES, user_prompt(job, booking), max_tokens=MAX_TOKENS[job.key]
        )
    except LLMError as exc:
        return JobResult(
            job=job.key,
            title=job.title,
            output="",
            error=str(exc),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            checks=[],
        )
    return JobResult(
        job=job.key,
        title=job.title,
        output=completion.text,
        error=None,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        total_tokens=completion.total_tokens,
        checks=check_output(job, completion.text, booking),
    )


async def run_sequential(
    llm: _LLMProto, booking: dict[str, str], emit: Emit
) -> PhaseResult:
    """Each call finishes before the next one starts."""
    emit({"type": "phase", "phase": "sequential"})
    started = time.perf_counter()
    result = PhaseResult(mode="sequential", elapsed_seconds=0.0)
    for job in JOBS:
        job_result = await run_job(llm, job, booking)
        result.jobs.append(job_result)
        emit(job_result.event("sequential"))
    result.elapsed_seconds = time.perf_counter() - started
    emit(result.event())
    return result


async def run_parallel(
    llm: _LLMProto, booking: dict[str, str], emit: Emit
) -> PhaseResult:
    """All four calls are in flight together; results are shown as they land."""
    emit({"type": "phase", "phase": "parallel"})
    started = time.perf_counter()
    result = PhaseResult(mode="parallel", elapsed_seconds=0.0)
    tasks = {
        asyncio.create_task(run_job(llm, job, booking)): job.key for job in JOBS
    }
    try:
        for finished in asyncio.as_completed(list(tasks)):
            job_result = await finished
            result.jobs.append(job_result)
            emit(job_result.event("parallel"))
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    result.elapsed_seconds = time.perf_counter() - started
    result.jobs.sort(key=lambda r: [job.key for job in JOBS].index(r.job))
    emit(result.event())
    return result


def _phase_dict(phase: PhaseResult) -> dict[str, Any]:
    return {
        "elapsed_seconds": round(phase.elapsed_seconds, 2),
        "total_tokens": phase.total_tokens,
        "prompt_tokens": sum(j.prompt_tokens for j in phase.jobs),
        "completion_tokens": sum(j.completion_tokens for j in phase.jobs),
        "checks_passed": phase.all_checks_passed,
        "jobs": [
            {
                "job": j.job,
                "title": j.title,
                "output": j.output,
                "error": j.error,
                "elapsed_ms": j.elapsed_ms,
                "tokens": j.total_tokens,
                "checks": [
                    {"key": c.key, "label": c.label, "ok": c.ok} for c in j.checks
                ],
            }
            for j in phase.jobs
        ],
    }


async def run_all(
    llm: _LLMProto, booking: dict[str, str], emit: Emit
) -> tuple[PhaseResult, PhaseResult]:
    """Sequential pass first, then the same jobs in parallel, then the summary."""
    sequential = await run_sequential(llm, booking, emit)
    parallel = await run_parallel(llm, booking, emit)
    speedup = (
        round(sequential.elapsed_seconds / parallel.elapsed_seconds, 2)
        if parallel.elapsed_seconds > 0
        else None
    )
    emit(
        {
            "type": "done",
            "sequential": _phase_dict(sequential),
            "parallel": _phase_dict(parallel),
            "total_tokens": sequential.total_tokens + parallel.total_tokens,
            "all_checks_passed": sequential.all_checks_passed
            and parallel.all_checks_passed,
            "speedup": speedup,
        }
    )
    return sequential, parallel


# --------------------------------------------------------------------------
# Rate limit — a global cap per hour, so a public URL cannot burn the quota
# --------------------------------------------------------------------------

class RateLimiter:
    """At most `limit` runs in any rolling `window_seconds`, process-wide.

    One run is one whole exercise (both passes, eight model calls). The clock is
    injectable so the tests do not have to sleep.
    """

    def __init__(
        self,
        limit: int = 20,
        window_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock
        self._stamps: list[float] = []
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._stamps and self._stamps[0] <= cutoff:
            self._stamps.pop(0)

    def status(self) -> tuple[int, float]:
        """(runs remaining, seconds until the oldest stamp expires)."""
        with self._lock:
            now = self._clock()
            self._prune(now)
            remaining = max(0, self.limit - len(self._stamps))
            reset_in = (
                max(0.0, self._stamps[0] + self.window_seconds - now)
                if self._stamps
                else 0.0
            )
            return remaining, reset_in

    def try_acquire(self) -> tuple[bool, float]:
        """Take one run slot. (False, seconds to wait) when the window is full."""
        with self._lock:
            now = self._clock()
            self._prune(now)
            if len(self._stamps) >= self.limit:
                return False, max(0.0, self._stamps[0] + self.window_seconds - now)
            self._stamps.append(now)
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._stamps.clear()