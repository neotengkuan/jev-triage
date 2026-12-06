"""Jev Triage — run scripts/limo_jev.py from a button and watch its output live.

The triage logic is NOT reimplemented here. This backend runs the exact
`limo_jev.py` shipped next to it (a byte-identical copy of
`nanyanglimousine/scripts/limo_jev.py`) as a subprocess and streams its stdout
and stderr to the browser line by line over Server-Sent Events. Whatever the
script prints in a terminal — the header, the 11-row table, the failure text —
is what the page shows.

Why the script and not a port: the script is the audited artifact. Its
questions, thresholds and reasons live at the top of that one file and are
split across several functions; copying the table format or the rules into the
web app would create a second source of truth that drifts from the one tested.

The API key is read only from TYPESAFE_API_KEY (declared in .env.example,
write-only in the portal). It is passed to the child process through the
environment and never logged, echoed, or sent to the browser.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import hmac

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

import fanout

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "limo_jev.py"
PAGE = HERE / "index.html"
FANOUT_PAGE = HERE / "fanout.html"

API_KEY_ENV = "TYPESAFE_API_KEY"

# One run at a time. The tests make 11 sequential model calls and every run
# spends the owner's Jev quota, so two browser tabs must not race each other
# (and a tab left open must not let a click storm through).
_busy = False

# Hard ceiling for one run. The script allows 60 s per Jev attempt with one
# retry, so a pathological run is far longer than anyone will watch; this is
# the point where we stop it and say so rather than leaving the page hanging.
MAX_RUN_SECONDS = 420

MAX_MESSAGE_CHARS = 2000

# Longest single output line sent as one event. The shipped script's lines are
# far shorter; this only bounds memory if something unexpected is printed.
MAX_LINE_CHARS = 8192


def _clean(line: str) -> str:
    """Drop the line ending (and a stray carriage return from CRLF output)."""
    return line.rstrip("\r")


app = FastAPI(
    title="Jev Triage",
    description=(
        "Runs the Nanyang Limousine Jev traffic-light script and streams its "
        "verbose output to the page."
    ),
    version="1.0.0",
)


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Config(BaseModel):
    key_configured: bool = Field(
        description="Whether TYPESAFE_API_KEY is set for this environment."
    )
    script: str = Field(description="Filename of the script that runs.")
    test_case_count: int = Field(description="Messages in the built-in test suite.")
    max_run_seconds: int = Field(description="Watchdog limit for one run.")
    busy: bool = Field(description="Whether a run is in progress right now.")


class RunRequest(BaseModel):
    message: str | None = Field(
        default=None,
        max_length=MAX_MESSAGE_CHARS,
        description=(
            "Classify just this message. Omit it to run the built-in test suite."
        ),
    )
    draft: bool = Field(
        default=False,
        description=(
            "Treat a complete booking draft as existing. Only meaningful with "
            "`message`; the test suite carries its own draft setting per case."
        ),
    )


class RunSummary(BaseModel):
    exit_code: int = Field(description="The script's exit status.")
    elapsed_seconds: float = Field(description="Wall time of the run.")
    timed_out: bool = Field(description="True when the watchdog stopped the run.")


def _test_case_count() -> int:
    """How many cases the shipped script runs with no options.

    Counted by parsing the file rather than importing it, so a syntax-level
    change in the script can never fail the page: the count is cosmetic.
    """
    try:
        text = SCRIPT.read_text(encoding="utf-8")
        head, _, tail = text.partition("TEST_CASES: list[dict[str, Any]] = [")
        if not tail:
            return 0
        # Every case literal starts a line with four spaces then "{".
        return sum(1 for line in tail.splitlines() if line.startswith("    {"))
    except OSError:
        return 0


@app.get("/health", response_model=Health, tags=["platform"])
def health() -> Health:
    """Readiness probe. Must stay 200 whenever the process is serving."""
    return Health()


@app.get("/api/config", response_model=Config, tags=["triage"])
def config() -> Config:
    """What the page needs to draw itself. Carries no secret, only a boolean."""
    return Config(
        key_configured=bool(os.environ.get(API_KEY_ENV, "").strip()),
        script=SCRIPT.name,
        test_case_count=_test_case_count(),
        max_run_seconds=MAX_RUN_SECONDS,
        busy=_busy,
    )


@app.post("/api/runs", tags=["triage"])
def run(req: RunRequest) -> StreamingResponse:
    """Start the script and stream its output as Server-Sent Events.

    Each event is `data: {"type": ...}` on one line: `line` for a line of
    output, `stderr` for a line the script sent to stderr, `exit` with the
    exit status and elapsed time, or `error` for a problem starting the run.

    The response is not retried or cached by anything: no-cache headers and a
    15-second comment heartbeat keep proxies from closing an idle stream.
    """
    global _busy

    if req.draft and req.message is None:
        raise HTTPException(
            status_code=422,
            detail="--draft only applies with a single message; the test suite "
            "carries its own draft setting per case.",
        )
    if req.message is not None and not req.message.strip():
        raise HTTPException(status_code=422, detail="The message is empty.")

    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        # Not a 500: the app is working, it is simply not configured yet.
        raise HTTPException(
            status_code=503,
            detail=(
                f"{API_KEY_ENV} is not set for this environment, so the script has "
                "nothing to ask Jev with. Set it on the app's Settings page."
            ),
        )

    if _busy:
        raise HTTPException(
            status_code=409,
            detail="A run is already in progress. Wait for it to finish.",
        )
    _busy = True

    argv = [sys.executable, "-u", str(SCRIPT)]
    if req.message is not None:
        argv += ["--message", req.message]
        if req.draft:
            argv.append("--draft")

    return StreamingResponse(
        _stream(argv, key, req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            # nginx (and any other reverse proxy in the way) buffers by default.
            "X-Accel-Buffering": "no",
        },
    )


def _frame(kind: str, **fields: object) -> str:
    payload = {"type": kind, **fields}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream(
    argv: list[str], key: str, req: RunRequest
) -> AsyncIterator[str]:
    global _busy
    env = dict(os.environ)
    env[API_KEY_ENV] = key

    started = time.monotonic()
    # Readers push frames here; this generator drains it. Draining in the same
    # generator (rather than yielding inside the reader tasks) is what lets
    # stdout and stderr interleave in arrival order.
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    timed_out = False
    proc: asyncio.subprocess.Process | None = None

    try:
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=str(HERE),
                # Its own session, so the watchdog can take the whole group down
                # and no orphan keeps holding the key in its environment.
                start_new_session=True,
            )
        except OSError as exc:
            yield _frame("error", message=f"could not start the script: {exc}")
            return

        assert proc.stdout is not None and proc.stderr is not None

        async def read_stream(stream: asyncio.StreamReader, kind: str) -> None:
            # Read raw chunks and split lines here, rather than using
            # stream.readline(): the default reader limit is 64 KiB, and a
            # single longer line would make readline() raise ValueError on
            # every call. A line longer than MAX_LINE_CHARS is flushed in
            # pieces so memory stays bounded either way.
            pending = ""
            while True:
                remaining = started + MAX_RUN_SECONDS - time.monotonic()
                if remaining <= 0:
                    return
                try:
                    chunk = await asyncio.wait_for(stream.read(65536), remaining)
                except asyncio.TimeoutError:
                    return
                if not chunk:
                    break  # EOF
                pending += chunk.decode("utf-8", "replace")
                while "\n" in pending:
                    line, _, pending = pending.partition("\n")
                    await queue.put(_frame(kind, text=_clean(line)))
                # Flush an over-long unterminated line in pieces.
                while len(pending) > MAX_LINE_CHARS:
                    piece, pending = pending[:MAX_LINE_CHARS], pending[MAX_LINE_CHARS:]
                    await queue.put(_frame(kind, text=_clean(piece)))
            if pending:
                await queue.put(_frame(kind, text=_clean(pending)))

        async def read_all() -> None:
            try:
                await asyncio.gather(
                    read_stream(proc.stdout, "line"),
                    read_stream(proc.stderr, "stderr"),
                )
            finally:
                await queue.put(None)  # sentinel: both streams are done

        pumps = [asyncio.create_task(read_all())]
        try:
            # Drain frames as they arrive. A None sentinel means the child's
            # pipes hit EOF; that also happens when the wall-clock cap expires
            # inside read_stream, so the wait below still settles the process.
            while True:
                frame = await queue.get()
                if frame is None:
                    break
                yield frame

            remaining = started + MAX_RUN_SECONDS - time.monotonic()
            try:
                if remaining <= 0:
                    raise asyncio.TimeoutError
                await asyncio.wait_for(proc.wait(), remaining)
            except asyncio.TimeoutError:
                timed_out = True
                _kill(proc)
                await proc.wait()
        finally:
            for task in pumps:
                task.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)

        elapsed = round(time.monotonic() - started, 1)
        if timed_out:
            yield _frame(
                "error",
                message=(
                    f"Stopped after {MAX_RUN_SECONDS}s. Jev may be slow or "
                    "unreachable; the output above is everything that arrived."
                ),
            )
        yield _frame("exit", exit_code=proc.returncode, elapsed_seconds=elapsed,
                     timed_out=timed_out)
    finally:
        if proc is not None and proc.returncode is None:
            _kill(proc)
            try:
                await proc.wait()
            except Exception:  # noqa: BLE001 - best effort on cancel
                pass
        _busy = False


def _kill(proc: asyncio.subprocess.Process) -> None:
    """Take down the child and anything it started."""
    try:
        os.killpg(os.getpgid(proc.pid), 9)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def page() -> HTMLResponse:
    """The triage page. This app ships no frontend container, so it serves /."""
    return HTMLResponse(PAGE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Fan-out — four copy jobs from one sample booking, sequential then parallel.
# The logic lives in fanout.py; this section is the HTTP and SSE skin.
# --------------------------------------------------------------------------

# One whole exercise (both passes, eight model calls) at a time, and at most
# FANOUT_RUNS_PER_HOUR of them in any rolling hour. The page is public, so the
# hourly cap is what keeps a stranger from spending the class quota.
_fanout_busy = False
_fanout_limiter = fanout.RateLimiter(limit=20, window_seconds=3600.0)

FANOUT_MAX_RUN_SECONDS = 300


class FanoutConfig(BaseModel):
    llm_configured: bool = Field(
        description="Whether an LLM endpoint and key are present in the environment."
    )
    llm_source: str | None = Field(
        default=None, description="Which variable set supplied the configuration."
    )
    model: str | None = Field(default=None, description="The model the jobs call.")
    runs_per_hour: int = Field(description="Hard cap on fan-out runs in any hour.")
    runs_remaining: int = Field(description="Runs still allowed in the current hour.")
    reset_in_seconds: int = Field(
        description="Seconds until the oldest run leaves the window (0 when empty)."
    )
    busy: bool = Field(description="Whether a run is in progress right now.")
    sample_booking: dict[str, str] = Field(
        description="The made-up booking the jobs are given."
    )
    jobs: list[dict[str, Any]] = Field(description="The four jobs and their limits.")


class FanoutRunSummary(BaseModel):
    sequential_seconds: float
    parallel_seconds: float
    speedup: float | None
    total_tokens: int
    all_checks_passed: bool


@app.get("/api/fanout/config", response_model=FanoutConfig, tags=["fanout"])
def fanout_config() -> FanoutConfig:
    """What the page needs to draw itself. Carries no secret, only a boolean."""
    settings = fanout.llm_settings()
    remaining, reset_in = _fanout_limiter.status()
    return FanoutConfig(
        llm_configured=settings is not None,
        llm_source=settings.source if settings else None,
        model=settings.model if settings else None,
        runs_per_hour=_fanout_limiter.limit,
        runs_remaining=remaining,
        reset_in_seconds=int(reset_in),
        busy=_fanout_busy,
        sample_booking=fanout.SAMPLE_BOOKING,
        jobs=[
            {"key": job.key, "title": job.title, "rule": job.rule}
            for job in fanout.JOBS
        ],
    )


@app.post("/api/fanout/runs", tags=["fanout"])
def fanout_run() -> StreamingResponse:
    """Run the four jobs sequentially, then in parallel, streaming the results.

    There is no request body: the booking is the fixed sample. Events are
    `phase` (a pass is starting), `job` (one job's output and checks), `phase_result`
    (a pass's stopwatch and tokens), `done` (both passes and the comparison), and
    `error` for a problem before the first call.
    """
    global _fanout_busy

    if fanout.llm_settings() is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM is configured. Set LLM_BASE_URL and LLM_API_KEY (and "
                "optionally LLM_MODEL), or ANTHROPIC_BASE_URL and "
                "ANTHROPIC_AUTH_TOKEN, for this environment."
            ),
        )
    if _fanout_busy:
        raise HTTPException(
            status_code=409,
            detail="A fan-out run is already in progress. Wait for it to finish.",
        )
    acquired, wait_seconds = _fanout_limiter.try_acquire()
    if not acquired:
        raise HTTPException(
            status_code=429,
            detail=(
                f"The hourly limit of {_fanout_limiter.limit} fan-out runs is used "
                f"up. Try again in {int(wait_seconds) + 1} seconds."
            ),
            headers={"Retry-After": str(int(wait_seconds) + 1)},
        )
    _fanout_busy = True

    return StreamingResponse(
        _fanout_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _fanout_stream() -> AsyncIterator[str]:
    global _fanout_busy
    settings = fanout.llm_settings()
    assert settings is not None  # fanout_run checked before we were created
    llm = fanout.GatewayLLM(settings)

    # Events are produced inside a worker task and drained here, so a client that
    # disconnects cancels the work instead of leaving eight calls running.
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def emit(event: dict[str, Any]) -> None:
        queue.put_nowait(event)

    async def produce() -> None:
        try:
            await fanout.run_all(llm, fanout.SAMPLE_BOOKING, emit)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported to the page, not raised
            emit({"type": "error", "message": f"the run failed: {exc}"})
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(produce())
    started = time.monotonic()
    try:
        while True:
            remaining = started + FANOUT_MAX_RUN_SECONDS - time.monotonic()
            if remaining <= 0:
                yield _frame(
                    "error",
                    message=(
                        f"Stopped after {FANOUT_MAX_RUN_SECONDS}s. The model may be "
                        "slow or unreachable; the results above are what arrived."
                    ),
                )
                break
            try:
                event = await asyncio.wait_for(queue.get(), remaining)
            except asyncio.TimeoutError:
                continue  # the cap check above runs again and reports
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    finally:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        _fanout_busy = False


@app.get("/fanout", response_class=HTMLResponse, include_in_schema=False)
def fanout_page() -> HTMLResponse:
    """The Fan-out page."""
    return HTMLResponse(FANOUT_PAGE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Crew — a two-agent CrewAI crew, streamed the same way limo_jev.py is.
# The crew itself lives in crew.py; this section runs it and forwards its
# stdout/stderr. It reads the same LLM settings as the Fan-out page.
# --------------------------------------------------------------------------

CREW_SCRIPT = HERE / "crew.py"
CREW_PAGE = HERE / "crew.html"

# Must match crew.PINNED_CREWAI and requirements.txt. crew.py refuses to run on
# any other version, so a drifted pin fails loudly instead of silently.
CREW_PINNED_VERSION = "1.15.44"
CREW_MAX_MESSAGE_CHARS = 2000

# Mirrors triage.MAX_ROUNDS; the Crew page's config reports it.
TRIAGE_PINNED_MAX_ROUNDS = 3

# crewai loads a lot of modules on a cold start, then makes two model calls.
# Five minutes is generous for that and still bounds a hung run.
CREW_MAX_RUN_SECONDS = 300

_crew_busy = False
_crew_limiter = fanout.RateLimiter(limit=20, window_seconds=3600.0)


class CrewConfig(BaseModel):
    llm_configured: bool = Field(
        description="Whether an LLM endpoint and key are present in the environment."
    )
    llm_source: str | None = Field(default=None, description="Which variable set supplied it.")
    model: str | None = Field(default=None, description="The model the crew's agents call.")
    crewai_version: str | None = Field(
        default=None,
        description="The installed crewai version, or null when crewai is not installed.",
    )
    pinned_version: str = Field(description="The crewai version this app pins.")
    runs_per_hour: int = Field(description="Hard cap on crew runs in any hour.")
    runs_remaining: int = Field(description="Runs still allowed in the current hour.")
    reset_in_seconds: int = Field(
        description="Seconds until the oldest run leaves the window (0 when empty)."
    )
    busy: bool = Field(description="Whether a run is in progress right now.")
    max_message_chars: int = Field(description="Longest message the page accepts.")


def _crewai_version() -> str | None:
    """The installed crewai version, or None when it is not installed.

    Read from distribution metadata rather than by importing crewai: importing
    it takes seconds and pulls in most of its dependency tree, and the config
    endpoint must stay cheap.
    """
    try:
        from importlib.metadata import version

        return version("crewai")
    except Exception:  # noqa: BLE001 - any failure means "not installed"
        return None


@app.get("/api/crew/config", response_model=CrewConfig, tags=["crew"])
def crew_config() -> CrewConfig:
    """What the Crew page needs to draw itself. Carries no secret, only a boolean."""
    settings = fanout.llm_settings()
    remaining, reset_in = _crew_limiter.status()
    return CrewConfig(
        llm_configured=settings is not None,
        llm_source=settings.source if settings else None,
        model=settings.model if settings else None,
        crewai_version=_crewai_version(),
        pinned_version=CREW_PINNED_VERSION,
        runs_per_hour=_crew_limiter.limit,
        runs_remaining=remaining,
        reset_in_seconds=int(reset_in),
        busy=_crew_busy,
        max_message_chars=CREW_MAX_MESSAGE_CHARS,
    )


class CrewRunRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=CREW_MAX_MESSAGE_CHARS,
        description="The dispatcher's message for the crew to reply to.",
    )


@app.post("/api/crew/runs", tags=["crew"])
def crew_run(req: CrewRunRequest) -> StreamingResponse:
    """Run the crew and stream its verbose output as Server-Sent Events.

    Each frame is one JSON object: `line` or `stderr` for a line of the crew's
    output, `exit` with the exit status and elapsed time, `error` for a problem
    before the crew started.
    """
    global _crew_busy

    if not req.message.strip():
        raise HTTPException(status_code=422, detail="The message is empty.")
    if fanout.llm_settings() is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM is configured. Set LLM_BASE_URL and LLM_API_KEY (and "
                "optionally LLM_MODEL), or ANTHROPIC_BASE_URL and "
                "ANTHROPIC_AUTH_TOKEN, for this environment."
            ),
        )
    if _crewai_version() is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "crewai is not installed in this environment. The app requires "
                f"crewai=={CREW_PINNED_VERSION}; check the deploy requirements."
            ),
        )
    if _crew_busy:
        raise HTTPException(
            status_code=409,
            detail="A crew run is already in progress. Wait for it to finish.",
        )
    acquired, wait_seconds = _crew_limiter.try_acquire()
    if not acquired:
        raise HTTPException(
            status_code=429,
            detail=(
                f"The hourly limit of {_crew_limiter.limit} crew runs is used up. "
                f"Try again in {int(wait_seconds) + 1} seconds."
            ),
            headers={"Retry-After": str(int(wait_seconds) + 1)},
        )
    _crew_busy = True

    return StreamingResponse(
        _crew_stream(req.message),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _crew_stream(message: str) -> AsyncIterator[str]:
    global _crew_busy
    env = dict(os.environ)
    started = time.monotonic()
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    timed_out = False
    proc: asyncio.subprocess.Process | None = None

    try:
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-u",
                str(CREW_SCRIPT),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=str(HERE),
                start_new_session=True,
            )
        except OSError as exc:
            yield _frame("error", message=f"could not start the crew: {exc}")
            return

        assert proc.stdin is not None
        # The message goes in on stdin, never on the argument list.
        proc.stdin.write(message.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        assert proc.stdout is not None and proc.stderr is not None

        async def read_stream(stream: asyncio.StreamReader, kind: str) -> None:
            pending = ""
            while True:
                remaining = started + CREW_MAX_RUN_SECONDS - time.monotonic()
                if remaining <= 0:
                    return
                try:
                    chunk = await asyncio.wait_for(stream.read(65536), remaining)
                except asyncio.TimeoutError:
                    return
                if not chunk:
                    break
                pending += chunk.decode("utf-8", "replace")
                while "\n" in pending:
                    line, _, pending = pending.partition("\n")
                    await queue.put(_frame(kind, text=_clean(line)))
                while len(pending) > MAX_LINE_CHARS:
                    piece, pending = pending[:MAX_LINE_CHARS], pending[MAX_LINE_CHARS:]
                    await queue.put(_frame(kind, text=_clean(piece)))
            if pending:
                await queue.put(_frame(kind, text=_clean(pending)))

        async def read_all() -> None:
            try:
                await asyncio.gather(
                    read_stream(proc.stdout, "line"),
                    read_stream(proc.stderr, "stderr"),
                )
            finally:
                await queue.put(None)

        pumps = [asyncio.create_task(read_all())]
        try:
            while True:
                frame = await queue.get()
                if frame is None:
                    break
                yield frame

            remaining = started + CREW_MAX_RUN_SECONDS - time.monotonic()
            try:
                if remaining <= 0:
                    raise asyncio.TimeoutError
                await asyncio.wait_for(proc.wait(), remaining)
            except asyncio.TimeoutError:
                timed_out = True
                _kill(proc)
                await proc.wait()
        finally:
            for task in pumps:
                task.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)

        elapsed = round(time.monotonic() - started, 1)
        if timed_out:
            yield _frame(
                "error",
                message=(
                    f"Stopped after {CREW_MAX_RUN_SECONDS}s. The crew may be slow "
                    "or the model unreachable; the output above is what arrived."
                ),
            )
        yield _frame("exit", exit_code=proc.returncode, elapsed_seconds=elapsed,
                     timed_out=timed_out)
    finally:
        if proc is not None and proc.returncode is None:
            _kill(proc)
            try:
                await proc.wait()
            except Exception:  # noqa: BLE001 - best effort on cancel
                pass
        _crew_busy = False


@app.get("/crew", response_class=HTMLResponse, include_in_schema=False)
def crew_page() -> HTMLResponse:
    """The Crew page."""
    return HTMLResponse(CREW_PAGE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Triage crew — Jev routes, a clerk/ writer/ checker crew drafts, nothing sends.
# The crew lives in triage.py; this section runs it and forwards its output.
# --------------------------------------------------------------------------

TRIAGE_SCRIPT = HERE / "triage.py"
TRIAGE_PAGE = HERE / "triage.html"

TRIAGE_MAX_RUN_SECONDS = 420
TRIAGE_MAX_MESSAGE_CHARS = 2000
TRIAGE_ROUTER_MIN_CONFIDENCE = 0.8

_triage_busy = False
# Triage-crew runs are capped at TRIAGE_RUNS_PER_HOUR in any rolling hour. The
# default is 100, not the 20 the other pages use: this page is the one staff demo
# from directly. The cap is per-process state, so a restart (a redeploy, or a
# variable change rolling the pod) starts a fresh window — that is also how the
# count is reset when the limit changes.
TRIAGE_RUNS_PER_HOUR = 100
_triage_limiter = fanout.RateLimiter(limit=TRIAGE_RUNS_PER_HOUR, window_seconds=3600.0)


class TriageConfig(BaseModel):
    llm_configured: bool = Field(
        description="Whether an LLM endpoint and key are present in the environment."
    )
    jev_configured: bool = Field(
        description="Whether TYPESAFE_API_KEY is set, so the router can ask Jev."
    )
    llm_source: str | None = Field(default=None, description="Which variable set supplied the LLM.")
    model: str | None = Field(default=None, description="The model the crew's agents call.")
    crewai_version: str | None = Field(
        default=None, description="The installed crewai version, or null when absent."
    )
    pinned_version: str = Field(description="The crewai version this app pins.")
    router_min_confidence: float = Field(
        description="Below this Jev confidence the crew stops and staff decide."
    )
    max_rounds: int = Field(description="Most writer/ checker rounds in one run.")
    max_message_chars: int = Field(description="Longest message the page accepts.")
    runs_per_hour: int = Field(description="Hard cap on runs in any hour.")
    runs_remaining: int = Field(description="Runs still allowed in the current hour.")
    reset_in_seconds: int = Field(
        description="Seconds until the oldest run leaves the window (0 when empty)."
    )
    busy: bool = Field(description="Whether a run is in progress right now.")
    live_available: bool = Field(
        default=False,
        description="Whether the Live switch can read bookings from the booking app on this server.",
    )
    sample_messages: list[dict[str, str]] = Field(
        description="The made-up sample messages, for the page's picker."
    )


@app.get("/api/triage/config", response_model=TriageConfig, tags=["triage-crew"])
def triage_config() -> TriageConfig:
    """What the Triage-crew page needs to draw itself. Carries no secret."""
    settings = fanout.llm_settings()
    remaining, reset_in = _triage_limiter.status()
    samples: list[dict[str, str]] = []      # no made-up messages (6 Dec 2026): staff type real ones
    return TriageConfig(
        llm_configured=settings is not None,
        jev_configured=bool(os.environ.get(API_KEY_ENV, "").strip()),
        llm_source=settings.source if settings else None,
        model=settings.model if settings else None,
        crewai_version=_crewai_version(),
        pinned_version=CREW_PINNED_VERSION,
        router_min_confidence=TRIAGE_ROUTER_MIN_CONFIDENCE,
        max_rounds=TRIAGE_PINNED_MAX_ROUNDS,
        max_message_chars=TRIAGE_MAX_MESSAGE_CHARS,
        runs_per_hour=_triage_limiter.limit,
        runs_remaining=remaining,
        reset_in_seconds=int(reset_in),
        busy=_triage_busy,
        live_available=_triage_live_configured(),
        sample_messages=samples,
    )


class TriageRunRequest(BaseModel):
    message: str | None = Field(
        default=None,
        max_length=TRIAGE_MAX_MESSAGE_CHARS,
        description="The customer message.",
    )
    source: Literal["live"] = Field(
        default="live",
        description="Where the clerk looks bookings up: the booking app (the only source).",
    )


@app.post("/api/triage/runs", tags=["triage-crew"])
def triage_run(req: TriageRunRequest) -> StreamingResponse:
    """Run the triage crew on one message and stream its trace as SSE.

    Frames: `trace` (route, agent, tool, round events — each carries its round
    number where one applies), `record` (the clerk's facts, then each round's
    draft and checks, then the final outcome), `line`/`stderr` for anything the
    crew prints that is not one of those, `exit`, and `error`.
    """
    global _triage_busy

    message = (req.message or "").strip()
    if not message:
        raise HTTPException(
            status_code=422,
            detail="Type the customer's message.",
        )
    if fanout.llm_settings() is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM is configured. Set LLM_BASE_URL and LLM_API_KEY (and "
                "optionally LLM_MODEL), or ANTHROPIC_BASE_URL and "
                "ANTHROPIC_AUTH_TOKEN, for this environment."
            ),
        )
    if not os.environ.get(API_KEY_ENV, "").strip():
        raise HTTPException(
            status_code=503,
            detail=(
                f"{API_KEY_ENV} is not set, so the router cannot ask Jev which "
                "intent the message is. Set it on the app's Settings page."
            ),
        )
    if _crewai_version() is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "crewai is not installed in this environment. The app requires "
                f"crewai=={CREW_PINNED_VERSION}; check the deploy requirements."
            ),
        )
    if not _triage_live_configured():
        raise HTTPException(
            status_code=503,
            detail="Live bookings are not set up on this server (TRIAGE_LIVE_URL, CREW_LOOKUP_TOKEN).",
        )
    if _triage_busy:
        raise HTTPException(
            status_code=409,
            detail="A triage run is already in progress. Wait for it to finish.",
        )
    acquired, wait_seconds = _triage_limiter.try_acquire()
    if not acquired:
        raise HTTPException(
            status_code=429,
            detail=(
                f"The hourly limit of {_triage_limiter.limit} triage runs is used "
                f"up. Try again in {int(wait_seconds) + 1} seconds."
            ),
            headers={"Retry-After": str(int(wait_seconds) + 1)},
        )
    _triage_busy = True

    return StreamingResponse(
        _triage_stream(message, req.source),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _triage_live_configured() -> bool:
    return bool(os.environ.get("TRIAGE_LIVE_URL", "").strip()
                and os.environ.get("CREW_LOOKUP_TOKEN", "").strip())


class DraftRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@app.post("/api/internal/draft", include_in_schema=False)
async def internal_draft(req: DraftRequest, x_crew_token: str | None = Header(default=None)):
    """For the booking app only (6 Dec 2026): a customer message from their booking page,
    triaged and drafted by the full crew, answered as one JSON object.

    Reached over the servers' private network, never through the staff login; the shared
    CREW_LOOKUP_TOKEN is the lock. One run at a time, like the page: it waits its turn."""
    global _triage_busy
    expected = os.environ.get("CREW_LOOKUP_TOKEN", "").strip()
    if not expected or not x_crew_token or not hmac.compare_digest(x_crew_token, expected):
        raise HTTPException(status_code=403, detail="not allowed")
    for _ in range(120):
        if not _triage_busy:
            break
        await asyncio.sleep(1)
    else:
        raise HTTPException(status_code=409, detail="the crew is busy")
    _triage_busy = True
    final: dict = {}
    error = None
    async for frame in _triage_stream(req.message.strip(), "live"):
        try:
            item = json.loads(frame[len("data: "):].strip()) if frame.startswith("data: ") else None
        except ValueError:
            item = None
        if not isinstance(item, dict):
            continue
        if item.get("type") == "record" and "outcome" in item:
            final = item
        elif item.get("type") == "error":
            error = item.get("message")
    if not final:
        return {"outcome": "staff decides", "reply": None, "intent": None, "urgent": False,
                "reason": error or "the crew gave no answer"}
    return {key: final.get(key) for key in ("outcome", "reply", "intent", "urgent", "reason", "confidence")}


async def _triage_stream(message: str, source: str = "live") -> AsyncIterator[str]:
    """Run triage.py and forward its stdout/stderr, exactly as _crew_stream does.

    Its stdout lines that are JSON objects with a `type` of `trace` or `record`
    are forwarded as-is, so the page gets the structured trace; everything else
    is forwarded as a `line`.
    """
    global _triage_busy
    env = dict(os.environ)
    env["TRIAGE_BOOKINGS"] = "live"
    started = time.monotonic()
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    timed_out = False
    proc: asyncio.subprocess.Process | None = None

    try:
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-u",
                str(TRIAGE_SCRIPT),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=str(HERE),
                start_new_session=True,
            )
        except OSError as exc:
            yield _frame("error", message=f"could not start the triage crew: {exc}")
            return

        assert proc.stdin is not None
        proc.stdin.write(message.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        assert proc.stdout is not None and proc.stderr is not None

        async def read_stream(stream: asyncio.StreamReader, kind: str) -> None:
            pending = ""
            while True:
                remaining = started + TRIAGE_MAX_RUN_SECONDS - time.monotonic()
                if remaining <= 0:
                    return
                try:
                    chunk = await asyncio.wait_for(stream.read(65536), remaining)
                except asyncio.TimeoutError:
                    return
                if not chunk:
                    break
                pending += chunk.decode("utf-8", "replace")
                while "\n" in pending:
                    line, _, pending = pending.partition("\n")
                    await queue.put(_structured_or_line(kind, _clean(line)))
                while len(pending) > MAX_LINE_CHARS:
                    piece, pending = pending[:MAX_LINE_CHARS], pending[MAX_LINE_CHARS:]
                    await queue.put(_frame(kind, text=_clean(piece)))
            if pending:
                await queue.put(_structured_or_line(kind, _clean(pending)))

        async def read_all() -> None:
            try:
                await asyncio.gather(
                    read_stream(proc.stdout, "line"),
                    read_stream(proc.stderr, "stderr"),
                )
            finally:
                await queue.put(None)

        pumps = [asyncio.create_task(read_all())]
        try:
            while True:
                frame = await queue.get()
                if frame is None:
                    break
                yield frame

            remaining = started + TRIAGE_MAX_RUN_SECONDS - time.monotonic()
            try:
                if remaining <= 0:
                    raise asyncio.TimeoutError
                await asyncio.wait_for(proc.wait(), remaining)
            except asyncio.TimeoutError:
                timed_out = True
                _kill(proc)
                await proc.wait()
        finally:
            for task in pumps:
                task.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)

        elapsed = round(time.monotonic() - started, 1)
        if timed_out:
            yield _frame(
                "error",
                message=(
                    f"Stopped after {TRIAGE_MAX_RUN_SECONDS}s. The crew may be slow "
                    "or the model unreachable; the trace above is what arrived."
                ),
            )
        yield _frame("exit", exit_code=proc.returncode, elapsed_seconds=elapsed,
                     timed_out=timed_out)
    finally:
        if proc is not None and proc.returncode is None:
            _kill(proc)
            try:
                await proc.wait()
            except Exception:  # noqa: BLE001 - best effort on cancel
                pass
        _triage_busy = False


def _structured_or_line(kind: str, text: str) -> str:
    """A trace/record line is forwarded as JSON; anything else as a plain line."""
    if kind == "line" and text.startswith("{"):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and payload.get("type") in ("trace", "record"):
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    return _frame(kind, text=text)


@app.get("/triage-crew", response_class=HTMLResponse, include_in_schema=False)
def triage_crew_page() -> HTMLResponse:
    """The Triage-crew page."""
    return HTMLResponse(TRIAGE_PAGE.read_text(encoding="utf-8"))