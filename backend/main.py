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
from typing import AsyncIterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "limo_jev.py"
PAGE = HERE / "index.html"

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
    """The single page. This app ships no frontend container, so it serves /."""
    return HTMLResponse(PAGE.read_text(encoding="utf-8"))