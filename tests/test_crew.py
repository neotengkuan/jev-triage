"""Tests for the Crew page: config, the pin, and the streaming HTTP surface.

The crew itself is not run here — a run costs two real model calls and takes
seconds. These tests cover the parts that can be checked without one: the
config endpoint, the pin reporting, the request validation, the subprocess
plumbing (with a stand-in script) and the SSE framing.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import fanout  # noqa: E402
import main  # noqa: E402


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway.test")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-test")
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")
    main._crew_limiter = fanout.RateLimiter(limit=20, window_seconds=3600)
    main._crew_busy = False
    yield TestClient(main.app)
    main._crew_busy = False


# --------------------------------------------------------------------------
# The pin
# --------------------------------------------------------------------------


def test_the_pin_matches_in_all_three_places() -> None:
    """requirements.txt, main.CREW_PINNED_VERSION and crew.PINNED_CREWAI agree.

    crew.py refuses to run on any other version, so a drift between these is
    the difference between a loud failure and a silent one.
    """
    requirements = (ROOT / "backend" / "requirements.txt").read_text()
    match = re.search(r"^crewai==(\S+)$", requirements, re.MULTILINE)
    assert match, "requirements.txt must pin crewai==<version>"
    pinned = match.group(1)
    assert pinned == main.CREW_PINNED_VERSION
    assert pinned == "1.15.44"

    crew_source = (ROOT / "backend" / "crew.py").read_text()
    assert f'PINNED_CREWAI = "{pinned}"' in crew_source


def test_installed_crewai_is_the_pin() -> None:
    # Runs in any environment that has the requirements installed; skips where
    # crewai is absent (a bare test venv), so this never fails for want of it.
    pytest.importorskip("crewai")
    assert main._crewai_version() == main.CREW_PINNED_VERSION


def test_crewai_version_is_none_when_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata

    def boom(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", boom)
    assert main._crewai_version() is None


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


def test_crew_config_reports_the_pin_and_the_quota(client: TestClient) -> None:
    body = client.get("/api/crew/config").json()
    assert body["pinned_version"] == "1.15.44"
    assert body["llm_configured"] is True
    assert body["model"] == "test-model"
    assert body["runs_per_hour"] == 20
    assert body["max_message_chars"] == 2000


def test_crew_config_is_honest_when_nothing_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    body = TestClient(main.app).get("/api/crew/config").json()
    assert body["llm_configured"] is False
    assert body["model"] is None


# --------------------------------------------------------------------------
# Refusals before anything runs
# --------------------------------------------------------------------------


def test_run_is_refused_when_no_llm_is_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(main, "_crew_busy", False)
    body = TestClient(main.app).post("/api/crew/runs", json={"message": "hello"})
    assert body.status_code == 503


def test_run_is_refused_when_crewai_is_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "_crewai_version", lambda: None)
    body = client.post("/api/crew/runs", json={"message": "hello"})
    assert body.status_code == 503
    assert "crewai is not installed" in body.json()["detail"]


def test_empty_message_is_refused(client: TestClient) -> None:
    assert client.post("/api/crew/runs", json={"message": ""}).status_code == 422
    assert client.post("/api/crew/runs", json={"message": "   "}).status_code == 422


def test_overlong_message_is_refused(client: TestClient) -> None:
    body = client.post("/api/crew/runs", json={"message": "x" * 2001})
    assert body.status_code == 422


def test_a_second_run_is_refused_while_one_is_in_progress(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "_crew_busy", True)
    body = client.post("/api/crew/runs", json={"message": "hello"})
    assert body.status_code == 409


def test_run_is_refused_with_429_after_the_hourly_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    main._crew_limiter = fanout.RateLimiter(limit=1, window_seconds=3600)
    monkeypatch.setattr(main, "CREW_SCRIPT", _stub_script())

    first = client.post("/api/crew/runs", json={"message": "hello"})
    assert first.status_code == 200
    first.read()

    second = client.post("/api/crew/runs", json={"message": "hello"})
    assert second.status_code == 429
    assert "Retry-After" in second.headers


# --------------------------------------------------------------------------
# The subprocess plumbing, with a stand-in script
# --------------------------------------------------------------------------


def _stub_script(tmp_path: Path | None = None) -> Path:
    """A stand-in for crew.py that echoes stdin and exits 0."""
    path = (tmp_path or Path("/tmp")) / "crew_stub.py"
    path.write_text(
        "import sys\n"
        "message = sys.stdin.read().strip()\n"
        "print('FIRST LINE')\n"
        "print('GOT: ' + message)\n"
        "print('to stderr', file=sys.stderr)\n"
    )
    return path


def test_stream_forwards_stdout_and_stderr_and_the_exit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(main, "CREW_SCRIPT", _stub_script(tmp_path))

    with client.stream("POST", "/api/crew/runs", json={"message": "hello crew"}) as r:
        assert r.status_code == 200
        body = "".join(r.iter_text())

    frames = [
        json.loads(line[len("data: "):])
        for line in body.splitlines()
        if line.startswith("data: ")
    ]
    lines = [f["text"] for f in frames if f["type"] == "line"]
    stderr = [f["text"] for f in frames if f["type"] == "stderr"]

    assert "FIRST LINE" in lines
    # The message reached the child on stdin, not on its argument list.
    assert "GOT: hello crew" in lines
    assert "to stderr" in stderr
    assert frames[-1]["type"] == "exit"
    assert frames[-1]["exit_code"] == 0
    assert frames[-1]["timed_out"] is False


def test_the_message_never_reaches_the_command_line() -> None:
    """crew_run passes only the interpreter and the script to the child.

    The message travels on stdin, so it cannot show up in a process list.
    """
    source = (ROOT / "backend" / "main.py").read_text()
    body = source.split("async def _crew_stream", 1)[1].split("def crew_page", 1)[0]
    assert '"-u",' in body
    assert "str(CREW_SCRIPT)" in body
    assert "proc.stdin.write(message" in body
    assert "--message" not in body


def test_a_failing_script_still_reports_an_exit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bad = tmp_path / "crew_bad.py"
    bad.write_text("import sys\nprint('boom', file=sys.stderr)\nsys.exit(2)\n")
    monkeypatch.setattr(main, "CREW_SCRIPT", bad)

    with client.stream("POST", "/api/crew/runs", json={"message": "hello"}) as r:
        body = "".join(r.iter_text())

    frames = [json.loads(l[6:]) for l in body.splitlines() if l.startswith("data: ")]
    assert frames[-1]["type"] == "exit"
    assert frames[-1]["exit_code"] == 2
    assert any(f["type"] == "stderr" and "boom" in f["text"] for f in frames)


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------


def test_crew_page_is_served(client: TestClient) -> None:
    response = client.get("/crew")
    assert response.status_code == 200
    assert "Run the crew" in response.text
    assert "/api/crew/runs" in response.text


def test_every_page_links_to_the_others(client: TestClient) -> None:
    triage = client.get("/").text
    fanout_page = client.get("/fanout").text
    crew = client.get("/crew").text
    assert 'href="/fanout"' in triage and 'href="/crew"' in triage
    assert 'href="/crew"' in fanout_page and 'href="/"' in fanout_page
    assert 'href="/fanout"' in crew and 'href="/"' in crew