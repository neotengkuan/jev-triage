"""6 Dec 2026: the booking app asks the crew for a draft over the private network."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import main  # noqa: E402


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("CREW_LOOKUP_TOKEN", "crew-test")
    script = tmp_path / "stub.py"
    script.write_text(
        "import sys, json\n"
        "msg = sys.stdin.read()\n"
        "print(json.dumps({'type': 'trace', 'kind': 'route', 'intent': 'change'}))\n"
        "print(json.dumps({'type': 'record', 'outcome': 'pass', 'reply': 'Hello ' + str(len(msg)),"
        " 'intent': 'change', 'urgent': False, 'reason': 'ok', 'confidence': 0.95}))\n")
    monkeypatch.setattr(main, "TRIAGE_SCRIPT", script)
    main._triage_busy = False
    yield TestClient(main.app)
    main._triage_busy = False


def test_needs_the_token(client):
    assert client.post("/api/internal/draft", json={"message": "hi"}).status_code == 403
    assert client.post("/api/internal/draft", json={"message": "hi"},
                       headers={"X-Crew-Token": "wrong"}).status_code == 403


def test_returns_the_final_record(client):
    r = client.post("/api/internal/draft", json={"message": "move my pickup"},
                    headers={"X-Crew-Token": "crew-test"})
    assert r.status_code == 200
    body = r.json()
    assert body["outcome"] == "pass" and body["reply"] == "Hello 14" and body["intent"] == "change"
    assert main._triage_busy is False
