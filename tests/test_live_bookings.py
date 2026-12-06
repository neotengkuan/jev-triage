"""The Sample / Live switch: where the booking clerk reads bookings. No model, no Jev, no real booking app:
a small local HTTP server stands in for the booking app's /api/internal/triage-bookings."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import main  # noqa: E402
import triage  # noqa: E402

LIVE = [{
    "reference": "NL-2H4QT3", "status": "active", "passenger": "Test Passenger", "phone": "81813860",
    "pickup_time": "Fri 04 Dec 2026, 07:00", "flight_number": "SQ799",
    "pickup_address": "Changi Airport Terminal 4", "dropoff_address": "Tuas Checkpoint",
    "car_type": "Toyota Alphard / Vellfire (7-seater)", "fare": "S$1,151.00",
}]
TOKEN = "test-token-123"


@pytest.fixture()
def booking_app():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen["token"] = self.headers.get("X-Crew-Token")
            ok = seen["token"] == TOKEN
            body = json.dumps({"bookings": LIVE} if ok else {"detail": "Bad or missing crew token."}).encode()
            self.send_response(200 if ok else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/api/internal/triage-bookings", seen
    server.shutdown()


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(triage, "_live_cache", None)
    for name in ("TRIAGE_BOOKINGS", "TRIAGE_LIVE_URL", "CREW_LOOKUP_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def test_live_is_the_only_source(monkeypatch):
    assert triage.bookings_source() == "live"
    assert triage.BOOKINGS_PATH is None
    assert not (ROOT / "backend" / "data" / "bookings.json").exists()


def test_live_reads_the_booking_app_with_the_token(monkeypatch, booking_app):
    url, seen = booking_app
    monkeypatch.setenv("TRIAGE_BOOKINGS", "live")
    monkeypatch.setenv("TRIAGE_LIVE_URL", url)
    monkeypatch.setenv("CREW_LOOKUP_TOKEN", TOKEN)
    rows = triage.load_bookings()
    assert seen["token"] == TOKEN
    assert rows == LIVE


def test_live_rows_work_with_the_unchanged_lookup(monkeypatch, booking_app):
    url, _ = booking_app
    monkeypatch.setenv("TRIAGE_BOOKINGS", "live")
    monkeypatch.setenv("TRIAGE_LIVE_URL", url)
    monkeypatch.setenv("CREW_LOOKUP_TOKEN", TOKEN)
    found = triage.find_booking("my number is 8181 3860", triage.load_bookings())
    assert found and found["reference"] == "NL-2H4QT3"
    assert "Fare: S$1,151.00" in triage.booking_facts(found)


def test_a_wrong_token_stops_the_run_instead_of_guessing(monkeypatch, booking_app):
    url, _ = booking_app
    monkeypatch.setenv("TRIAGE_BOOKINGS", "live")
    monkeypatch.setenv("TRIAGE_LIVE_URL", url)
    monkeypatch.setenv("CREW_LOOKUP_TOKEN", "wrong")
    with pytest.raises(RuntimeError):
        triage.load_bookings()


def test_the_page_is_told_whether_live_is_available(monkeypatch):
    client = TestClient(main.app)
    assert client.get("/api/triage/config").json()["live_available"] is False
    monkeypatch.setenv("TRIAGE_LIVE_URL", "http://backend:8000/api/internal/triage-bookings")
    monkeypatch.setenv("CREW_LOOKUP_TOKEN", TOKEN)
    assert client.get("/api/triage/config").json()["live_available"] is True


def test_live_is_refused_when_not_set_up(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LLM_API_KEY", "x")
    monkeypatch.setenv("TYPESAFE_API_KEY", "x")
    client = TestClient(main.app)
    r = client.post("/api/triage/runs", json={"message": "hello", "source": "live"})
    assert r.status_code == 503 and "Live bookings" in r.json()["detail"]


def test_the_page_has_no_made_up_samples():
    html = (ROOT / "backend" / "triage.html").read_text(encoding="utf-8")
    assert 'id="sample"' not in html and "Sample (made up)" not in html
    assert 'source: "live"' in html
