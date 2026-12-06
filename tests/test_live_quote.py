"""6 Dec 2026: fare questions are priced by the chatbot's own engine (knowledge.json + Google road
distance, its POST /quote), not the made-up table. A local HTTP server stands in for the chatbot API."""
from __future__ import annotations

import json
import sys
import threading
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import checks  # noqa: E402
import triage  # noqa: E402

MESSAGE = ("How much will it cost from Changi Terminal 3 to Marina Bay Sands in an Alphard "
           "on a Friday morning?")
ANSWER = {"lines": [{"item": "Base fare (airport arrival)", "sgd": 95.0}], "total_sgd": 95.0,
          "service": "airport_arrival", "legs_km": [20.4], "route_source": "google"}


@pytest.fixture()
def chat_api(monkeypatch):
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            seen["path"] = self.path
            seen["key"] = self.headers.get("x-api-key")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps(ANSWER).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("CHAT_API_URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setenv("CHAT_API_KEY", "k-123")
    yield seen
    server.shutdown()


def test_route_is_cut_before_the_car_and_the_day():
    assert triage.route_from_text(MESSAGE) == ("Changi Terminal 3", ["Marina Bay Sands"])
    assert triage.route_from_text("from Jurong East in a V-Class to Sentosa then VivoCity?") == (
        "Jurong East", ["Sentosa", "VivoCity"])
    assert triage.route_from_text("how much to the airport?") is None


def test_live_quote_uses_the_chatbot(chat_api):
    fare, facts = triage.fare_for(MESSAGE)
    assert chat_api["path"] == "/quote" and chat_api["key"] == "k-123"
    assert chat_api["body"] == {"origin": "Changi Terminal 3", "destinations": ["Marina Bay Sands"],
                                "vehicle": "toyota_alphard_vellfire"}
    assert fare["live"] and fare["amount"] == "95.00"
    assert "Total: S$95.00" in facts and "Google road distance" in facts and "confirmed on booking" in facts


def test_no_price_at_all_without_the_chatbot(monkeypatch):
    monkeypatch.delenv("CHAT_API_URL", raising=False)
    fare, facts = triage.fare_for(MESSAGE)
    assert not fare["live"] and fare["amount"] is None
    assert "Do not state any price" in facts and "staff will quote" in facts


def test_no_made_up_fare_table():
    assert not (ROOT / "backend" / "data" / "fares.json").exists()
    assert not hasattr(triage, "load_fares")


def test_message_without_to_is_read_by_the_model_then_priced_by_the_chatbot(chat_api):
    msg = "From changi airport  terminal 1 tuas checkpoint  how much for alphard"
    assert triage.route_from_text(msg) is None
    fare = triage.live_fare_quote(
        msg, route_reader=lambda m: ("changi airport terminal 1", ["tuas checkpoint"]))
    assert fare["live"] and chat_api["body"]["origin"] == "changi airport terminal 1"
    assert chat_api["body"]["destinations"] == ["tuas checkpoint"]


def test_model_cannot_add_a_place(monkeypatch):
    class Settings:
        model, api_key, chat_completions_url = "m", "k", "http://model.test/v1/chat/completions"

    import fanout
    monkeypatch.setattr(fanout, "llm_settings", lambda: Settings())

    class Reply:
        def __init__(self, text):
            self.text = text

        def __enter__(self):
            import io
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": self.text}}]}).encode())

        def __exit__(self, *a):
            return False

    import urllib.request
    msg = "From changi airport terminal 1 tuas checkpoint how much"
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Reply(
        '{"origin": "changi airport terminal 1", "destinations": ["tuas checkpoint"]}'))
    assert triage.route_by_model(msg) == ("changi airport terminal 1", ["tuas checkpoint"])
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Reply(
        '{"origin": "changi airport terminal 1", "destinations": ["Johor Bahru"]}'))
    assert triage.route_by_model(msg) is None


def test_live_reply_checks():
    total = Decimal("95.00")
    good = "The fare is S$95.00 for this trip. The final fare is confirmed on booking."
    assert all(c.ok for c in checks.check_fare_reply(good, [total], True, False, live_total=total))
    rounded = "The fare is S$100. The final fare is confirmed on booking."
    bad = {c.key: c.ok for c in checks.check_fare_reply(rounded, [total], True, False, live_total=total)}
    assert bad["price"] is False and bad["live_total"] is False
