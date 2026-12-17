"""A chat page in the browser, on this computer only.

    python -m support_agent serve      then open http://127.0.0.1:8765
"""

import json
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .service import SupportService

PAGE = Path(__file__).with_name("chat.html")
NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")


def _name(value, what: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError(f"Invalid {what}.")
    return value


def _text(value, what: str, limit: int = 2000) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{what} must be 1 to {limit} characters.")
    return value.strip()


class ChatApi:
    def __init__(self, service: SupportService):
        self.service = service

    def state(self, customer: str, thread: str) -> dict:
        customer, thread = _name(customer, "customer"), _name(thread, "conversation")
        return {
            "messages": self.service.conversation(customer, thread),
            "memory": self.service.memory.all(customer),
            "pending": self.service.pending(),
        }

    def chat(self, body: dict) -> dict:
        customer = _name(body.get("customer"), "customer")
        thread = _name(body.get("thread"), "conversation")
        message = _text(body.get("message"), "Message")
        result = self.service.send(customer, thread, message)
        state = self.state(customer, thread)
        if result.get("saved") is False:
            # Not part of the saved conversation, but the customer should still see it.
            state["messages"] += [
                {"role": "customer", "text": message},
                {"role": "agent", "text": result["reply"]},
            ]
        return state

    def decide(self, body: dict) -> dict:
        thread = _name(body.get("thread"), "conversation")
        decision = body.get("decision")
        by = _text(body.get("by"), "Reviewer name", 80)
        note = body.get("note") or ""
        if not isinstance(note, str) or len(note) > 500:
            raise ValueError("Note must be text up to 500 characters.")
        reply = self.service.decide(thread, decision, by, note)["reply"]
        return {"reply": reply, "pending": self.service.pending()}


def make_handler(api: ChatApi):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                query = {k: v[0] for k, v in parse_qs(url.query).items()}
                self._json(lambda: api.state(query.get("customer"), query.get("thread")))
            else:
                self._send(404, b"Not found", "text/plain")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > 10_000:
                self.close_connection = True
                return self._send(413, b"Too large", "text/plain")
            raw = self.rfile.read(length)
            # Browsers cannot send JSON to another site without asking first,
            # so this stops other web pages from posting here.
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self._send(415, b"Send JSON", "text/plain")
            routes = {"/api/chat": api.chat, "/api/decide": api.decide}
            route = routes.get(urlparse(self.path).path)
            if not route:
                return self._send(404, b"Not found", "text/plain")
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return self._send(400, b'{"error": "Invalid JSON."}', "application/json")
            self._json(lambda: route(body))

        def _json(self, action):
            try:
                status, data = 200, action()
            except (ValueError, LookupError, PermissionError) as e:
                status, data = 400, {"error": str(e)}
            self._send(status, json.dumps(data).encode(), "application/json")

        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # keep the terminal quiet

    return Handler


def serve(service: SupportService, port: int = 8765) -> None:
    # 127.0.0.1: only this computer can open the page.
    try:
        server = HTTPServer(("127.0.0.1", port), make_handler(ChatApi(service)))
    except OSError:
        raise ValueError(f"Port {port} is in use. Try --port {port + 1}.") from None
    url = f"http://127.0.0.1:{port}"
    print(f"Chat page: {url}  (press Ctrl+C to stop)", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()
