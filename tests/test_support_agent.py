import json

import httpx
import pytest

from support_agent.ledger import Ledger, RefundError
from support_agent.llm import DomoLLM, LLMError, RuleLLM, WithFallback, llm_from_env
from support_agent.service import SupportService

REFUND = "I want a refund for ORD-1001"


def fake_embed(texts):
    """Word-hash vectors: quick, needs no download. demo.py uses the real model."""
    vectors = []
    for text in texts:
        v = [0.01] * 32
        for word in text.lower().split():
            v[sum(map(ord, word)) % 32] += 1
        vectors.append(v)
    return vectors


@pytest.fixture
def open_service(tmp_path):
    opened = []

    def _open(llm=None):
        s = SupportService(tmp_path, llm or RuleLLM(), embed=fake_embed, dims=32)
        opened.append(s)
        return s

    yield _open
    for s in opened:
        s.close()


# --- No refund without approval ---


def test_refund_pauses_and_pays_nothing(open_service):
    s = open_service()
    result = s.send("C001", "t", REFUND)
    assert result["status"] == "waiting"
    assert result["request"]["amount_cents"] == 12999
    assert s.ledger.refunds() == []


def test_customer_cannot_approve_by_chat(open_service):
    s = open_service()
    s.send("C001", "t", REFUND)
    assert s.send("C001", "t", "approve")["status"] == "waiting"
    assert s.ledger.refunds() == []
    assert len(s.pending()) == 1


def test_reject_pays_nothing(open_service):
    s = open_service()
    s.send("C001", "t", REFUND)
    assert "declined. Reason: Too late" in s.decide("t", "reject", "Lead", "Too late")["reply"]
    assert s.ledger.refunds() == []


@pytest.mark.parametrize("decision,by", [("yes", "Lead"), ("APPROVE", "Lead"), ("approve", " ")])
def test_invalid_decision_is_refused_and_stays_pending(open_service, decision, by):
    s = open_service()
    s.send("C001", "t", REFUND)
    with pytest.raises(ValueError):
        s.decide("t", decision, by)
    assert s.ledger.refunds() == []
    assert len(s.pending()) == 1


def test_ledger_itself_requires_an_approver(tmp_path):
    ledger = Ledger(tmp_path / "b.db")
    with pytest.raises(RefundError):
        ledger.issue_refund("RF-1", "ORD-1001", 100, "")
    assert ledger.refunds() == []
    ledger.close()


# --- Resumes after a restart ---


def test_resumes_after_restart(open_service):
    first = open_service()
    first.send("C001", "t", REFUND)
    first.close()

    second = open_service()
    assert [p["thread_id"] for p in second.pending()] == ["t"]
    assert "approved and issued" in second.decide("t", "approve", "Lead")["reply"]
    (refund,) = second.ledger.refunds()
    assert (refund["amount_cents"], refund["approved_by"]) == (12999, "Lead")


def test_crash_after_payment_does_not_pay_twice(open_service, monkeypatch):
    first = open_service()
    first.send("C001", "t", REFUND)
    pay = first.ledger.issue_refund

    def pay_then_crash(*args):
        pay(*args)
        raise RuntimeError("power cut")

    monkeypatch.setattr(first.ledger, "issue_refund", pay_then_crash)
    with pytest.raises(RuntimeError):
        first.decide("t", "approve", "Lead")
    first.close()

    second = open_service()
    assert "approved and issued" in second.recover("t")["reply"]
    assert len(second.ledger.refunds()) == 1


def test_recover_does_not_skip_approval(open_service):
    s = open_service()
    s.send("C001", "t", REFUND)
    assert s.recover("t")["status"] == "waiting"
    assert s.ledger.refunds() == []


def test_cannot_decide_twice(open_service):
    s = open_service()
    s.send("C001", "t", REFUND)
    s.decide("t", "approve", "Lead")
    with pytest.raises(LookupError):
        s.decide("t", "approve", "Lead")
    assert len(s.ledger.refunds()) == 1


# --- Refund limits ---


def test_two_pending_refunds_cannot_overpay(open_service):
    s = open_service()
    s.send("C001", "a", REFUND)
    s.send("C001", "b", REFUND)
    s.decide("a", "approve", "Lead")
    assert "could not be issued" in s.decide("b", "approve", "Lead")["reply"]
    assert len(s.ledger.refunds()) == 1


@pytest.mark.parametrize(
    "message",
    [
        "refund ORD-2001",  # someone else's order
        "refund ORD-9999",
        "refund $500 for ORD-1001",  # more than was paid
        "refund $0 for ORD-1001",
        "I want a refund",
    ],
)
def test_bad_refund_requests_never_reach_approval(open_service, message):
    s = open_service()
    assert s.send("C001", "t", message)["status"] == "replied"
    assert s.pending() == []


def test_partial_refund_then_next_turn_is_clean(open_service):
    s = open_service()
    s.send("C001", "t", "refund $20.50 for ORD-1001")
    s.decide("t", "approve", "Lead")
    assert s.ledger.refunds()[0]["amount_cents"] == 2050
    assert "in transit" in s.send("C001", "t", "where is ORD-1002?")["reply"]
    assert s.send("C001", "t", REFUND)["request"]["amount_cents"] == 12999 - 2050


# --- Memory ---


def test_memory_survives_restart_and_new_thread(open_service):
    first = open_service()
    first.send("C001", "monday", "I prefer evening calls.")
    first.close()
    assert "evening calls" in open_service().send("C001", "friday", "calls for me?")["reply"]


def test_memory_is_private_to_the_customer(open_service):
    s = open_service()
    s.send("C001", "a", "I prefer evening calls.")
    assert "evening" not in s.send("C002", "b", "calls for me?")["reply"]
    with pytest.raises(PermissionError):
        s.send("C002", "a", "hello")


def test_repeated_fact_is_stored_once(open_service):
    s = open_service()
    s.send("C001", "a", "I prefer evening calls.")
    s.send("C001", "b", "I prefer evening calls.")
    assert s.memory.recall("C001", "calls") == ["I prefer evening calls."]


# --- Domo AI (HTTP is faked; no key needed) ---


def domo(handler):
    return DomoLLM("https://acme.domo.com/api", "secret", "m1", httpx.MockTransport(handler))


def test_domo_request_and_parse():
    seen = {}

    def handler(request):
        seen.update(
            url=str(request.url),
            token=request.headers["X-DOMO-Developer-Token"],
            body=json.loads(request.content),
        )
        answer = {"intent": "refund", "order_id": "ord-1001", "amount": 20.5, "facts": []}
        return httpx.Response(200, json={"output": f"```json\n{json.dumps(answer)}\n```"})

    parsed = domo(handler).parse("hi")
    assert seen["url"] == "https://acme.domo.com/api/ai/v1/text/generation"
    assert seen["token"] == "secret"
    assert (seen["body"]["input"], seen["body"]["model"]) == ("hi", "m1")
    assert (parsed.intent, parsed.order_id, parsed.amount_cents) == ("refund", "ORD-1001", 2050)


@pytest.mark.parametrize(
    "status,body",
    [
        (401, {}),
        (200, {"output": "sorry, no"}),
        (200, {"output": '{"intent": "approve_refund"}'}),
        (200, {}),
    ],
)
def test_domo_failure_falls_back_to_rules(status, body, capsys):
    llm = domo(lambda request: httpx.Response(status, json=body))
    with pytest.raises(LLMError):
        llm.parse(REFUND)
    assert WithFallback(llm).parse(REFUND).intent == "refund"
    warning = capsys.readouterr().err
    assert "warning" in warning and "secret" not in warning


@pytest.mark.parametrize("url", ["http://acme.domo.com", "https://domo.com.evil.test", "acme"])
def test_key_is_only_sent_to_domo(url):
    with pytest.raises(ValueError):
        DomoLLM(url, "secret")


def test_half_configured_domo_is_an_error(monkeypatch):
    monkeypatch.setenv("DOMO_BASE_URL", "https://acme.domo.com/api")
    monkeypatch.delenv("DOMO_API_KEY", raising=False)
    with pytest.raises(ValueError):
        llm_from_env()


# --- Chat page (real HTTP on a free local port) ---


@pytest.fixture
def web(open_service):
    import threading
    from http.server import HTTPServer

    from support_agent.web import ChatApi, make_handler

    server = HTTPServer(("127.0.0.1", 0), make_handler(ChatApi(open_service())))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
        yield client
    server.shutdown()
    server.server_close()


def test_chat_page_remembers_and_needs_approval(web):
    assert "Support chat" in web.get("/").text
    state = web.post("/api/chat", json={"customer": "C001", "thread": "a", "message": "I prefer evening calls."}).json()
    assert state["memory"] == ["I prefer evening calls."]
    assert [m["role"] for m in state["messages"]] == ["customer", "agent"]

    state = web.post("/api/chat", json={"customer": "C001", "thread": "b", "message": REFUND}).json()
    assert state["pending"][0]["thread_id"] == "b"
    state = web.post("/api/chat", json={"customer": "C001", "thread": "b", "message": "approved"}).json()
    assert "still waiting" in state["messages"][-1]["text"]
    assert len(web.get("/api/state", params={"customer": "C001", "thread": "b"}).json()["messages"]) == 2

    result = web.post("/api/decide", json={"thread": "b", "decision": "approve", "by": "Lead"}).json()
    assert "approved and issued" in result["reply"] and result["pending"] == []

    # A new chat sees what was saved in the earlier ones.
    state = web.get("/api/state", params={"customer": "C001", "thread": "c"}).json()
    assert state["messages"] == []
    assert "I prefer evening calls." in state["memory"]
    assert any("Refund of $129.99" in fact for fact in state["memory"])


@pytest.mark.parametrize("body", [
    {"customer": "C001", "thread": "a", "message": ""},
    {"customer": "../x", "thread": "a", "message": "hi"},
    {"customer": "C001", "thread": "a", "message": "x" * 2001},
    {"customer": "C001", "message": "hi"},
])
def test_chat_page_rejects_bad_input(web, body):
    response = web.post("/api/chat", json=body)
    assert response.status_code == 400 and "error" in response.json()


def test_chat_page_rejects_bad_decisions(web):
    web.post("/api/chat", json={"customer": "C001", "thread": "b", "message": REFUND})
    for body in ({"thread": "b", "decision": "approve", "by": ""},
                 {"thread": "b", "decision": "yes", "by": "Lead"},
                 {"thread": "zzz", "decision": "approve", "by": "Lead"}):
        assert web.post("/api/decide", json=body).status_code == 400
    assert len(web.get("/api/state", params={"customer": "C001", "thread": "b"}).json()["pending"]) == 1


def test_chat_page_keeps_customers_apart(web):
    web.post("/api/chat", json={"customer": "C001", "thread": "a", "message": "I prefer evening calls."})
    assert web.post("/api/chat", json={"customer": "C002", "thread": "a", "message": "hi"}).status_code == 400
    assert web.get("/api/state", params={"customer": "C002", "thread": "z"}).json()["memory"] == []


def test_chat_page_only_accepts_json_posts(web):
    form = web.post("/api/decide", data={"thread": "b", "decision": "approve", "by": "x"})
    assert form.status_code == 415
