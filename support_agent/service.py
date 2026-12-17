"""What an app calls: send a message, list pending approvals, decide one."""

import sqlite3
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .graph import build_graph
from .ledger import Ledger
from .memory import CustomerMemory


class SupportService:
    """All state lives in `data_dir`, so a new process carries on where the last stopped."""

    def __init__(self, data_dir: Path | str, llm, **memory_options):
        data_dir = Path(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(data_dir / "business.db")
        self.memory = CustomerMemory(data_dir / "memory.db", **memory_options)
        self.conn = sqlite3.connect(data_dir / "checkpoints.db", check_same_thread=False)
        self.checkpointer = SqliteSaver(self.conn)
        self.checkpointer.setup()
        self.graph = build_graph(llm, self.memory, self.ledger, self.checkpointer)

    def close(self) -> None:
        self.ledger.close()
        self.memory.close()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def send(self, customer_id: str, thread_id: str, message: str) -> dict:
        """Customer side. Returns {"status": "replied" | "waiting", "reply": ...}."""
        config = self._config(thread_id)
        snapshot = self.graph.get_state(config)
        owner = snapshot.values.get("customer_id")
        if owner and owner != customer_id:
            raise PermissionError("This conversation belongs to another customer.")
        if snapshot.next and self.recover(thread_id)["status"] == "waiting":
            # New input would discard the paused refund. It also means a customer
            # typing "approved" goes nowhere near the approval.
            return {
                "status": "waiting",
                "reply": "Your refund request is still waiting for a person to review it.",
                "saved": False,  # neither message is part of the conversation
            }
        self.graph.invoke(
            {
                "messages": [HumanMessage(message)],
                "customer_id": customer_id,
                "refund": None,
                "approval": None,
            },
            config,
        )
        return self._result(config)

    def conversation(self, customer_id: str, thread_id: str) -> list[dict]:
        """The messages of one conversation, for display."""
        config = self._config(thread_id)
        snapshot = self.graph.get_state(config)
        if snapshot.values.get("customer_id", customer_id) != customer_id:
            raise PermissionError("This conversation belongs to another customer.")
        messages = [
            {"role": "customer" if m.type == "human" else "agent", "text": m.text}
            for m in snapshot.values.get("messages", [])
        ]
        if snapshot.interrupts:
            messages.append({"role": "agent", "text": self._result(config)["reply"]})
        return messages

    def pending(self) -> list[dict]:
        """Staff side: refunds waiting for a decision, read from saved checkpoints."""
        threads = [r[0] for r in self.conn.execute("SELECT DISTINCT thread_id FROM checkpoints")]
        return [
            {"thread_id": thread_id, **item.value}
            for thread_id in threads
            for item in self.graph.get_state(self._config(thread_id)).interrupts
        ]

    def decide(self, thread_id: str, decision: str, by: str, note: str = "") -> dict:
        """Staff side: approve or reject, and resume the paused run."""
        if decision not in ("approve", "reject"):
            raise ValueError("Decision must be 'approve' or 'reject'.")
        if not by.strip():
            raise ValueError("A decision needs the reviewer's name.")
        config = self._config(thread_id)
        if not self.graph.get_state(config).interrupts:
            raise LookupError(f"Nothing is waiting for approval on '{thread_id}'.")
        self.graph.invoke(
            Command(resume={"decision": decision, "by": by.strip(), "note": note}), config
        )
        return self._result(config)

    def recover(self, thread_id: str) -> dict:
        """Continue a run that died part-way. A pending approval stays pending."""
        config = self._config(thread_id)
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise LookupError(f"No conversation called '{thread_id}'.")
        if snapshot.next and not snapshot.interrupts:
            self.graph.invoke(None, config)
        return self._result(config)

    def _result(self, config: dict) -> dict:
        snapshot = self.graph.get_state(config)
        if snapshot.interrupts:
            request = snapshot.interrupts[0].value
            return {
                "status": "waiting",
                "reply": f"I've sent your refund request for {request['order_id']} to our team. "
                "Nothing is paid until a person approves it.",
                "request": request,
            }
        return {"status": "replied", "reply": snapshot.values["messages"][-1].text}
