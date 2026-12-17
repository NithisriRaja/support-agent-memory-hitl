"""The support supervisor graph.

recall -> supervisor -> order_agent | general_agent | refund_agent
                        refund_agent -> approval (pauses here) -> issue_refund | decline_refund
"""

import uuid
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from .ledger import Ledger, RefundError, money
from .memory import CustomerMemory


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    customer_id: str
    memories: list[str]
    request: dict  # what the supervisor understood this turn
    refund: dict | None  # proposed refund, saved before the approval pause
    approval: dict | None  # the human decision


def build_graph(llm, memory: CustomerMemory, ledger: Ledger, checkpointer):
    def say(text: str) -> dict:
        return {"messages": [AIMessage(text)]}

    def recall(state: State) -> dict:
        return {"memories": memory.recall(state["customer_id"], state["messages"][-1].text)}

    def supervisor(
        state: State,
    ) -> Command[Literal["refund_agent", "order_agent", "general_agent"]]:
        parsed = llm.parse(state["messages"][-1].text)
        for fact in parsed.facts:
            memory.remember(state["customer_id"], fact)
        worker = {"refund": "refund_agent", "order_status": "order_agent"}.get(
            parsed.intent, "general_agent"
        )
        return Command(goto=worker, update={"request": dict(vars(parsed))})

    def general_agent(state: State) -> dict:
        *earlier, message = state["messages"]
        history = [
            f"{'Customer' if m.type == 'human' else 'Agent'}: {m.text}" for m in earlier[-6:]
        ]
        memories = [*state["memories"], *state["request"]["facts"]]
        return say(llm.answer(message.text, memories, history))

    def order_agent(state: State) -> dict:
        order_id = state["request"]["order_id"]
        if not order_id:
            return say("Which order do you mean? Please send the order number, like ORD-1001.")
        order = ledger.get_order(order_id, state["customer_id"])
        if not order:
            return say(f"I can't find {order_id} on your account.")
        return say(f"{order_id} ({order['item']}) is {order['status']}.")

    def refund_agent(state: State) -> Command[Literal["approval", "__end__"]]:
        """Check the request against the order. Proposes a refund; never issues one."""
        order_id = state["request"]["order_id"]
        if not order_id:
            text = "Which order should I refund? Please send the order number, like ORD-1001."
            return Command(goto=END, update=say(text))
        order = ledger.get_order(order_id, state["customer_id"])
        if not order:
            return Command(goto=END, update=say(f"I can't find {order_id} on your account."))
        left = ledger.refundable(order_id)
        if left <= 0:
            return Command(goto=END, update=say(f"{order_id} has already been fully refunded."))
        amount = state["request"]["amount_cents"]
        amount = left if amount is None else amount
        if not 0 < amount <= left:
            text = f"I can refund up to {money(left)} on {order_id}."
            return Command(goto=END, update=say(text))
        # The id is saved before the pause, so a replay after a crash reuses it.
        refund = {
            "refund_id": f"RF-{uuid.uuid4().hex[:12]}",
            "order_id": order_id,
            "item": order["item"],
            "amount_cents": amount,
        }
        return Command(goto="approval", update={"refund": refund})

    def approval(state: State) -> Command[Literal["issue_refund", "decline_refund"]]:
        # interrupt() saves the state and stops the run. On resume this node starts
        # again from the top, so nothing with a side effect may come before it.
        decision = interrupt(
            {
                **state["refund"],
                "customer_id": state["customer_id"],
                "customer_message": state["messages"][-1].text,
                "customer_memory": state["memories"],
            }
        )
        approved = decision.get("decision") == "approve"
        return Command(
            goto="issue_refund" if approved else "decline_refund", update={"approval": decision}
        )

    def issue_refund(state: State) -> dict:
        refund, decision = state["refund"], state["approval"]
        amount = money(refund["amount_cents"])
        try:
            ledger.issue_refund(
                refund["refund_id"], refund["order_id"], refund["amount_cents"], decision["by"]
            )
        except RefundError as e:  # e.g. another refund was paid while this one waited
            return say(f"The refund could not be issued. {e}")
        memory.remember(
            state["customer_id"],
            f"Refund of {amount} for {refund['item']} ({refund['order_id']}) was issued.",
        )
        return say(f"Your refund of {amount} for {refund['order_id']} was approved and issued.")

    def decline_refund(state: State) -> dict:
        refund, note = state["refund"], state["approval"].get("note")
        memory.remember(
            state["customer_id"],
            f"Refund request for {refund['item']} ({refund['order_id']}) was declined.",
        )
        reason = f" Reason: {note}" if note else ""
        return say(f"Your refund request for {refund['order_id']} was declined.{reason}")

    g = StateGraph(State)
    for node in (
        recall,
        supervisor,
        general_agent,
        order_agent,
        refund_agent,
        approval,
        issue_refund,
        decline_refund,
    ):
        g.add_node(node.__name__, node)
    g.add_edge(START, "recall")
    g.add_edge("recall", "supervisor")
    for last in ("general_agent", "order_agent", "issue_refund", "decline_refund"):
        g.add_edge(last, END)
    return g.compile(checkpointer=checkpointer)
