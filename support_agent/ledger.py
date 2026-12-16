"""Orders and refunds: the business system of record.

The last line of defence for money. Whatever the agent decides, `issue_refund`
needs a named approver, never exceeds what was paid, and pays a refund id once.
Amounts are integer cents.
"""

import sqlite3
from pathlib import Path

SEED_ORDERS = [
    ("ORD-1001", "C001", "Wireless headphones", 12999, "delivered"),
    ("ORD-1002", "C001", "Laptop stand", 4550, "in transit"),
    ("ORD-2001", "C002", "Office chair", 24900, "delivered"),
]


class RefundError(Exception):
    """The refund is not allowed."""


def money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


class Ledger:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL,
                item TEXT NOT NULL, paid_cents INTEGER NOT NULL, status TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS refunds (
                refund_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL REFERENCES orders(order_id),
                amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
                approved_by TEXT NOT NULL CHECK (length(trim(approved_by)) > 0),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
            """
        )
        self.conn.executemany("INSERT OR IGNORE INTO orders VALUES (?,?,?,?,?)", SEED_ORDERS)

    def close(self) -> None:
        self.conn.close()

    def get_order(self, order_id: str, customer_id: str) -> dict | None:
        """Return the order only if it belongs to this customer."""
        row = self.conn.execute(
            "SELECT * FROM orders WHERE order_id = ? AND customer_id = ?",
            (order_id, customer_id),
        ).fetchone()
        return dict(row) if row else None

    def refundable(self, order_id: str) -> int:
        row = self.conn.execute(
            """SELECT paid_cents - COALESCE(
                   (SELECT SUM(amount_cents) FROM refunds WHERE order_id = o.order_id), 0)
               FROM orders o WHERE order_id = ?""",
            (order_id,),
        ).fetchone()
        return row[0] if row else 0

    def refunds(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM refunds ORDER BY created_at")]

    def issue_refund(
        self, refund_id: str, order_id: str, amount_cents: int, approved_by: str
    ) -> None:
        if not approved_by or not approved_by.strip():
            raise RefundError("A refund needs a named approver.")
        # IMMEDIATE takes the write lock first, so two processes cannot both
        # pass the balance check for the same order.
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            done = self.conn.execute(
                "SELECT 1 FROM refunds WHERE refund_id = ?", (refund_id,)
            ).fetchone()
            # Already paid means we are replaying after a crash: do nothing.
            if not done:
                left = self.refundable(order_id)
                if amount_cents > left:
                    raise RefundError(f"Only {money(left)} is still refundable on {order_id}.")
                self.conn.execute(
                    "INSERT INTO refunds (refund_id, order_id, amount_cents, approved_by)"
                    " VALUES (?,?,?,?)",
                    (refund_id, order_id, amount_cents, approved_by.strip()),
                )
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
