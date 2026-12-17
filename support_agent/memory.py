"""Long-term customer memory, searchable by meaning and kept across conversations."""

import hashlib
import sqlite3
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from langgraph.store.sqlite import SqliteStore

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIMS = 384


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding  # slow import, so only when needed

    return TextEmbedding(EMBED_MODEL)


def local_embed(texts: list[str]) -> list[list[float]]:
    """Embed on this machine: customer facts are not sent to an embedding API."""
    return [v.tolist() for v in _model().embed(list(texts))]


class CustomerMemory:
    def __init__(self, path: Path, embed: Callable = local_embed, dims: int = EMBED_DIMS):
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.store = SqliteStore(
            self.conn, index={"dims": dims, "embed": embed, "fields": ["text"]}
        )
        self.store.setup()

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _namespace(customer_id: str) -> tuple[str, str]:
        # One namespace per customer keeps one customer's facts out of another's chat.
        return ("customers", customer_id)

    def remember(self, customer_id: str, text: str) -> None:
        # Keyed by content, so repeating a fact does not duplicate it.
        key = hashlib.sha256(text.strip().lower().encode()).hexdigest()[:32]
        self.store.put(self._namespace(customer_id), key, {"text": text.strip()})

    def all(self, customer_id: str) -> list[str]:
        """Everything remembered about the customer, newest first."""
        items = self.store.search(self._namespace(customer_id), limit=100)
        items.sort(key=lambda item: item.updated_at, reverse=True)
        return [item.value["text"] for item in items]

    def recall(self, customer_id: str, query: str, limit: int = 3) -> list[str]:
        """The customer's facts closest in meaning to the query, best first."""
        hits = self.store.search(self._namespace(customer_id), query=query, limit=limit)
        return [h.value["text"] for h in hits]
