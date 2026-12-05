"""Agent-facing search interface, independent of an LLM framework or API."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from .index import PaperIndex
from .schema import SearchHit


class PaperSearchTool:
    """Bind an index and optional per-run JSONL log before exposing search_papers.

    The experiment runner owns retrieval enablement and the per-run budget.
    """

    def __init__(
        self, index: PaperIndex, *, log_path: str | Path | None = None,
    ):
        self.index = index
        self.log_path = Path(log_path) if log_path is not None else None

    def search_papers(
        self, query: str, top_k: int = 3, source_id: str | None = None,
    ) -> list[SearchHit]:
        """Search primary source chunks and return full records with citations.

        query is a methods question or keywords. top_k is the maximum number
        of chunks returned. source_id optionally restricts the search to one
        supplied source. BM25 scores are rankings, not scientific confidence.
        """
        start = perf_counter()
        hits = self.index.search(query, top_k, source_id=source_id)
        elapsed = perf_counter() - start
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "index_id": self.index.index_id, "query": query, "top_k": top_k,
                "source_id": source_id,
                "elapsed_seconds": elapsed,
                "results": [asdict(hit) for hit in hits],
            }
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return hits
