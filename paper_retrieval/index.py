"""A JSON source-chunk index using the literature pack's supplied BM25 code."""

import hashlib
import json
from pathlib import Path

from EMG_Literature_Pack.rag.search import BM25_SETTINGS, rank_records

from .ingest import source_chunk_from_record
from .schema import SourceChunk, SearchHit


class PaperIndex:
    """Freeze source content, provenance, order, and the shared BM25 settings."""

    def __init__(self, chunks: list[SourceChunk]):
        if not chunks or any(not isinstance(chunk, SourceChunk) for chunk in chunks):
            raise ValueError("Index needs primary SourceChunk records")
        ids = [chunk.chunk_id for chunk in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("Source chunk IDs must be unique")
        self.chunks = tuple(chunks)
        self.settings = dict(BM25_SETTINGS)
        content = {"settings": self.settings, "chunks": self._records()}
        serialized = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.index_id = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _records(self) -> list[dict]:
        return [chunk.to_record() for chunk in self.chunks]

    def search(
        self, query: str, top_k: int = 3, *, source_id: str | None = None,
    ) -> list[SearchHit]:
        """Search original section + text; source filters precede BM25 statistics."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if source_id is not None and (not isinstance(source_id, str) or not source_id.strip()):
            raise ValueError("source_id must be a non-empty string or None")
        return [SearchHit(**row, score=score)
                for score, row in rank_records(self._records(), query, top_k, source_id)]

    def save(self, path: str | Path) -> None:
        """Save a plain JSON snapshot containing original source records."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = {"settings": self.settings, "chunks": self._records(), "index_id": self.index_id}
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PaperIndex":
        """Load the snapshot and verify its content and supplied ranking settings."""
        path = Path(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
                raise ValueError("expected an index object with a 'chunks' list")
            if payload.get("settings") != BM25_SETTINGS:
                raise ValueError("settings do not match the supplied BM25 ranker; rebuild the index")
            index = cls([source_chunk_from_record(record) for record in payload["chunks"]])
            if payload.get("index_id") != index.index_id:
                raise ValueError("source content or order differs from index_id; rebuild the index")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Cannot read source index {path}: {exc}") from exc
        return index
