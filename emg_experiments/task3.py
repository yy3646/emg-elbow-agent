"""Bind the runner's retrieval contract to Task 3's local paper-search tool."""

from __future__ import annotations

import hashlib
import csv
import json
import math
from pathlib import Path
from time import monotonic

from paper_retrieval import PaperIndex, PaperSearchTool, load_source_chunks

from .adapters import LocalRetrievalTimeout, Passage, RetrievalIdentity, RetrievalResult
from .evidence import digest

SOURCE_CHUNKS = Path(__file__).resolve().parents[1] / "EMG_Literature_Pack" / "rag" / "source_chunks.jsonl"
SOURCE_CATALOG = SOURCE_CHUNKS.parents[1] / "sources" / "papers.csv"
INDEX_VERSION = "task3-shared-bm25-v1"
MAX_PASSAGES_PER_QUERY = 3


class PaperRetriever:
    """Map original source records and citations into the runner's evidence log."""

    unbilled_local = True

    def __init__(self, index: PaperIndex, *, development: bool):
        self._tool = PaperSearchTool(index)
        self.identity = RetrievalIdentity(
            corpus_sha256=digest([chunk.to_record() for chunk in index.chunks]),
            index_version=INDEX_VERSION,
            index_sha256=index.index_id,
            settings=dict(index.settings),
            paper_ids=tuple(sorted({chunk.source_id for chunk in index.chunks})),
            max_passages_per_query=MAX_PASSAGES_PER_QUERY,
            development=development,
            chunk_count=len(index.chunks),
        )

    def retrieve(self, query: str, *, limit: int, timeout_s: float) -> RetrievalResult:
        if type(limit) is not int or not 1 <= limit <= self.identity.max_passages_per_query:
            raise ValueError("Retrieval limit exceeds the frozen Task 3 per-query budget")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise LocalRetrievalTimeout("Task 3 retrieval time allowance exhausted")
        started = monotonic()
        try:
            hits = self._tool.search_papers(query, top_k=limit)
        except TimeoutError as exc:
            raise LocalRetrievalTimeout("Task 3 local search timed out") from exc
        elapsed = monotonic() - started
        if elapsed >= timeout_s:
            raise LocalRetrievalTimeout("Task 3 retrieval exceeded the time allowance")
        return RetrievalResult(
            passages=tuple(
                Passage(hit.chunk_id, hit.source_id, hit.text, hit.citation, f"{hit.source_file} | {hit.section}")
                for hit in hits
            ),
            usage={"gross_usd": 0.0, "elapsed_seconds": elapsed, "index_id": self.identity.index_sha256},
        )


def development_retriever() -> PaperRetriever:
    """Search the full, separately labelled development corpus."""
    return PaperRetriever(PaperIndex(load_source_chunks(SOURCE_CHUNKS)), development=True)


def formal_retriever(selection_file: Path, *, expected_sha256: str, expected_count: int,
                     freeze_file: Path | None = None, freeze_sha256: str | None = None) -> PaperRetriever:
    """Rebuild the approved subset, requiring the locked manifest for the nine-paper corpus."""
    if selection_file.suffix.lower() != ".json":
        raise ValueError("The approved paper selection must be a JSON array in a .json file")
    raw = selection_file.read_bytes()
    source_ids = json.loads(raw.decode("utf-8-sig"))
    selection_hash = digest(source_ids) if freeze_file is not None else hashlib.sha256(raw).hexdigest()
    if selection_hash != expected_sha256:
        raise ValueError("The Task 2 selection file differs from its approved SHA-256")
    full_corpus = expected_count == 9 and freeze_file is not None
    if (not isinstance(source_ids, list) or type(expected_count) is not int
            or len(source_ids) != expected_count or not (6 <= len(source_ids) <= 8 or full_corpus)
            or any(not isinstance(item, str) or not item or item != item.strip() for item in source_ids)
            or len(set(source_ids)) != len(source_ids)):
        raise ValueError("Provide 6–8 distinct approved source IDs or all nine with the approved index freeze")
    chunks = load_source_chunks(SOURCE_CHUNKS)
    approved = set(source_ids)
    unknown = approved - {chunk.source_id for chunk in chunks}
    if unknown:
        raise ValueError(f"Approved paper IDs missing from the primary-source corpus: {', '.join(sorted(unknown))}")
    selected = [chunk for chunk in chunks if chunk.source_id in approved]
    if full_corpus:
        with SOURCE_CATALOG.open(newline="", encoding="utf-8-sig") as source:
            full_text_ids = {row["source_id"] for row in csv.DictReader(source) if row["status"] == "full_text"}
        if approved != full_text_ids or len(selected) != 279 or len(chunks) != 279:
            raise ValueError("The approved corpus must contain all nine catalogued full-text papers and 279 primary-source chunks")
    retriever = PaperRetriever(PaperIndex(selected), development=False)
    if freeze_file is not None:
        frozen = json.loads(freeze_file.read_text(encoding="utf-8-sig"))
        identity = retriever.identity
        actual = {"selection_sha256": selection_hash, "paper_ids": list(identity.paper_ids),
                  "chunk_count": identity.chunk_count, "index_id": identity.index_sha256,
                  "index_version": identity.index_version, "corpus_sha256": identity.corpus_sha256,
                  "settings": identity.settings}
        if digest(frozen) != freeze_sha256 or frozen != actual:
            raise ValueError("The rebuilt Task 3 index differs from the approved freeze (IDs, primary-source content, or settings)")
    return retriever
