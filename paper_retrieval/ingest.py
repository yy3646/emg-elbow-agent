"""Load the literature pack's prepared primary-source JSONL records."""

import json
from pathlib import Path

from .schema import SourceChunk


def source_chunk_from_record(record: dict) -> SourceChunk:
    """Validate a source record; editorial/evaluation cards are not evidence."""
    if not isinstance(record, dict):
        raise ValueError("Each source chunk must be a JSON object")
    if (record.get("kind") == "editorial_summary" or "content_type" in record
            or "retrieval_question" in record):
        raise ValueError("Editorial/evaluation summaries cannot be indexed as primary source text")
    try:
        return SourceChunk(**record)
    except TypeError as exc:
        raise ValueError(f"Malformed source chunk fields: {exc}") from exc


def load_source_chunks(path: str | Path) -> list[SourceChunk]:
    """Load primary chunks in their original order, rejecting malformed rows."""
    path = Path(path)
    chunks = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            chunk = source_chunk_from_record(json.loads(line))
            if chunk.chunk_id in seen:
                raise ValueError(f"Duplicate chunk_id: {chunk.chunk_id}")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        chunks.append(chunk)
        seen.add(chunk.chunk_id)
    if not chunks:
        raise ValueError(f"{path}: no primary source chunks")
    return chunks
