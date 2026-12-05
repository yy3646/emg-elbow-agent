"""Retrieval from the literature pack's prepared primary-source chunks."""

from .index import PaperIndex
from .ingest import load_source_chunks
from .schema import SourceChunk, SearchHit
from .tool import PaperSearchTool

__all__ = ["SourceChunk", "SearchHit", "load_source_chunks", "PaperIndex", "PaperSearchTool"]
