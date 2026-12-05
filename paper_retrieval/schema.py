"""The supplied source-chunk record and its cited search result."""

from dataclasses import dataclass, field, fields
import re


@dataclass(frozen=True)
class SourceChunk:
    """Primary source text with the literature pack's original provenance.

    XML sections retain their section and source file instead of receiving an
    inferred PDF page. Source text, markup, metadata, and neighbor IDs are kept
    exactly as supplied.
    """

    chunk_id: str
    source_id: str
    title: str
    authors: str
    year: int
    doi: str
    section: str
    kind: str
    source_format: str
    source_file: str
    pdf_file: str
    license: str
    license_url: str
    text: str
    previous_chunk_id: str | None
    next_chunk_id: str | None
    citation: str = field(init=False)
    page_number: int | None = field(init=False)

    def __post_init__(self):
        for name in (
            "chunk_id", "source_id", "title", "authors", "doi", "section", "kind",
            "source_format", "source_file", "pdf_file", "license", "license_url", "text",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"'{name}' must be a non-empty string")
        if type(self.year) is not int or self.year < 1:
            raise ValueError("'year' must be a positive integer")
        if self.source_format not in {"source_xml", "pdf_text_layer"}:
            raise ValueError("source_format must identify primary source_xml or pdf_text_layer text")
        if self.kind not in {"paragraph", "figure_caption", "table", "table_xml"}:
            raise ValueError("kind must identify a primary-source paragraph, caption, or table")
        for name in ("previous_chunk_id", "next_chunk_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"'{name}' must be a chunk ID or null")
        page = None
        if self.source_format == "pdf_text_layer":
            match = re.fullmatch(r"PDF page ([1-9][0-9]*)(?:\s*/\s*.+)?", self.section)
            if match:
                page = int(match.group(1))
        object.__setattr__(self, "page_number", page)
        object.__setattr__(self, "citation",
                           f"{self.authors} ({self.year}). {self.title}. https://doi.org/{self.doi}")

    def to_record(self) -> dict:
        """Return only the original supplied fields, without derived values."""
        return {item.name: getattr(self, item.name) for item in fields(SourceChunk) if item.init}


@dataclass(frozen=True)
class SearchHit(SourceChunk):
    """A complete primary-source chunk plus its BM25 score."""

    score: float
