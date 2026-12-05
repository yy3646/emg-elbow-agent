# Paper retrieval (step three)

This package searches the uploaded literature pack's prepared primary-source
chunks using its shared BM25 ranker. It adds a saved corpus snapshot, a callable
agent tool, and per-run query/evidence logs. It makes no LLM or web calls.

The supplied `EMG_Literature_Pack/rag/source_chunks.jsonl` contains 279 chunks
from nine PDF-backed studies. Development uses all nine. The formal 6-8-paper
subset is an external, unconfirmed selection; this package does not choose it.
Editorial summaries and evaluation cards are rejected as index input.

## Build and search

Use Python 3.10 or newer from the repository root. The package and tests use
only the standard library; no virtual environment or package install is needed.

```bash
python3 -m paper_retrieval build --chunks EMG_Literature_Pack/rag/source_chunks.jsonl --out artifacts/retrieval/index.json
python3 -m paper_retrieval search --index artifacts/retrieval/index.json --query "RMS features for elbow angle estimation" --top-k 3 --log artifacts/retrieval/run-001.jsonl
python3 -m unittest discover -s tests -v
```

`--chunks` defaults to the bundled source file. An explicit path can point to
another prepared primary-source JSONL file with the same record fields. Build
saves the original records, their order, BM25 settings, and a content-derived
`index_id` in JSON. Loading checks the snapshot against its ID and current shared
ranking settings. Generated snapshots and logs under `artifacts/retrieval/` are
ignored by Git.

Add `--source <source_id>` to restrict a query to one supplied source. The filter
is applied before the ranker's corpus statistics, matching the original script.
Queries with no matching terms return an empty JSON list. Invalid inputs produce
an error on stderr with a nonzero exit status.

The original supplied command remains available without building a snapshot:

```bash
python3 EMG_Literature_Pack/rag/search.py "RMS features" --top 3 --json
```

## Source records and citations

Results preserve all 16 original fields: chunk/source IDs, title, authors, year,
DOI, section, kind, source format/file, PDF file, license/URL, source text, and
previous/next chunk IDs. Tables, captions, XML markup, and neighbor IDs remain
source data; the tool does not automatically fetch extra context.

Each result also includes a citation derived from the supplied bibliographic
fields, `page_number`, and a BM25 `score`. A page number is used only when the
PDF text record's section explicitly identifies it. XML records keep their
provided section and source file with `page_number: null`; no PDF page is
invented. Original file locators are relative to `EMG_Literature_Pack/`.

BM25 scores rank lexical matches and are not confidence estimates. Using the
same ranker as the supplied script preserves its behavior; that equivalence
alone does not demonstrate improved retrieval quality.

## Agent interface and experiment handoff

```python
from dataclasses import asdict
from paper_retrieval import PaperIndex, PaperSearchTool

tool = PaperSearchTool(
    PaperIndex.load("artifacts/retrieval/index.json"),
    log_path="artifacts/retrieval/run-001.jsonl",
)
results = [asdict(hit) for hit in tool.search_papers("temporal windows for EMG")]
# Optional: tool.search_papers(query, top_k=3, source_id="<supplied source_id>")
```

`search_papers(query, top_k=3, source_id=None)` returns full cited source records.
Each JSONL log entry records the timestamp, query, requested result count, source
filter, index ID, search time, and the complete returned records including scores.

Step three's index and cited retrieval tool are implemented here. Before formal
experiments, validate relevance for the externally selected collection and freeze
that collection, index, retrieval settings, and passage budget. Step four's runner
controls corpus access and budgets, disables retrieval for row A and open-web
search for both rows, and its agent records how retrieved evidence influenced a
decision. Those controls and decisions are outside this package.
