"""Search the bundled source passages with BM25 using the Python standard library."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import re
from html import unescape


BM25_K1 = 1.2
BM25_B = 0.75
BM25_SETTINGS = {
    "method": "supplied-bm25",
    "k1": BM25_K1,
    "b": BM25_B,
    "indexed_text": "section + text",
    "tokenizer": "html-unescape-strip-tags-lowercase-ascii-alphanumeric",
    "query_terms": "unique-sorted",
    "tie_break": "source-record-order",
    "source_filter": "before-corpus-statistics",
}


def tokens(value):
    plain = unescape(re.sub(r"<[^>]+>", " ", value))
    return re.findall(r"[a-z0-9]+", plain.lower())


def rank_records(rows, query, top=3, source=None):
    """Return (score, original record) pairs using the supplied BM25 ranking.

    Source filtering happens before corpus statistics are computed. Equal scores
    retain record order. Sorted unique query terms make accumulation independent
    of Python's hash seed. Records and their source text are not modified.
    """
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if type(top) is not int or top < 1:
        raise ValueError("--top must be at least 1")
    rows = list(rows)
    if source:
        rows = [row for row in rows if row["source_id"] == source]
        if not rows:
            raise ValueError("No indexed source passages for this source_id")
    if not rows:
        return []
    query_words = sorted(set(tokens(query)))
    counts = [Counter(tokens(row["section"] + " " + row["text"])) for row in rows]
    lengths = [sum(items.values()) for items in counts]
    avg_len = sum(lengths) / len(rows)
    frequency = Counter(word for items in counts for word in items)
    scores = []
    for i, items in enumerate(counts):
        score = 0.0
        for word in query_words:
            if word not in items:
                continue
            weight = math.log1p((len(rows) - frequency[word] + 0.5) / (frequency[word] + 0.5))
            factor = BM25_K1 * (1 - BM25_B + BM25_B * lengths[i] / avg_len)
            score += weight * items[word] * (BM25_K1 + 1) / (items[word] + factor)
        if score:
            scores.append((score, i))
    return [(score, rows[i]) for score, i in sorted(scores, key=lambda pair: -pair[0])[:top]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="English search query")
    parser.add_argument("--source", help="Restrict to a source_id from papers.csv")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="Return the complete matching records")
    args = parser.parse_args()
    path = Path(__file__).with_name("source_chunks.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    try:
        results = [row for _, row in rank_records(rows, args.query, args.top, args.source)]
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(results, ensure_ascii=False))
    else:
        for row in results:
            print(row["chunk_id"], row["section"], "https://doi.org/" + row["doi"])
            print(re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", row["text"])))[:500], "\n")


if __name__ == "__main__":
    main()
