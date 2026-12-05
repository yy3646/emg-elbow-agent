"""Search the bundled source passages with BM25 using the Python standard library."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math
import re
from html import unescape


def tokens(value):
    plain = unescape(re.sub(r"<[^>]+>", " ", value))
    return re.findall(r"[a-z0-9]+", plain.lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="English search query")
    parser.add_argument("--source", help="Restrict to a source_id from papers.csv")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="Return the complete matching records")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")
    path = Path(__file__).with_name("source_chunks.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if args.source:
        rows = [row for row in rows if row["source_id"] == args.source]
        if not rows:
            parser.error("No indexed source passages for this source_id")
    query = set(tokens(args.query))
    counts = [Counter(tokens(row["section"] + " " + row["text"])) for row in rows]
    lengths = [sum(items.values()) for items in counts]
    avg_len = sum(lengths) / len(rows)
    frequency = Counter(word for items in counts for word in items)
    scores = []
    for i, items in enumerate(counts):
        score = 0.0
        for word in query.intersection(items):
            weight = math.log1p((len(rows) - frequency[word] + 0.5) / (frequency[word] + 0.5))
            factor = 1.2 * (0.25 + 0.75 * lengths[i] / avg_len)
            score += weight * items[word] * 2.2 / (items[word] + factor)
        if score:
            scores.append((score, i))
    results = [rows[i] for _, i in sorted(scores, key=lambda pair: -pair[0])[:args.top]]
    if args.json:
        print(json.dumps(results, ensure_ascii=False))
    else:
        for row in results:
            print(row["chunk_id"], row["section"], "https://doi.org/" + row["doi"])
            print(re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", row["text"])))[:500], "\n")


if __name__ == "__main__":
    main()
