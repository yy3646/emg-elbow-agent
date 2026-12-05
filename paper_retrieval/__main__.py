"""Local build and search commands: python -m paper_retrieval --help."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .index import PaperIndex
from .ingest import load_source_chunks
from .tool import PaperSearchTool


DEFAULT_CHUNKS = (Path(__file__).resolve().parents[1]
                  / "EMG_Literature_Pack" / "rag" / "source_chunks.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search prepared primary-source chunks")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Snapshot prepared source chunks as an index")
    build.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS,
                       help="Primary-source JSONL file (default: bundled source_chunks.jsonl)")
    build.add_argument("--out", type=Path, required=True)
    search = subparsers.add_parser("search", help="Return cited passages as JSON")
    search.add_argument("--index", type=Path, required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--top-k", type=int, default=3)
    search.add_argument("--source", dest="source_id", help="Restrict to one source_id")
    search.add_argument("--log", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "build":
            chunks = load_source_chunks(args.chunks)
            index = PaperIndex(chunks)
            index.save(args.out)
            result = {"index_id": index.index_id,
                      "sources": len({chunk.source_id for chunk in chunks}),
                      "chunks": len(chunks), "settings": index.settings,
                      "path": str(args.out)}
        else:
            tool = PaperSearchTool(PaperIndex.load(args.index), log_path=args.log)
            result = [asdict(hit) for hit in tool.search_papers(
                args.query, args.top_k, source_id=args.source_id,
            )]
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
