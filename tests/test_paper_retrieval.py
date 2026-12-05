"""Core contracts using small synthetic primary-source records and shared BM25."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from EMG_Literature_Pack.rag.search import BM25_SETTINGS, rank_records
from paper_retrieval import PaperIndex, SourceChunk, load_source_chunks


REPO = Path(__file__).resolve().parents[1]
SOURCE_PATH = REPO / "EMG_Literature_Pack" / "rag" / "source_chunks.jsonl"
SEARCH_SCRIPT = SOURCE_PATH.with_name("search.py")


def fixture_record(chunk_id="FIXTURE__001", source_id="FIXTURE", **changes):
    """Synthetic source-shaped text, not research evidence."""
    row = {
        "chunk_id": chunk_id, "source_id": source_id,
        "title": "SYNTHETIC TEST FIXTURE", "authors": "Fixture Author",
        "year": 2000, "doi": "10.0000/synthetic-only",
        "section": "2. Methods", "kind": "paragraph", "source_format": "source_xml",
        "source_file": "originals/fixture.xml", "pdf_file": "originals/fixture.pdf",
        "license": "Synthetic test fixture", "license_url": "https://example.org/synthetic-only",
        "text": "Synthetic fixture. RMS muscle amplitude features.",
        "previous_chunk_id": None, "next_chunk_id": None,
    }
    row.update(changes)
    return row


class RetrievalContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_chunks(self, rows):
        path = self.root / "source_chunks.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")
        return path

    def run_cli(self, *arguments, check=True):
        return subprocess.run(
            [sys.executable, "-S", "-m", "paper_retrieval", *map(str, arguments)],
            cwd=REPO, check=check, capture_output=True, text=True,
        )

    def test_source_fields_and_text_are_preserved_without_fabricated_xml_page(self):
        row = fixture_record(text="<table><tr><td>RMS &amp; angle</td></tr></table>\n α",
                             section="3. Methods / Table 2", kind="table_xml",
                             previous_chunk_id="FIXTURE__000", next_chunk_id="FIXTURE__002")
        chunk = load_source_chunks(self.write_chunks([row]))[0]
        self.assertEqual(chunk.to_record(), row)
        self.assertIsNone(chunk.page_number)
        self.assertIn(row["authors"], chunk.citation)
        self.assertIn("https://doi.org/" + row["doi"], chunk.citation)
        result = PaperIndex([chunk]).search("RMS")[0]
        for key, value in row.items():
            self.assertEqual(asdict(result)[key], value)

    def test_only_explicit_pdf_section_pages_are_used(self):
        for section, expected in [("PDF page 4", 4), ("PDF page 4 / 2.1. Features", 4),
                                  ("2. Methods", None), ("Results page 4", None)]:
            with self.subTest(section=section):
                chunk = SourceChunk(**fixture_record(section=section, source_format="pdf_text_layer"))
                self.assertEqual(chunk.page_number, expected)
        xml = SourceChunk(**fixture_record(section="PDF page 4"))
        self.assertIsNone(xml.page_number)

    def test_loader_rejects_editorial_and_evaluation_summaries_with_path_and_line(self):
        for changes in [{"kind": "editorial_summary"}, {"content_type": "original_paraphrase"},
                        {"retrieval_question": "What should the agent choose?"}]:
            with self.subTest(changes=changes):
                path = self.write_chunks([fixture_record(**changes)])
                with self.assertRaisesRegex(ValueError, "Editorial/evaluation") as raised:
                    load_source_chunks(path)
                self.assertIn(f"{path}:1:", str(raised.exception))

    def test_loader_rejects_malformed_duplicate_and_empty_input(self):
        valid = fixture_record()
        for rows in [[valid, valid], [fixture_record(text=" ")], [fixture_record(year=True)],
                     [{"chunk_id": "missing-fields"}], [None], []]:
            with self.subTest(rows=rows):
                path = self.write_chunks(rows)
                with self.assertRaises(ValueError) as raised:
                    load_source_chunks(path)
                self.assertIn(str(path), str(raised.exception))
        path.write_text('{"bad json":\n', encoding="utf-8")
        with self.assertRaises(ValueError) as raised:
            load_source_chunks(path)
        self.assertIn(f"{path}:1:", str(raised.exception))

    def test_index_uses_supplied_ranker_and_source_filter_statistics(self):
        rows = [fixture_record(), fixture_record("B__001", "B", text="Causal temporal windows."),
                fixture_record("B__002", "B", text="RMS amplitude and temporal windows.")]
        index = PaperIndex([SourceChunk(**row) for row in rows])
        for source in (None, "B"):
            with self.subTest(source=source):
                expected = rank_records(rows, "RMS temporal", top=3, source=source)
                actual = index.search("RMS temporal", source_id=source)
                self.assertEqual([(hit.score, hit.chunk_id) for hit in actual],
                                 [(score, row["chunk_id"]) for score, row in expected])

    def test_saved_json_preserves_settings_identity_results_and_order_ties(self):
        a = SourceChunk(**fixture_record("A__001", "A"))
        b = SourceChunk(**fixture_record("B__001", "B"))
        index = PaperIndex([b, a])
        self.assertEqual([hit.chunk_id for hit in index.search("RMS")], [b.chunk_id, a.chunk_id])
        self.assertNotEqual(index.index_id, PaperIndex([a, b]).index_id)
        path = self.root / "built" / "index.json"
        index.save(path)
        payload = json.loads(path.read_text())
        self.assertEqual(payload["settings"], BM25_SETTINGS)
        self.assertEqual(payload["chunks"], [b.to_record(), a.to_record()])
        restored = PaperIndex.load(path)
        self.assertEqual(restored.index_id, index.index_id)
        self.assertEqual(restored.search("RMS"), index.search("RMS"))

    def test_load_rejects_corrupt_or_changed_snapshots_with_file_context(self):
        path = self.root / "index.json"
        for text in ["not JSON", "[]", '{"chunks":[]}']:
            with self.subTest(text=text):
                path.write_text(text)
                with self.assertRaises(ValueError) as raised:
                    PaperIndex.load(path)
                self.assertIn(str(path), str(raised.exception))
        PaperIndex([SourceChunk(**fixture_record())]).save(path)
        payload = json.loads(path.read_text())
        payload["chunks"][0]["text"] = "Changed source text"
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "source content or order"):
            PaperIndex.load(path)
        with self.assertRaises(FileNotFoundError):
            PaperIndex.load(self.root / "missing.json")

    def test_search_no_match_and_invalid_arguments(self):
        index = PaperIndex([SourceChunk(**fixture_record())])
        self.assertEqual(index.search("astronomy galaxies"), [])
        for args in [{"query": " "}, {"query": "RMS", "top_k": 0},
                     {"query": "RMS", "top_k": True}, {"query": "RMS", "source_id": ""}]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                index.search(**args)
        with self.assertRaisesRegex(ValueError, "No indexed source passages"):
            index.search("RMS", source_id="missing")

    def test_original_cli_and_shared_index_return_same_chunk_ids(self):
        query = "RMS muscle amplitude"
        source_rows = [fixture_record(), fixture_record("B__001", "B"),
                       fixture_record("B__002", "B", text="Temporal causal windows.")]
        self.write_chunks(source_rows)
        script = self.root / "search.py"
        script.write_text(SEARCH_SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
        command = [sys.executable, "-S", str(script), query, "--top", "2", "--json",
                   "--source", "B"]
        result = subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True)
        rows = json.loads(result.stdout)
        expected = rank_records(source_rows, query, top=2, source="B")
        self.assertEqual(rows, [row for _, row in expected])

    def test_query_accumulation_is_independent_of_hash_seed(self):
        code = (
            "import json; from EMG_Literature_Pack.rag.search import rank_records; "
            f"rows=json.loads({json.dumps([fixture_record(), fixture_record('B__001', 'B')])!r}); "
            "print(json.dumps([(score,row['chunk_id']) for score,row in "
            "rank_records(rows,'RMS amplitude muscle synthetic')]))"
        )
        outputs = [subprocess.run([sys.executable, "-S", "-c", code], cwd=REPO, check=True,
                                  capture_output=True, text=True,
                                  env={**os.environ, "PYTHONHASHSEED": seed}).stdout
                   for seed in ("1", "2")]
        self.assertEqual(outputs[0], outputs[1])

    def test_tool_cli_build_search_logs_preserve_pdf_and_xml_sources(self):
        pdf = fixture_record(
            "PDF__001", "PDF", authors="Synthetic PDF Author", year=2001,
            doi="10.0000/synthetic-pdf", section="PDF page 4 / Figure 1",
            source_format="pdf_text_layer", source_file="originals/fixture.pdf",
            kind="figure_caption", text="RMS muscle amplitude features.",
            previous_chunk_id="PDF__000", next_chunk_id="PDF__002",
        )
        xml = fixture_record(
            "XML__001", "XML", authors="Synthetic XML Author α",
            doi="10.0000/synthetic-xml", section="2. Methods / Table 1",
            kind="table_xml", text="<table><tr><td>RMS &amp; causal windows α</td></tr></table>",
        )
        chunks_path = self.write_chunks([pdf, xml])
        index_path = self.root / "built" / "index.json"
        metadata = json.loads(self.run_cli(
            "build", "--chunks", chunks_path, "--out", index_path,
        ).stdout)
        self.assertEqual(metadata["sources"], 2)
        self.assertEqual(metadata["chunks"], 2)
        self.assertEqual(metadata["settings"], BM25_SETTINGS)
        log_path = self.root / "run" / "queries.jsonl"
        cases = [
            ("amplitude", None, pdf, 4),
            ("causal", None, xml, None),
            ("RMS", "PDF", pdf, 4),
            ("astronomy galaxies", None, None, None),
        ]
        outputs = []
        for query, source, row, page in cases:
            with self.subTest(query=query, source=source):
                arguments = ["search", "--index", index_path, "--query", query,
                             "--top-k", "1", "--log", log_path]
                if source is not None:
                    arguments.extend(["--source", source])
                hits = json.loads(self.run_cli(*arguments).stdout)
                outputs.append(hits)
                if row is None:
                    self.assertEqual(hits, [])
                else:
                    self.assertEqual(len(hits), 1)
                    expected = {
                        **row, "page_number": page,
                        "citation": f"{row['authors']} ({row['year']}). {row['title']}. "
                                    f"https://doi.org/{row['doi']}",
                    }
                    self.assertEqual({key: value for key, value in hits[0].items()
                                      if key != "score"}, expected)
                    self.assertGreater(hits[0]["score"], 0)
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), len(cases))
        for record, (query, source, _, _), hits in zip(records, cases, outputs):
            self.assertEqual(record["index_id"], metadata["index_id"])
            self.assertEqual(record["query"], query)
            self.assertEqual(record["top_k"], 1)
            self.assertEqual(record["source_id"], source)
            self.assertEqual(record["results"], hits)
            self.assertIn("timestamp_utc", record)
            self.assertGreaterEqual(record["elapsed_seconds"], 0)

    def test_tool_cli_rejects_invalid_search_arguments_without_traceback(self):
        path = self.root / "index.json"
        PaperIndex([SourceChunk(**fixture_record())]).save(path)
        for extra in [("--query", " "), ("--query", "RMS", "--top-k", "0"),
                      ("--query", "RMS", "--source", "missing")]:
            with self.subTest(arguments=extra):
                result = self.run_cli("search", "--index", path, *extra, check=False)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("error:", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_tool_cli_rejects_summary_input_before_writing_index(self):
        chunks = self.write_chunks([fixture_record(kind="editorial_summary")])
        path = self.root / "rejected.json"
        result = self.run_cli("build", "--chunks", chunks, "--out", path, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("Editorial/evaluation", result.stderr)
        self.assertIn(str(chunks), result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
