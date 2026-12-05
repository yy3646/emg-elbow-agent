# EMG elbow-angle literature pack

Start with [the paper index](PAPER_INDEX.md) to open an individual article. The source collection covers 12 papers selected for a course experiment predicting elbow angle from biceps EMG. Pan et al. concerns lower-limb gait and supplies an adjacent-domain model comparison.

| What you need | Open this |
|---|---|
| Read articles with their original figures, equations and tables | [Paper index](PAPER_INDEX.md) and the PDFs in `originals/` |
| Inspect machine-readable article structure | The seven original journal or Europe PMC XML files alongside their PDFs |
| Read the extracted passages by paper | Markdown files in `reading/` |
| Index source-derived passages for an agent | [source_chunks.jsonl](rag/source_chunks.jsonl) |
| Inspect the three papers represented by links | [link_only_summaries.jsonl](rag/link_only_summaries.jsonl), labeled editorial summaries |
| Check whether search finds expected evidence | [21 evidence cards](evaluation/evidence_cards.jsonl) and [reading notes](evaluation/reading_notes.md) |
| Cite the papers or check reuse conditions | [references.bib](sources/references.bib) and [papers.csv](sources/papers.csv) |

## What is included

Nine complete PDFs have 129 pages in total. Seven sources also have original XML. The source-only retrieval file contains 279 records from these nine articles. The six editorial records for Tang, Sommer and Triwiyanto's noise study are in a separate optional file. Their direct reading links and the reason each PDF is missing appear in the index.

## Use in the course experiment

1. Load `rag/source_chunks.jsonl` as UTF-8 JSON Lines. One line is one record. Index the section heading and text; keep the paper ID, DOI, license and original-file path attached. A local or hosted vector index can ingest the same records.
2. Retrieve an initial set of three to five passages. Use the neighboring chunk IDs or the original file for additional context. A table has its own record and may be distant from the paragraph that cites it; match the table number within the same paper.
3. To include the other three studies, index `rag/link_only_summaries.jsonl` as a separately tagged source and report that choice. A strictly primary-text run covers nine studies. Freeze the same corpus and retrieval settings for all three literature-enabled agents. Keep the evaluation cards outside the formal index.
4. Run the included keyword search to check the files before connecting an API model. It uses Python 3 and its standard library. From this directory:

```sh
python rag/search.py "adjacent overlapping windows biceps" --source tri_window_2018
python rag/search.py "median frequency mean absolute value" --source liu_setcn_2023 --top 3 --json
```

## How to interpret retrieved text

Most XML passages combine adjacent paragraphs within one subsection, up to about 460 words. Tables and figure captions have separate records. The two PDF-only papers use text-layer extraction with PDF page numbers. The reading extracts omit the reference lists and do not reproduce the full page layout. Equations, plots, merged table headers and text spanning columns are best checked against the original PDF. A caption describes an image; it does not contain the underlying plotted data.

Lin et al. is provided for noncommercial use with its original PDF and XML. Its retrieval records contain complete source prose paragraphs or complete table XML fragments. For Liu et al., the publisher PDF states CC BY 4.0 and the XML states CC BY-NC-SA 4.0. The XML-derived passages follow the XML notice. Per-source license and attribution details are in the catalog and the originals. Independently credited third-party material may have distinct terms in an article.

The Liu et al. PDF was losslessly recompressed for browser upload. Its 24 pages have identical extracted text and identical page renderings at 72 dpi to the downloaded PDF. The other PDF and XML files are unchanged downloads. Reading text and JSONL are extraction formats: whitespace, equation notation and table layout may differ from the published rendering. The published files control when a numerical detail is unclear. SHA-256 hashes in `sources/checksums.sha256` identify the archive contents.
