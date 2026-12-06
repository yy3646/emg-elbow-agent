import hashlib
import json
from pathlib import Path

import pytest

from emg_experiments.task3 import development_retriever, formal_retriever
from emg_experiments.config import check_papers, config_file
from emg_experiments.evidence import digest


def _selection(path, source_ids):
    # Windows PowerShell's Set-Content -Encoding UTF8 adds a BOM.
    path.write_text(json.dumps(source_ids), encoding="utf-8-sig")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_development_search_preserves_citation_and_explicit_corpus_identity():
    retriever = development_retriever()
    assert retriever.identity.development and not retriever.identity.synthetic
    assert len(retriever.identity.paper_ids) == 9
    result = retriever.retrieve("RMS features for elbow angle estimation", limit=1, timeout_s=10)
    hit, = result.passages
    assert hit.passage_id == "tri_features_2017__017"
    assert hit.paper_id == "tri_features_2017"
    assert "https://doi.org/10.15598/aeee.v15i3.2177" in hit.citation
    assert hit.location.startswith("originals/tri_features_2017.pdf | PDF page 7")
    assert "RMS" in hit.text
    assert result.usage["gross_usd"] == 0
    assert result.usage["index_id"] == retriever.identity.index_sha256


def test_frozen_formal_retriever_indexes_only_the_supplied_source_ids(tmp_path):
    development = development_retriever()
    ids = development.identity.paper_ids[:6]
    selection = tmp_path / "test-subset.json"
    selected_hash = _selection(selection, ids)
    formal = formal_retriever(selection, expected_sha256=selected_hash, expected_count=6)
    assert not formal.identity.development
    assert formal.identity.paper_ids == ids
    assert formal.identity.index_sha256 != development.identity.index_sha256
    assert formal.identity.corpus_sha256 != development.identity.corpus_sha256
    hits = formal.retrieve("RMS features for elbow angle estimation", limit=3, timeout_s=10).passages
    assert hits and all(hit.paper_id in ids for hit in hits)


def test_formal_retrieval_requires_a_confirmed_subset_hash_and_known_source_ids(tmp_path):
    ids = development_retriever().identity.paper_ids
    selection = tmp_path / "test-subset.json"
    frozen = _selection(selection, ids)
    with pytest.raises(ValueError, match="6–8 distinct approved source IDs"):
        formal_retriever(selection, expected_sha256=frozen, expected_count=len(ids))

    selected = (*ids[:5], "not-a-primary-source-id")
    frozen = _selection(selection, selected)
    with pytest.raises(ValueError, match="missing from the primary-source corpus"):
        formal_retriever(selection, expected_sha256=frozen, expected_count=6)

    _selection(selection, ids[:6])
    with pytest.raises(ValueError, match="differs from its approved SHA-256"):
        formal_retriever(selection, expected_sha256=frozen, expected_count=6)


def test_approved_nine_source_freeze_and_real_citation(tmp_path):
    configs = Path(__file__).resolve().parents[1] / "configs"
    config = config_file(configs / "emg-experiments.example.json")
    retriever = check_papers(config, configs)
    assert not retriever.identity.development and not retriever.identity.synthetic
    assert len(retriever.identity.paper_ids) == 9 and retriever.identity.chunk_count == 279
    assert retriever.retrieve("RMS features for elbow angle estimation", limit=1, timeout_s=5).passages[0].passage_id == "tri_features_2017__017"
    selection = configs / config["papers"]["selection_file"]
    frozen = json.loads((configs / config["papers"]["freeze_file"]).read_text(encoding="utf-8"))
    frozen["index_id"] = "0" * 64
    changed = tmp_path / "modified-index.json"
    changed.write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the approved freeze"):
        formal_retriever(selection, expected_sha256=config["papers"]["selection_sha256"], expected_count=9,
                         freeze_file=changed, freeze_sha256=digest(frozen))
