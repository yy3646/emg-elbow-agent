from hashlib import sha256
from zipfile import ZipFile

import pytest

from emg_experiments.source_snapshot import create_source_snapshot, verify_source_snapshot


def test_source_snapshot_contains_exact_reviewed_sources_and_excludes_local_state(tmp_path):
    for file in ("emg_experiments/task1.py", "emg_experiments/task3.py", "configs/experiments.formal-v4.local.json",
                 "data/fixture.csv", "credentials.json", "Claude_EMG_Tasks_4_and_5.md"):
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(file)
    archive = tmp_path / "snapshot.zip"
    create_source_snapshot(tmp_path, archive)
    checksum = sha256(archive.read_bytes()).hexdigest()
    with ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == {"emg_experiments/task1.py", "emg_experiments/task3.py", "SOURCE_SHA256.json"}
    assert verify_source_snapshot(tmp_path, archive, checksum)["file_count"] == 2
    with pytest.raises(FileExistsError):
        create_source_snapshot(tmp_path, archive)
    with pytest.raises(ValueError, match="fingerprint"):
        verify_source_snapshot(tmp_path, archive, "0" * 64)
    (tmp_path / "emg_experiments/task3.py").write_text("changed working source")
    with pytest.raises(ValueError, match="differs from the checkout"):
        verify_source_snapshot(tmp_path, archive, checksum)
