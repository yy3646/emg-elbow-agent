"""Archive the reviewed checkout inputs needed to reproduce formal execution."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

from .evidence import canonical

MANIFEST = "SOURCE_SHA256.json"
TOOLKIT = "EMG_Course_Toolkit/EMG_Course_Toolkit"
SOURCE_PATTERNS = (
    ".gitignore", "README.md", "requirements-experiments.txt",
    "emg_experiments/*.py", "worker/*.py", "worker/Dockerfile", "tests/test_*.py",
    "paper_retrieval/*.py", "paper_retrieval/README.md",
    f"{TOOLKIT}/emg_tools/*.py", f"{TOOLKIT}/tests/test_*.py", f"{TOOLKIT}/requirements.txt", f"{TOOLKIT}/README.md",
    "configs/emg-experiments*.example.json", "configs/approved-paper-ids.json", "configs/approved-paper-index.json",
    "EMG_Literature_Pack/rag/search.py", "EMG_Literature_Pack/rag/source_chunks.jsonl",
    "EMG_Literature_Pack/sources/papers.csv", "docs/formal-v4-runbook.md", "docs/model-selection.md",
    "docs/formal-execution-audit.md", "docs/open-code-review.md",
)


def _sources(root: Path, *, parallel=False) -> dict[str, bytes]:
    root = root.resolve(strict=True)
    parallel_docs = ("docs/formal-parallel-runbook.md", "docs/formal-parallel-capacity.md", "docs/formal-parallel-launch.md")
    patterns = SOURCE_PATTERNS + parallel_docs if parallel else SOURCE_PATTERNS
    files = {path for pattern in patterns for path in root.glob(pattern)}
    if any(not path.is_file() or path.resolve(strict=True) != path for path in files):
        raise ValueError("Snapshot sources must be regular files in the checkout")
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(files)}


def _manifest(sources: dict[str, bytes]) -> bytes:
    return canonical({name: sha256(content).hexdigest() for name, content in sources.items()}) + b"\n"


def create_source_snapshot(root: Path, destination: Path, *, parallel=False) -> None:
    sources = _sources(root, parallel=parallel)
    contents = BytesIO()
    with ZipFile(contents, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in sorted({**sources, MANIFEST: _manifest(sources)}.items()):
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    with destination.open("xb") as output:
        output.write(contents.getbuffer())


def verify_source_snapshot(root: Path, archive_path: Path, expected_sha256: str, *, parallel=False) -> dict:
    data = archive_path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError("The formal source archive fingerprint changed")
    sources = _sources(root, parallel=parallel)
    try:
        with ZipFile(BytesIO(data)) as archive:
            names = archive.namelist()
            if sorted(names) != sorted([*sources, MANIFEST]) or archive.read(MANIFEST) != _manifest(sources):
                raise ValueError("The formal source archive manifest differs from the checkout")
            if any(archive.read(name) != content for name, content in sources.items()):
                raise ValueError("The formal source archive contents differ from the checkout")
    except BadZipFile as error:
        raise ValueError("The formal source archive is not a valid ZIP") from error
    return {"sha256": expected_sha256, "file_count": len(sources),
            "manifest_sha256": sha256(_manifest(sources)).hexdigest()}
