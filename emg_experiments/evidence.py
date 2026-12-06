"""Durable run records and reproducible matrix order."""

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import distributions
from io import StringIO
from pathlib import Path

CONDITIONS = ("A1", "A2", "A3", "B1", "B2", "B3")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


@contextmanager
def atomic_text(path: Path):
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    for delay in (0.02, 0.04, 0.08, 0.16, 0.32, None):
        try:
            temporary.replace(path)
            break
        except PermissionError as error:
            # Windows can briefly deny replacement while a sync or indexing process opens the file.
            if delay is None or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)


def write_json(path: Path, value):
    with atomic_text(path) as stream:
        stream.write(canonical(value).decode("utf-8") + "\n")


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


@contextmanager
def exclusive_directory(directory: Path):
    """Hold an OS lock. A dead process releases it without resetting experiment state."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".scheduler.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def lock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(stream, fcntl.LOCK_UN)

        try:
            lock()
        except OSError as exc:
            raise ValueError(f"An experiment process already owns {directory}") from exc
        try:
            yield
        finally:
            stream.seek(0)
            unlock()


@dataclass(frozen=True)
class RunSlot:
    run_id: str
    model_id: str
    condition: str
    repetition: int
    seed: int
    order: int


def matrix(model_ids, seeds, shuffle_seed: int) -> list[RunSlot]:
    model_ids = tuple(model_ids)
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("The qualifying model IDs must be unique")
    slots = []
    for repetition, seed in enumerate(seeds, 1):
        order = list(CONDITIONS)
        random.Random(f"{shuffle_seed}:{repetition}").shuffle(order)
        indexed = list(enumerate(model_ids, 1))
        for position, condition in enumerate(order):
            # Adjacent matched runs alternate the leading model within each repetition.
            paired = indexed if (shuffle_seed + repetition + position) % 2 == 0 else indexed[::-1]
            for model_index, model_id in paired:
                run_id = f"model-{model_index}-rep-{repetition}-{condition}"
                slots.append(RunSlot(run_id, model_id, condition, repetition, seed, len(slots) + 1))
    return slots


def git_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=5, check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment(root: Path) -> dict:
    return {
        "git_commit": git_commit(root),
        "python": sys.version,
        "packages": {p.metadata["Name"]: p.version for p in distributions()},
        "hardware": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpu": os.cpu_count()},
    }


class RunEvidence:
    def __init__(self, directory: Path):
        self.directory = directory
        self.manifest = directory / "run.json"
        self.events = directory / "events.jsonl"

    def start(self, manifest: dict):
        self.directory.mkdir(exist_ok=True)
        if self.manifest.exists():
            raise ValueError(f"Run already exists in {self.directory}")
        if self.events.exists():
            raise ValueError(f"Run has events without a manifest in {self.directory}")
        self.update({**manifest, "status": "running", "started_at": now()})

    def update(self, manifest: dict):
        write_json(self.manifest, manifest)

    def event(self, name: str, fields: dict):
        entry = {"event": name, "timestamp": now(), **fields}
        with self.events.open("ab") as stream:
            stream.write(canonical(entry) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    def finish(self, status: str, **fields) -> dict:
        current = read_json(self.manifest)
        updated = {**current, **fields, "status": status, "ended_at": now()}
        self.update(updated)
        return updated

    def reconcile(self, *, account=None) -> dict:
        current = read_json(self.manifest)
        if current["status"] == "running":
            # Preserve an elapsed lower bound from complete records through the last durable event.
            last = None
            allocated = []
            accounted = []
            incomplete = False
            if self.events.exists():
                with self.events.open("rb") as stream:
                    for line in stream:
                        try:
                            if not line.endswith(b"\n"):
                                raise ValueError("Incomplete event record")
                            event = json.loads(line)
                            name = event["event"]
                            if name != "interrupted":
                                last = datetime.fromisoformat(event["timestamp"])
                            if name == "attempt_started":
                                allocated.append(event["attempt"])
                            if name == "provider_usage":
                                accounted.append(event["usage"])
                        except (ValueError, KeyError, TypeError):
                            incomplete = True
            accounting = account() if account is not None else {
                "cost": {**current.get("cost", {}), "status": "unknown_after_interruption", "gross_usd": None}}
            if not incomplete:
                self.event("interrupted", {"reason": "Process ended without recording a terminal result"})
            lower_bound = ((last - datetime.fromisoformat(current["started_at"])).total_seconds()
                           if last is not None else 0.0)
            return self.finish("interrupted", reason="In-progress run preserved without retry",
                               seconds=None, seconds_lower_bound=max(0.0, lower_bound),
                               recorded_provider_usage=accounted, allocated_attempts=allocated,
                               event_log_incomplete=incomplete, **accounting)
        return current


def index_runs(root: Path, manifests: list[dict]):
    fields = ("run_id", "model_id", "condition", "repetition", "seed", "status", "seconds", "validation_mae",
              "predictions_file", "gross_usd", "reason")
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for run in manifests:
        row = {field: run.get(field) for field in fields}
        row["gross_usd"] = (run.get("cost") or {}).get("gross_usd")
        writer.writerow(row)
    text = stream.getvalue()
    path = root / "run_index.csv"
    try:
        if path.read_bytes() == text.encode("utf-8"):
            return
    except FileNotFoundError:
        pass
    with atomic_text(path) as output:
        output.write(text)
