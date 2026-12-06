"""Run untrusted predictor source only in a local, resource-limited Linux container."""

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Sequence

from .compliance import OPEN_CODE_POLICY, CodeComplianceError, check_source
from .data import TrainingRecording
from .evidence import write_json

WORKER_CONTRACT = (
    "Define fit(recordings, seed) and predict(history, state) in one Python module. "
    "Fit receives a tuple of dictionaries with only emg and angles keys. Each value is a plain Python list "
    "of floats. Use built-ins such as sum(values), len(values) and indexing. Fit returns JSON-safe state. "
    "Predict receives a tuple of at most 512 causal EMG samples ending at the current sample and returns "
    "one finite number. Use only the Python 3.11 standard library. NumPy and other third-party packages "
    "are unavailable. Treat prediction as a pure function of its history and state. "
    "Use exactly one candidate fit and a checkpoint of at most 8 MiB."
)
DEFAULT_IMAGE = "emg-experiment-worker:local"
MAX_FRAME = 8 * 1024 * 1024
PROXY_NAMES = ("HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY", "NO_PROXY")
SLOT_OWNER_LABEL = "org.emg-experiments.parallel-slot"


class WorkerError(RuntimeError):
    pass


class PredictorError(WorkerError):
    """Safe details from a private worker frame, without child exception text."""

    def __init__(self, phase, reported):
        hints = {
            "AttributeError": "Use list operations such as sum(values) in place of array methods.",
            "ModuleNotFoundError": "Import only Python standard-library modules.",
            "ImportError": "Import only Python standard-library modules.",
            "TypeError": "Check argument types, fit/predict signatures, and JSON-safe state.",
            "ValueError": "Check the fit/predict contract and return finite numeric predictions.",
            "IndexError": "Check bounds for short histories and plain input lists.",
            "KeyError": "Use the exact input keys and match the keys of your saved state.",
            "ZeroDivisionError": "Handle empty denominators or zero-variance signals.",
            "SyntaxError": "Submit a syntactically complete Python module.",
        }
        self.phase = phase
        self.error_class = reported if isinstance(reported, str) and reported in hints else "PredictorException"
        hint = hints.get(self.error_class, "Check the required signatures and bounded causal prediction contract.")
        super().__init__(f"{self.error_class} during {phase} inside the container. {hint}")


class WorkerUnavailable(WorkerError):
    pass


class WorkerTimeout(WorkerError, TimeoutError):
    pass


def docker_command(endpoint: str, arguments: list[str]) -> list[str]:
    if not endpoint.startswith(("npipe:////./pipe/", "unix:///")):
        raise WorkerUnavailable("Parallel workers require the frozen local Docker endpoint")
    return ["docker", "--host", endpoint, *arguments]


def _docker_env() -> dict:
    return {key: value for key, value in os.environ.items() if key.upper() != "DOCKER_CONTEXT"}


def docker_query(endpoint: str, arguments: list[str], *, timeout: float = 15) -> str:
    try:
        result = subprocess.run(docker_command(endpoint, arguments), env=_docker_env(), capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=timeout, check=True)
    except subprocess.TimeoutExpired:
        raise WorkerTimeout(f"Docker {arguments[0]} exceeded its time allowance") from None
    except (OSError, subprocess.SubprocessError):
        raise WorkerUnavailable(f"Unable to verify Docker {arguments[0]} on the frozen local endpoint") from None
    return result.stdout.strip()


def _owner_label(owner: str) -> str:
    if not isinstance(owner, str) or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", owner) is None:
        raise ValueError("Invalid parallel container owner")
    return f"{SLOT_OWNER_LABEL}={owner}"


class DockerWorker:
    def __init__(self, image: str = DEFAULT_IMAGE, timeout_seconds: float = 120, cpus: float = 1,
                 memory_mb: int = 512, pids: int = 32, strict_compliance: bool = False, *,
                 slot_owner: str | None = None, staging_root: Path | None = None):
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in (timeout_seconds, cpus, memory_mb, pids)):
            raise ValueError("Docker time, CPU, memory, and process limits must be positive")
        if type(memory_mb) is not int or type(pids) is not int:
            raise ValueError("Docker memory and process limits must be integers")
        if type(strict_compliance) is not bool:
            raise ValueError("Open-code compliance must be an explicit boolean")
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.cpus = cpus
        self.memory_mb = memory_mb
        self.pids = pids
        self.strict_compliance = strict_compliance
        self.identity = None
        self.slot_owner = slot_owner
        self.staging_root = staging_root
        if slot_owner is not None:
            _owner_label(slot_owner)
            if staging_root is None:
                raise ValueError("Parallel Docker slots require a private staging root")

    @staticmethod
    def cleanup_owned(endpoint: str, owner: str) -> None:
        """Remove only containers with the exact slot label after its host process tree stops."""
        listing = ["ps", "--all", "--quiet", "--no-trunc", "--filter", f"label={_owner_label(owner)}"]
        owned = docker_query(endpoint, listing).splitlines()
        if not owned:
            return
        if any(re.fullmatch(r"[a-f0-9]{64}", item) is None for item in owned):
            raise WorkerUnavailable("Docker returned an invalid owned container ID")
        try:
            docker_query(endpoint, ["rm", "--force", *owned])
        except WorkerUnavailable:
            # The daemon may finish automatic removal between list and remove.
            pass
        if docker_query(endpoint, listing):
            raise WorkerUnavailable("The slot's Docker containers did not release their ownership")

    def _query(self, args: list[str], hint: str) -> str:
        try:
            result = subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", timeout=15, check=True)
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError) as error:
            detail = getattr(error, "stderr", None)
            tail = detail.strip().splitlines()[-1] if isinstance(detail, str) and detail.strip() else type(error).__name__
            raise WorkerUnavailable(f"{hint} ({tail})") from None

    def preflight(self) -> dict:
        if self.identity is not None:
            return dict(self.identity)
        if shutil.which("docker") is None:
            raise WorkerUnavailable("Install Docker Desktop with its WSL 2 Linux engine, then run docker desktop start")
        endpoint = os.environ.get("DOCKER_HOST") if not os.environ.get("DOCKER_CONTEXT") else None
        if not endpoint:
            endpoint = self._query(["context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
                                   "Select a local Docker Desktop context")
        if not endpoint.startswith(("npipe:////./pipe/", "unix:///")):
            raise WorkerUnavailable("Select a local Docker engine. Remote engines may receive private training data")
        version = self._query(["version", "--format", "{{.Server.Version}} {{.Server.Os}}"],
                              "Open Docker Desktop with its Linux engine and run from a terminal with Docker access")
        if not version.endswith(" linux"):
            raise WorkerUnavailable("Switch Docker Desktop to Linux containers")
        image_id = self._query(["image", "inspect", "--format", "{{.Id}}", self.image],
                               "Build the worker with docker build -t emg-experiment-worker:local .\\worker")
        if not image_id.startswith("sha256:"):
            raise WorkerUnavailable("Docker did not return a content-addressed local worker image ID")
        self.identity = {"image_id": image_id, "engine": version, "endpoint": endpoint, "cpus": self.cpus,
                         "memory_mb": self.memory_mb, "pids": self.pids, "operation_timeout_s": self.timeout_seconds}
        if self.strict_compliance:
            self.identity["open_code_policy"] = OPEN_CODE_POLICY["version"]
        return dict(self.identity)

    def _command(self, name: str, source: Path, operation: str, start_index: int) -> list[str]:
        identity = self.preflight()
        image_id = identity["image_id"]
        if "," in str(source):
            raise WorkerError("The Docker staging directory path cannot contain commas")
        memory = f"{self.memory_mb}m"
        flags = ["docker", "run", "--rm", "--pull=never", "--name", name, "--interactive", "--network=none",
                 "--read-only", "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                 "--ipc=none", "--log-driver=none", f"--cpus={self.cpus}", f"--memory={memory}",
                 f"--memory-swap={memory}", f"--pids-limit={self.pids}",
                 "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777",
                 "--mount", f"type=bind,source={source},target=/input,readonly"]
        for key in PROXY_NAMES:
            flags.extend(("--env", f"{key}=", "--env", f"{key.lower()}="))
        compliance = [OPEN_CODE_POLICY["version"]] if self.strict_compliance else []
        if self.slot_owner is not None:
            allowed = {"candidate.py", "training.json"} if operation == "fit" else {"candidate.py", "state.json"}
            if (source.parent != self.staging_root.resolve(strict=True) or {file.name for file in source.iterdir()} != allowed
                    or not all(file.is_file() and not file.is_symlink() for file in source.iterdir())):
                raise WorkerError("The Docker mount must contain only the slot's allowlisted operation files")
            flags = docker_command(identity["endpoint"], ["create", "--label", _owner_label(self.slot_owner), *flags[2:]])
        return [*flags, image_id, operation, str(start_index), *compliance]

    def _deadline(self, seconds) -> float:
        requested = self.timeout_seconds if seconds is None else seconds
        if not math.isfinite(requested) or requested <= 0:
            raise WorkerTimeout("Worker time allowance exhausted")
        return time.monotonic() + min(requested, self.timeout_seconds)

    def fit(self, code: str, training: Sequence[TrainingRecording], artifact_dir: Path, *, seed: int,
            timeout_seconds: float | None = None):
        deadline = self._deadline(timeout_seconds)
        if not isinstance(code, str) or not 1 <= len(code.strip()) <= 16_000 or not training:
            raise WorkerError("A fit requires one bounded candidate module and training recordings")
        if self.strict_compliance:
            check_source(code)
        with tempfile.TemporaryDirectory(prefix="emg-fit-", dir=self.staging_root) as directory:
            staged = Path(directory).resolve()
            (staged / "candidate.py").write_text(code, encoding="utf-8")
            write_json(staged / "training.json", {"seed": seed, "recordings": [
                {"emg": item.emg, "angles": item.angles} for item in training]})
            with closing(self._run(staged, "fit", deadline)) as frames:
                frame = next(frames)
                if self.strict_compliance and frame.pop("compliance", None) != OPEN_CODE_POLICY["version"]:
                    raise WorkerError("Docker image did not confirm the formal open-code policy during fit")
                if frame.keys() != {"state"}:
                    raise WorkerError("Fit did not return one JSON checkpoint state")
                next(frames, None)
        artifact_dir.mkdir(parents=True, exist_ok=False)
        (artifact_dir / "candidate.py").write_text(code, encoding="utf-8")
        write_json(artifact_dir / "state.json", frame["state"])

    def predict(self, artifact_dir: Path, emg: Sequence[float], *, start_index: int = 0,
                timeout_seconds: float | None = None) -> list[float]:
        deadline = self._deadline(timeout_seconds)
        if type(start_index) is not int or not 0 <= start_index < len(emg):
            raise WorkerError("Invalid causal prediction coverage")
        with tempfile.TemporaryDirectory(prefix="emg-predict-", dir=self.staging_root) as directory:
            staged = Path(directory).resolve()
            for name in ("candidate.py", "state.json"):
                source = artifact_dir / name
                if source.is_symlink() or not source.is_file() or source.stat().st_size > MAX_FRAME:
                    raise WorkerError("Checkpoint requires bounded regular source and state files")
                shutil.copyfile(source, staged / name)
            if self.strict_compliance:
                check_source((staged / "candidate.py").read_text(encoding="utf-8"))
            with closing(self._run(staged, "predict", deadline, emg, start_index)) as frames:
                predictions = []
                for frame in frames:
                    value = frame.get("value")
                    if frame.keys() != {"value"} or type(value) not in (int, float) or not math.isfinite(value):
                        raise WorkerError("Predictor did not return a finite numeric response")
                    predictions.append(float(value))
        return predictions

    def _run(self, source: Path, operation: str, deadline: float, emg=(), start_index=0):
        prefix = "emg-worker-" if self.slot_owner is None else "emg-parallel-"
        name = prefix + uuid.uuid4().hex
        command = self._command(name, source, operation, start_index)
        if deadline <= time.monotonic():
            raise WorkerTimeout("Worker time allowance exhausted before starting the container")
        process_options = {}
        if self.slot_owner is not None:
            endpoint = self.identity["endpoint"]
            # Split create from start. A create completing after its client dies leaves a stopped container.
            # Once a start is possible, cleanup can identify and remove the exact container by slot label.
            try:
                container_id = docker_query(endpoint, command[3:], timeout=deadline - time.monotonic())
                if re.fullmatch(r"[a-f0-9]{64}", container_id) is None:
                    raise WorkerUnavailable("Docker create did not return an owned container ID")
                if deadline <= time.monotonic():
                    raise WorkerTimeout("Worker time allowance exhausted before starting the container")
                command = docker_command(endpoint, ["start", "--attach", "--interactive", container_id])
                process_options["env"] = _docker_env()
            except BaseException:
                self.cleanup_owned(endpoint, self.slot_owner)
                raise
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       **process_options)
        except OSError:
            if self.slot_owner is not None:
                self.cleanup_owned(endpoint, self.slot_owner)
            raise WorkerUnavailable("Unable to start Docker. Run preflight offline from a terminal with Docker access") from None
        executor = ThreadPoolExecutor(max_workers=1)
        done = False

        def read_frame(value=None):
            if value is not None:
                process.stdin.write(json.dumps(float(value), allow_nan=False).encode("ascii") + b"\n")
                process.stdin.flush()
            line = process.stdout.readline(MAX_FRAME + 1)
            if not line or len(line) > MAX_FRAME or not line.endswith(b"\n"):
                raise WorkerError("Container protocol returned no complete bounded response")
            try:
                frame = json.loads(line)
            except (ValueError, UnicodeError):
                raise WorkerError("Container protocol returned malformed JSON") from None
            if not isinstance(frame, dict):
                raise WorkerError("Container protocol returned a non-object frame")
            if "error" in frame:
                if self.strict_compliance and frame["error"] in ("PredictionDependsOnEarlierCall", "PredictionStateWrite"):
                    raise CodeComplianceError({
                        "PredictionDependsOnEarlierCall": "Repeated, interleaved, or fresh-module predictions differed on identical history and state",
                        "PredictionStateWrite": "Prediction attempted to mutate the read-only fitted state",
                    }[frame["error"]])
                raise PredictorError(operation, frame["error"])
            return frame

        def exchange(value=None):
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                return executor.submit(read_frame, value).result(timeout=remaining)
            except TimeoutError:
                raise WorkerTimeout("Docker predictor exceeded the time allowance") from None
            except OSError:
                raise WorkerError("Docker predictor closed the sample stream") from None

        try:
            if operation == "fit":
                yield exchange()
            else:
                expected = {"ready": True}
                if self.strict_compliance:
                    expected["compliance"] = OPEN_CODE_POLICY["version"]
                if exchange() != expected:
                    raise WorkerError("Predictor did not reload the checkpoint")
                for index, sample in enumerate(emg):
                    frame = exchange(sample)
                    if index < start_index:
                        if frame != {"primed": True}:
                            raise WorkerError("Worker did not prime the causal history")
                    else:
                        yield frame
            process.stdin.close()
            try:
                code = process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                raise WorkerTimeout("Docker container did not exit within the time allowance") from None
            if code != 0:
                raise WorkerError(f"Docker worker exited with code {code}")
            done = True
        finally:
            try:
                if not done:
                    process.kill()
                    process.wait()
                    if self.slot_owner is not None:
                        self.cleanup_owned(endpoint, self.slot_owner)
                    else:
                        try:
                            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10, check=False)
                        except (OSError, subprocess.SubprocessError):
                            pass
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
                process.stdin.close()
                process.stdout.close()
