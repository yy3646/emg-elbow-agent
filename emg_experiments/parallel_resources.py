"""Admission and Windows process ownership for isolated formal slot controllers."""

import ctypes
import math
import os
import struct
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

from .compute import _drain_job, _kernel, _owned_job, _require_windows, _start_job_process
from .evidence import exclusive_directory
from .worker import docker_query


MIB = 1024 ** 2
SLOT_COMPUTE_MIB = 4096
HOST_PHYSICAL_HEADROOM_MIB = 4096
HOST_COMMIT_HEADROOM_MIB = 6144
COORDINATOR_GROWTH_MIB = 256
SLOT_CONTROLLER_PHYSICAL_MIB = 768
SLOT_CONTROLLER_COMMIT_MIB = 2304
NATIVE_WORKER_PHYSICAL_MIB = 1280
NATIVE_WORKER_COMMIT_MIB = 1792
DOCKER_WORKER_PHYSICAL_MIB = 1536
DOCKER_WORKER_COMMIT_MIB = 2048
MEASURED_DATASET_ALLOWANCE_MIB = 502
DOCKER_HOST_PHYSICAL_GROWTH_MIB = 512
DOCKER_HOST_COMMIT_GROWTH_MIB = 1024
DOCKER_GUEST_HEADROOM_MIB = 2048
DOCKER_GUEST_FOUR_WAY_MIN_AVAILABLE_MIB = DOCKER_GUEST_HEADROOM_MIB + 2 * SLOT_COMPUTE_MIB
DOCKER_DESKTOP_ENDPOINT = "npipe:////./pipe/dockerDesktopLinuxEngine"


class ResourceBlocked(RuntimeError):
    """There is insufficient verified capacity for the next frozen cohort."""


@dataclass(frozen=True)
class NativeCore:
    logical_mask: int
    efficiency_class: int


@dataclass(frozen=True)
class SlotResources:
    run_id: str
    affinity_mask: int
    docker_capable: bool
    admission: dict


def docker_capable(slot) -> bool:
    return slot.condition in {"A3", "B3"}


def dataset_buffer_mib(dataset) -> int:
    development = sum(record.n_samples for split in ("train", "validation") for record in dataset.recordings(split))
    test = sum(record.n_samples for record in dataset.recordings("test"))
    # Budget for per-slot dataset objects, native conversion, Docker serialization and prediction rows.
    return math.ceil((384 * development + 256 * test) / MIB)


def host_requirements(count, containers, dataset_mib):
    """Estimate additional host usage above the already-resident coordinator and VM."""
    # The observed controller peaks already include the frozen dataset and synthetic export buffers.
    extra_dataset = max(0, dataset_mib - MEASURED_DATASET_ALLOWANCE_MIB)
    native = count - containers
    physical = HOST_PHYSICAL_HEADROOM_MIB + COORDINATOR_GROWTH_MIB
    commit = HOST_COMMIT_HEADROOM_MIB + COORDINATOR_GROWTH_MIB
    physical += count * (SLOT_CONTROLLER_PHYSICAL_MIB + extra_dataset)
    commit += count * (SLOT_CONTROLLER_COMMIT_MIB + extra_dataset)
    physical += native * NATIVE_WORKER_PHYSICAL_MIB + containers * DOCKER_WORKER_PHYSICAL_MIB
    commit += native * NATIVE_WORKER_COMMIT_MIB + containers * DOCKER_WORKER_COMMIT_MIB
    if containers:
        # Docker workload memory is counted above; these amounts cover VM overhead only.
        physical += DOCKER_HOST_PHYSICAL_GROWTH_MIB
        commit += DOCKER_HOST_COMMIT_GROWTH_MIB
    return physical, commit


def resource_policy(dataset) -> dict:
    from .memory_pressure import memory_pressure_policy

    return {
        "slot_compute_mib": SLOT_COMPUTE_MIB, "slot_compute_cpus": 1, "slot_compute_pids": 128,
        "slot_controller_physical_mib": SLOT_CONTROLLER_PHYSICAL_MIB,
        "slot_controller_commit_mib": SLOT_CONTROLLER_COMMIT_MIB,
        "native_worker_physical_reserve_mib": NATIVE_WORKER_PHYSICAL_MIB,
        "native_worker_commit_reserve_mib": NATIVE_WORKER_COMMIT_MIB,
        "docker_worker_physical_reserve_mib": DOCKER_WORKER_PHYSICAL_MIB,
        "docker_worker_commit_reserve_mib": DOCKER_WORKER_COMMIT_MIB,
        "slot_dataset_mib": dataset_buffer_mib(dataset), "included_dataset_mib": MEASURED_DATASET_ALLOWANCE_MIB,
        "coordinator_growth_mib": COORDINATOR_GROWTH_MIB, "host_physical_headroom_mib": HOST_PHYSICAL_HEADROOM_MIB,
        "host_commit_headroom_mib": HOST_COMMIT_HEADROOM_MIB,
        "docker_host_physical_growth_mib": DOCKER_HOST_PHYSICAL_GROWTH_MIB,
        "docker_host_commit_growth_mib": DOCKER_HOST_COMMIT_GROWTH_MIB,
        "docker_guest_headroom_mib": DOCKER_GUEST_HEADROOM_MIB, "docker_guest_requires_memavailable": True,
        "docker_guest_four_way_min_available_mib": DOCKER_GUEST_FOUR_WAY_MIN_AVAILABLE_MIB,
        "max_docker_slots_per_wave": 2,
        "max_slot_seconds": 3600, "require_available_ram_and_commit": True,
        "native_affinity": "distinct physical cores of one efficiency class with a spare for concurrency above one",
        "live_memory_pressure": memory_pressure_policy(),
    }


def host_memory() -> tuple[int, int]:
    _require_windows()

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (key, ctypes.c_uint64) for key in (
                "total_physical", "available_physical", "total_page_file", "available_commit",
                "total_virtual", "available_virtual", "available_extended_virtual",
            )
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    query = _kernel().GlobalMemoryStatusEx
    query.argtypes = (ctypes.POINTER(MemoryStatus),)
    if not query(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return status.available_physical // MIB, status.available_commit // MIB


def native_cores() -> list[NativeCore]:
    _require_windows()
    kernel = _kernel()
    kernel.GetActiveProcessorGroupCount.argtypes = ()
    kernel.GetActiveProcessorGroupCount.restype = wintypes.WORD
    if kernel.GetActiveProcessorGroupCount() != 1:
        raise ResourceBlocked("Parallel native affinity requires a single verified Windows processor group")
    allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(allowed), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())

    query = kernel.GetLogicalProcessorInformationEx
    query.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD))
    size = wintypes.DWORD()
    query(0, None, ctypes.byref(size))  # RelationProcessorCore
    if not size.value:
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_string_buffer(size.value)
    if not query(0, buffer, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())

    cores = []
    offset = 0
    while offset < size.value:
        relation, length = struct.unpack_from("<II", buffer, offset)
        if relation != 0 or length < 48 or offset + length > size.value:
            raise ResourceBlocked("Windows returned an unsupported processor core topology")
        # A 64-bit SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX core contains a 24-byte
        # PROCESSOR_RELATIONSHIP prefix followed by one 16-byte GROUP_AFFINITY.
        efficiency = buffer[offset + 9][0]
        group_count = struct.unpack_from("<H", buffer, offset + 30)[0]
        mask, group = struct.unpack_from("<QH", buffer, offset + 32)
        if group_count != 1 or group != 0:
            raise ResourceBlocked("Windows returned an unsupported processor group topology")
        if mask & allowed.value:
            cores.append(NativeCore(mask & allowed.value, efficiency))
        offset += length
    return sorted(cores, key=lambda core: core.logical_mask & -core.logical_mask)


def docker_capacity(endpoint: str) -> tuple[int, int, bool]:
    result = docker_query(endpoint, ["info", "--format", "{{.MemTotal}} {{.NCPU}}"]).split()
    if len(result) != 2 or not all(value.isdecimal() for value in result):
        raise ResourceBlocked("Docker did not report auditable guest memory and CPU capacity")
    running = docker_query(endpoint, ["ps", "--quiet"])
    return int(result[0]) // MIB, int(result[1]), bool(running)


def docker_guest_available_mib(endpoint: str) -> int:
    """Read the WSL guest memory for the frozen Docker Desktop Linux engine."""
    if endpoint.casefold() != DOCKER_DESKTOP_ENDPOINT.casefold():
        raise ResourceBlocked("Cannot verify guest MemAvailable for a non-Docker-Desktop Linux endpoint")
    try:
        result = subprocess.run(
            ["wsl.exe", "--distribution", "docker-desktop", "--exec", "cat", "/proc/meminfo"],
            capture_output=True, encoding="utf-8-sig", timeout=15, check=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise ResourceBlocked("Could not read MemAvailable from the Docker Desktop WSL guest") from None
    fields = [line.split() for line in result.stdout.splitlines() if line.startswith("MemAvailable:")]
    if (len(fields) != 1 or len(fields[0]) != 3
            or not fields[0][1].isascii() or not fields[0][1].isdecimal() or fields[0][2] != "kB"):
        raise ResourceBlocked("Docker Desktop WSL guest did not report a valid MemAvailable value")
    return int(fields[0][1]) // 1024


class ResourceAdmission:
    def __init__(self, dataset, worker_identity: dict, *, concurrency: int | None = None):
        if (worker_identity.get("cpus"), worker_identity.get("memory_mb")) != (1, SLOT_COMPUTE_MIB):
            raise ValueError("Parallel formal slots require the frozen one-CPU and 4 GiB compute ceiling")
        if concurrency is not None and concurrency not in (1, 2, 4):
            raise ValueError("Choose a verified cohort width of 1, 2, or 4")
        self.endpoint = worker_identity["endpoint"]
        self.dataset_mib = dataset_buffer_mib(dataset)
        self.concurrency = concurrency

    def admit(self, cohort) -> list[SlotResources]:
        """Admit a full cohort before any of its workers are launched."""
        count = len(cohort)
        width = self.concurrency if self.concurrency is not None else count
        containers = sum(docker_capable(slot) for slot in cohort)
        if not 1 <= count <= width <= 4 or containers > 2:
            raise ValueError("A resource cohort requires at most four slots and two Docker-capable slots")
        required_physical, required_commit = host_requirements(count, containers, self.dataset_mib)

        cores = native_cores()
        grouped = defaultdict(list)
        for core in cores:
            grouped[core.efficiency_class].append(core.logical_mask & -core.logical_mask)
        comparable = [efficiency for efficiency, masks in grouped.items() if len(masks) >= width]
        if not comparable or (width > 1 and len(cores) <= width):
            raise ResourceBlocked("Need comparable distinct native cores and one spare physical core for a multi-slot cohort")
        serial_class = cores[0].efficiency_class
        efficiency = serial_class if serial_class in comparable else max(comparable)

        evidence = {
            "host_required_physical_mib": required_physical,
            "host_required_commit_mib": required_commit,
            "coordinator_growth_mib": COORDINATOR_GROWTH_MIB,
            "per_slot_controller_physical_mib": SLOT_CONTROLLER_PHYSICAL_MIB,
            "per_slot_controller_commit_mib": SLOT_CONTROLLER_COMMIT_MIB,
            "per_slot_extra_dataset_mib": max(0, self.dataset_mib - MEASURED_DATASET_ALLOWANCE_MIB),
            "native_worker_physical_reserve_mib": NATIVE_WORKER_PHYSICAL_MIB,
            "native_worker_commit_reserve_mib": NATIVE_WORKER_COMMIT_MIB,
            "docker_worker_physical_reserve_mib": DOCKER_WORKER_PHYSICAL_MIB,
            "docker_worker_commit_reserve_mib": DOCKER_WORKER_COMMIT_MIB,
            "host_physical_headroom_mib": HOST_PHYSICAL_HEADROOM_MIB,
            "host_commit_headroom_mib": HOST_COMMIT_HEADROOM_MIB,
            "slot_compute_mib": SLOT_COMPUTE_MIB,
            "native_efficiency_class": efficiency,
            "serial_native_efficiency_class": serial_class,
            "host_physical_cores_available": len(cores),
        }
        if containers:
            guest_memory, guest_cpus, foreign_active = docker_capacity(self.endpoint)
            guest_required = DOCKER_GUEST_HEADROOM_MIB + SLOT_COMPUTE_MIB * containers
            guest_available_required = DOCKER_GUEST_FOUR_WAY_MIN_AVAILABLE_MIB if width == 4 else guest_required
            if foreign_active or guest_memory < guest_required or guest_cpus < containers:
                raise ResourceBlocked(
                    f"Cohort needs an idle Docker engine with {guest_required} MiB and {containers} vCPUs. "
                    f"Observed {guest_memory} MiB, {guest_cpus} vCPUs, active containers={foreign_active}"
                )
            guest_available = docker_guest_available_mib(self.endpoint)
            if guest_available < guest_available_required:
                raise ResourceBlocked(
                    f"Cohort needs {guest_available_required} MiB of available Docker guest memory. "
                    f"Observed {guest_available} MiB MemAvailable out of {guest_memory} MiB total"
                )
            evidence.update(docker_guest_required_mib=guest_required, docker_guest_reported_mib=guest_memory,
                            docker_guest_required_available_mib=guest_available_required,
                            docker_guest_available_mib=guest_available,
                            docker_guest_reported_vcpus=guest_cpus,
                            docker_host_physical_growth_mib=DOCKER_HOST_PHYSICAL_GROWTH_MIB,
                            docker_host_commit_growth_mib=DOCKER_HOST_COMMIT_GROWTH_MIB)
        # Read host headroom after the slower topology and Docker/WSL probes.
        physical, commit = host_memory()
        if physical < required_physical or commit < required_commit:
            raise ResourceBlocked(
                f"Cohort needs {required_physical} MiB of available Windows RAM and {required_commit} MiB commit. "
                f"Observed {physical} MiB RAM and {commit} MiB commit"
            )
        evidence.update(host_available_physical_mib=physical, host_available_commit_mib=commit)
        return [SlotResources(slot.run_id, mask, docker_capable(slot), evidence.copy())
                for slot, mask in zip(cohort, grouped[efficiency][:count], strict=True)]


class SlotProcess:
    def __init__(self, stack, kernel, job, process):
        self._stack, self._kernel, self._job, self._process = stack, kernel, job, process

    def poll(self) -> int | None:
        status = self._kernel.WaitForSingleObject(self._process, 0)
        if status == 258:  # WAIT_TIMEOUT
            return None
        code = wintypes.DWORD()
        if status != 0 or not self._kernel.GetExitCodeProcess(self._process, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value

    def stop(self) -> None:
        _drain_job(self._kernel, self._job)
        if self._kernel.WaitForSingleObject(self._process, 10_000) != 0:
            raise RuntimeError("The slot controller did not release its process ownership")

    def close(self) -> None:
        if self._process is not None:
            try:
                self.stop()
            finally:
                self._stack.close()
                self._process = None


def launch_slot_process(args, *, cwd: Path, env: dict, owner_dir: Path) -> SlotProcess:
    """Launch with the coordinator's kill-on-close job in the atomic process attribute list."""
    _require_windows()
    with ExitStack() as stack:
        stack.enter_context(exclusive_directory(owner_dir))
        kernel, job = stack.enter_context(_owned_job(None, owner_dir, controller=True))
        with open(os.devnull, "rb") as source, (owner_dir / "worker.log").open("xb") as log:
            process = _start_job_process(kernel, job, args, cwd, env, source, log)
        stack.callback(kernel.CloseHandle, process)
        return SlotProcess(stack.pop_all(), kernel, job, process)


def recover_slot_process(owner_dir: Path) -> None:
    """Wait for the previous slot job to be gone before reconciling its evidence."""
    _require_windows()
    with exclusive_directory(owner_dir), _owned_job(None, owner_dir):
        pass
