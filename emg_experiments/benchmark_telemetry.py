"""Read-only Windows and owned-container telemetry for offline benchmarks."""

import ctypes
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from ctypes import wintypes

from .compute import _active_processes, _job_process_ids, _kernel, _require_windows
from .worker import SLOT_OWNER_LABEL, docker_query

MIB = 1024 ** 2
PERFORMANCE_COUNTERS = {
    "page_reads_per_s": r"\Memory\Page Reads/sec",
    "page_writes_per_s": r"\Memory\Page Writes/sec",
    "pages_in_per_s": r"\Memory\Pages Input/sec",
    "pages_out_per_s": r"\Memory\Pages Output/sec",
    "paging_file_used_pct": r"\Paging File(_Total)\% Usage",
    "processor_queue_length": r"\System\Processor Queue Length",
    "wsl_vm_private_working_set_mib": r"\Process(vmmemWSL)\Working Set - Private",
    "wsl_vm_private_commit_mib": r"\Process(vmmemWSL)\Private Bytes",
}


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD)] + [
        (key, ctypes.c_size_t) for key in (
            "commit_total", "commit_limit", "commit_peak", "physical_total", "physical_available",
            "system_cache", "kernel_total", "kernel_paged", "kernel_nonpaged", "page_size",
        )
    ] + [(key, wintypes.DWORD) for key in ("handle_count", "process_count", "thread_count")]


class _ProcessMemory(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
        (key, ctypes.c_size_t) for key in (
            "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
            "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile", "private_commit",
        )
    ]


class _ProcessMemoryEx2(_ProcessMemory):
    _fields_ = [("private_working_set", ctypes.c_size_t), ("shared_commit", ctypes.c_uint64)]


class _PdhValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]


def _filetime(value):
    return (value.dwHighDateTime << 32) | value.dwLowDateTime


def _mib(value):
    return round(value / MIB, 2)


def process_tree(child, role):
    """Return the owned controller PID and separate labels for current descendants."""
    if child._process is None:
        return {}
    kernel = child._kernel
    kernel.GetProcessId.argtypes = (wintypes.HANDLE,)
    kernel.GetProcessId.restype = wintypes.DWORD
    leader = kernel.GetProcessId(child._process)
    if not leader:
        raise ctypes.WinError(ctypes.get_last_error())
    pids = _job_process_ids(kernel, child._job, _active_processes(kernel, child._job))
    return {f"{role}/controller": leader,
            **{f"{role}/descendant/{pid}": pid for pid in pids if pid != leader}}


class WindowsSampler:
    """Sample host counters and distinct PIDs from explicit Windows job leases."""

    def __init__(self):
        _require_windows()
        self._query = wintypes.HANDLE()
        self._counters = {}
        self._last_system = None
        self._last_processes = {}
        self._kernel = _kernel()
        filetime = ctypes.POINTER(wintypes.FILETIME)
        self._kernel.GetSystemTimes.argtypes = (filetime, filetime, filetime)
        self._kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, filetime, filetime, filetime, filetime)
        self._kernel.OpenJobObjectW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
        self._kernel.OpenJobObjectW.restype = wintypes.HANDLE
        self._psapi = ctypes.WinDLL("psapi", use_last_error=True)
        self._psapi.GetPerformanceInfo.argtypes = (ctypes.POINTER(_PerformanceInfo), wintypes.DWORD)
        self._psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
        self._pdh = ctypes.WinDLL("pdh")
        handle = ctypes.POINTER(wintypes.HANDLE)
        self._pdh.PdhOpenQueryW.argtypes = (wintypes.LPCWSTR, ctypes.c_size_t, handle)
        self._pdh.PdhAddEnglishCounterW.argtypes = (wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t, handle)
        self._pdh.PdhCollectQueryData.argtypes = (wintypes.HANDLE,)
        self._pdh.PdhGetFormattedCounterValue.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p,
                                                         ctypes.POINTER(_PdhValue))
        self._pdh.PdhCloseQuery.argtypes = (wintypes.HANDLE,)
        if self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) == 0:
            for name, path in PERFORMANCE_COUNTERS.items():
                counter = wintypes.HANDLE()
                if self._pdh.PdhAddEnglishCounterW(self._query, path, 0, ctypes.byref(counter)) == 0:
                    self._counters[name] = counter

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self._query:
            self._pdh.PdhCloseQuery(self._query)
            self._query = wintypes.HANDLE()

    def _system_memory(self):
        info = _PerformanceInfo()
        info.size = ctypes.sizeof(info)
        if not self._psapi.GetPerformanceInfo(ctypes.byref(info), info.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return {
            "physical_total_mib": _mib(info.physical_total * info.page_size),
            "physical_available_mib": _mib(info.physical_available * info.page_size),
            "physical_used_mib": _mib((info.physical_total - info.physical_available) * info.page_size),
            "commit_total_mib": _mib(info.commit_total * info.page_size),
            "commit_limit_mib": _mib(info.commit_limit * info.page_size),
            "commit_available_mib": _mib((info.commit_limit - info.commit_total) * info.page_size),
            "commit_peak_since_boot_mib": _mib(info.commit_peak * info.page_size),
        }

    def _system_cpu(self):
        idle, kernel, user = (wintypes.FILETIME() for _ in range(3))
        if not self._kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise ctypes.WinError(ctypes.get_last_error())
        before, self._last_system = self._last_system, (_filetime(idle), _filetime(kernel) + _filetime(user))
        if before is None:
            return None
        idle_interval = self._last_system[0] - before[0]
        total_interval = self._last_system[1] - before[1]
        return round(100 * max(0, total_interval - idle_interval) / total_interval, 2) if total_interval > 0 else None

    def _performance_counters(self):
        result = dict.fromkeys(PERFORMANCE_COUNTERS)
        if not self._query or self._pdh.PdhCollectQueryData(self._query) != 0:
            return result
        for key, counter in self._counters.items():
            value = _PdhValue()
            if (self._pdh.PdhGetFormattedCounterValue(counter, 0x200, None, ctypes.byref(value)) == 0
                    and value.status in (0, 1) and math.isfinite(value.value)):
                result[key] = _mib(value.value) if key.startswith("wsl_vm_") else round(value.value, 3)
        return result

    def _job_pids(self, lease):
        key = hashlib.sha256(os.path.normcase(str(lease.resolve())).encode()).hexdigest()
        job = self._kernel.OpenJobObjectW(0x0004, False, f"Global\\EMG-native-{key}")
        if not job:
            error = ctypes.get_last_error()
            if error in (2, 6):  # The job can disappear between phases or samples.
                return []
            raise ctypes.WinError(error)
        try:
            return _job_process_ids(self._kernel, job, _active_processes(self._kernel, job))
        finally:
            self._kernel.CloseHandle(job)

    def _process(self, pid, stamp, observed):
        process = self._kernel.OpenProcess(0x1000, False, pid)
        if not process:
            return {"error": ctypes.get_last_error()}
        try:
            detail = _ProcessMemoryEx2()
            detail.size = ctypes.sizeof(detail)
            if not self._psapi.GetProcessMemoryInfo(process, ctypes.byref(detail), detail.size):
                detail = _ProcessMemory()
                detail.size = ctypes.sizeof(detail)
                if not self._psapi.GetProcessMemoryInfo(process, ctypes.byref(detail), detail.size):
                    return {"error": ctypes.get_last_error()}
            result = {
                "working_set_mib": _mib(detail.working_set),
                "private_commit_mib": _mib(detail.private_commit),
                "peak_working_set_mib": _mib(detail.peak_working_set),
                "peak_private_commit_mib": _mib(detail.peak_pagefile),
                "page_faults_since_process_start": detail.page_faults,
                "private_working_set_mib": _mib(detail.private_working_set) if isinstance(detail, _ProcessMemoryEx2) else None,
                "cpu_pct_of_one_core": None,
            }
            creation, exit_time, kernel, user = (wintypes.FILETIME() for _ in range(4))
            if self._kernel.GetProcessTimes(process, ctypes.byref(creation), ctypes.byref(exit_time),
                                            ctypes.byref(kernel), ctypes.byref(user)):
                cpu = (_filetime(kernel) + _filetime(user)) / 10_000_000
                identity = (pid, _filetime(creation))
                before = self._last_processes.get(identity)
                if before is not None and stamp > before[0]:
                    result["cpu_pct_of_one_core"] = round(100 * (cpu - before[1]) / (stamp - before[0]), 2)
                result["cpu_s_since_process_start"] = cpu
                observed[identity] = (stamp, cpu)
            return result
        finally:
            self._kernel.CloseHandle(process)

    def sample(self, processes=None, jobs=None):
        stamp = time.monotonic()
        tagged = defaultdict(list)
        job_errors = {}
        observed = {}
        for label, pid in (processes or {}).items():
            tagged[pid].append(label)
        for label, lease in (jobs or {}).items():
            try:
                for pid in self._job_pids(lease):
                    tagged[pid].append(label)
            except OSError as error:
                job_errors[label] = error.winerror
        samples = [{"pid": pid, "roles": roles, **self._process(pid, stamp, observed)} for pid, roles in tagged.items()]
        self._last_processes = observed
        return {"monotonic_s": stamp, **self._system_memory(), "cpu_pct": self._system_cpu(),
                **self._performance_counters(), "processes": samples, "job_errors": job_errors}


def _docker_mib(raw):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(B|kB|MB|GB|TB|KiB|MiB|GiB|TiB)", raw.strip())
    if match is None:
        return None
    value, unit = match.groups()
    return _mib(float(value) * {"B": 1, "kB": 1000, "MB": 1000 ** 2, "GB": 1000 ** 3, "TB": 1000 ** 4,
                                "KiB": 1024, "MiB": MIB, "GiB": 1024 ** 3, "TiB": 1024 ** 4}[unit])


def sample_docker(endpoint, owners):
    """Return Docker CLI cache-adjusted memory readings for running benchmark containers."""
    listing = docker_query(endpoint, ["ps", "--no-trunc", "--filter", f"label={SLOT_OWNER_LABEL}",
                                     "--format", f'{{{{.ID}}}} {{{{.Label "{SLOT_OWNER_LABEL}"}}}}'], timeout=5)
    containers = {key: owner for line in listing.splitlines() for key, _, owner in [line.partition(" ")]
                  if owner in owners and re.fullmatch(r"[a-f0-9]{64}", key)}
    if not containers:
        return []
    readings = []
    for line in docker_query(endpoint, ["stats", "--no-stream", "--no-trunc", "--format", "{{json .}}", *containers],
                             timeout=5).splitlines():
        item = json.loads(line)
        owner = containers.get(item.get("ID"))
        if owner is None:
            continue
        used, _, limit = item["MemUsage"].partition("/")
        cpu = item["CPUPerc"].removesuffix("%")
        readings.append({"owner": owner, "container_id": item["ID"], "used_mib": _docker_mib(used),
                         "limit_mib": _docker_mib(limit), "cpu_pct": float(cpu) if cpu not in ("", "--") else None})
    return readings
