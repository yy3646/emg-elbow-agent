"""Apply the shared formal compute ceiling to the trusted Windows Task 1 subprocess."""

import ctypes
import hashlib
import math
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import asdict, dataclass
from pathlib import Path

from .evidence import exclusive_directory

NATIVE_LEASE = Path(__file__).resolve().parents[1] / "experiment-runs" / ".task1-native"
NATIVE_LIFETIME = "controller_owned_job_with_native_lease"


@dataclass(frozen=True)
class ComputeLimits:
    timeout_seconds: float
    cpus: float
    memory_mb: int
    pids: int

    def __post_init__(self):
        if (type(self.timeout_seconds) not in (int, float) or not math.isfinite(self.timeout_seconds)
                or self.timeout_seconds <= 0 or type(self.cpus) not in (int, float) or self.cpus != 1
                or type(self.memory_mb) is not int or self.memory_mb <= 0
                or type(self.pids) is not int or self.pids <= 0):
            raise ValueError("The shared Task 1 ceiling requires one CPU and positive time, memory, and process limits")

    @classmethod
    def from_worker(cls, worker):
        return cls(worker.timeout_seconds, worker.cpus, worker.memory_mb, worker.pids)

    def deadline(self, available: float) -> float:
        if not math.isfinite(available) or available <= 0:
            raise TimeoutError("Task 1 time allowance exhausted")
        return time.monotonic() + min(available, self.timeout_seconds)

    def identity(self) -> dict:
        return {"backend": "windows_job", **asdict(self), "cpu_threads": 1,
                "process_lifetime": NATIVE_LIFETIME}

    def enforce(self) -> None:
        # Legacy staging created before the controller-owned launch kept its own job.
        _require_windows()
        _apply_windows_job(self.memory_mb, self.pids)

    def run(self, args, *, cwd: Path, env: dict, timeout_s: float, lease: Path,
            affinity_mask: int | None = None, staging_root: Path | None = None) -> None:
        """Only start work inside the controller-owned Windows job."""
        _require_windows()
        deadline = self.deadline(timeout_s)
        with exclusive_directory(lease), _owned_job(self, lease, affinity_mask=affinity_mask) as (kernel, job):
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(args, timeout_s)
            with tempfile.TemporaryFile(dir=staging_root) as output, open(os.devnull, "rb") as input_stream:
                process = _start_job_process(kernel, job, args, cwd, env, input_stream, output)
                try:
                    code = _wait_process(kernel, process, args, timeout_s, deadline)
                finally:
                    kernel.CloseHandle(process)
                    _drain_job(kernel, job)
                if code:
                    output.seek(0)
                    stderr = output.read().decode("utf-8", errors="replace")
                    raise subprocess.CalledProcessError(code, args, stderr=stderr)


def ensure_native_idle():
    """Under the scheduler lock, verify the native tree is drained before dispatch."""
    _require_windows()
    with exclusive_directory(NATIVE_LEASE), _owned_job(None, NATIVE_LEASE):
        pass


def _require_windows():
    if os.name != "nt" or sys.maxsize <= 2**32:
        raise RuntimeError("The frozen Task 1 resource backend requires 64-bit Windows")


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JobAccounting(ctypes.Structure):
    _fields_ = [
        ("Times", ctypes.c_int64 * 4), ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD), ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class _StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE),
    ]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("StartupInfo", _StartupInfo), ("AttributeList", ctypes.c_void_p)]


class _ProcessInfo(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]


def _kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    word_pointer = ctypes.POINTER(ctypes.c_size_t)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, word_pointer, word_pointer)
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                 ctypes.c_void_p)
    kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.IsProcessInJob.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL))
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel.InitializeProcThreadAttributeList.argtypes = (ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, word_pointer)
    kernel.UpdateProcThreadAttribute.argtypes = (ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
                                                ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p)
    kernel.DeleteProcThreadAttributeList.argtypes = (ctypes.c_void_p,)
    kernel.DeleteProcThreadAttributeList.restype = None
    kernel.CreateProcessW.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
                                      wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
                                      ctypes.POINTER(_StartupInfoEx), ctypes.POINTER(_ProcessInfo))
    return kernel


def _configure_job(kernel, job, memory_mb, processes, affinity_mask=None):
    process = kernel.GetCurrentProcess()
    allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(process, ctypes.byref(allowed), ctypes.byref(system)) or not allowed.value:
        raise ctypes.WinError(ctypes.get_last_error())
    if affinity_mask is not None and (type(affinity_mask) is not int or affinity_mask <= 0
                                      or affinity_mask.bit_count() != 1 or not allowed.value & affinity_mask):
        raise ValueError("Native slot affinity must select one CPU available to its worker")
    limits = _ExtendedLimits()
    # ACTIVE_PROCESS | AFFINITY | JOB_MEMORY | KILL_ON_JOB_CLOSE
    limits.BasicLimitInformation.LimitFlags = 0x0008 | 0x0010 | 0x0200 | 0x2000
    limits.BasicLimitInformation.ActiveProcessLimit = processes
    limits.BasicLimitInformation.Affinity = affinity_mask or (allowed.value & -allowed.value)
    limits.JobMemoryLimit = memory_mb * 1024 * 1024
    # JobObjectExtendedLimitInformation = 9.
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError(ctypes.get_last_error())


def _apply_windows_job(memory_mb: int, processes: int) -> None:
    kernel = _kernel()
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        _configure_job(kernel, job, memory_mb, processes)
        if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
    except BaseException:
        kernel.CloseHandle(job)
        raise
    # Legacy self-owned job: retain the non-inheritable handle until that process exits.


def _active_processes(kernel, job):
    snapshot = _JobAccounting()
    if not kernel.QueryInformationJobObject(job, 1, ctypes.byref(snapshot), ctypes.sizeof(snapshot), None):
        raise ctypes.WinError(ctypes.get_last_error())
    return snapshot.ActiveProcesses


def _job_process_ids(kernel, job, count):
    capacity = max(8, 2 * count)
    while True:
        class ProcessIds(ctypes.Structure):
            _fields_ = [("Assigned", wintypes.DWORD), ("Count", wintypes.DWORD), ("Ids", ctypes.c_size_t * capacity)]

        processes = ProcessIds()
        if kernel.QueryInformationJobObject(job, 3, ctypes.byref(processes), ctypes.sizeof(processes), None):
            return processes.Ids[:processes.Count]
        error = ctypes.get_last_error()
        if error != 234:  # ERROR_MORE_DATA
            raise ctypes.WinError(error)
        capacity = max(2 * capacity, processes.Assigned)


def _drain_job(kernel, job):
    count = _active_processes(kernel, job)
    if not count:
        return
    # Windows can decrement ActiveProcesses before the corresponding handles signal exit.
    # Keep handles to the actual members of this job and await them as well as the count.
    handles = []
    try:
        for pid in _job_process_ids(kernel, job, count):
            handle = kernel.OpenProcess(0x00101000, False, pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                error = ctypes.get_last_error()
                if error == 87:  # ERROR_INVALID_PARAMETER: the process already exited.
                    continue
                raise ctypes.WinError(error)
            in_job = wintypes.BOOL()
            handles.append(handle)
            if not kernel.IsProcessInJob(handle, job, ctypes.byref(in_job)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not in_job.value:
                kernel.CloseHandle(handles.pop())
        if not kernel.TerminateJobObject(job, 1):
            raise ctypes.WinError(ctypes.get_last_error())
        deadline = time.monotonic() + 10
        for handle in handles:
            milliseconds = max(0, math.ceil((deadline - time.monotonic()) * 1000))
            if kernel.WaitForSingleObject(handle, milliseconds) != 0:
                raise RuntimeError("Previous Task 1 process did not terminate")
        while _active_processes(kernel, job):
            if time.monotonic() >= deadline:
                raise RuntimeError("Previous Task 1 process tree did not terminate")
            time.sleep(0.025)
    finally:
        for handle in handles:
            kernel.CloseHandle(handle)


@contextmanager
def _owned_job(limits, lease, *, affinity_mask=None, controller=False):
    key = hashlib.sha256(os.path.normcase(str(lease.resolve())).encode()).hexdigest()
    name = f"Global\\EMG-native-{key}"
    kernel = _kernel()
    deadline = time.monotonic() + 10
    while True:
        ctypes.set_last_error(0)
        job = kernel.CreateJobObjectW(None, name)
        result = ctypes.get_last_error()
        if not job:
            raise ctypes.WinError(result)
        if result != 183:  # ERROR_ALREADY_EXISTS
            break
        try:
            # The lease is held. A surviving job can only belong to an interrupted owner.
            _drain_job(kernel, job)
        finally:
            kernel.CloseHandle(job)
        if time.monotonic() >= deadline:
            raise RuntimeError("Previous Task 1 job did not release its ownership")
        time.sleep(0.025)
    try:
        if limits is not None:
            _configure_job(kernel, job, limits.memory_mb, limits.pids, affinity_mask)
        elif controller:
            info = _ExtendedLimits()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
        yield kernel, job
    finally:
        try:
            _drain_job(kernel, job)
        finally:
            kernel.CloseHandle(job)


def _start_job_process(kernel, job, args, cwd, env, input_stream, output):
    import msvcrt

    std_in, std_out = (msvcrt.get_osfhandle(stream.fileno()) for stream in (input_stream, output))
    inherited = (wintypes.HANDLE * 2)(std_in, std_out)
    jobs = (wintypes.HANDLE * 1)(job)
    size = ctypes.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
    attributes = ctypes.create_string_buffer(size.value)
    if not kernel.InitializeProcThreadAttributeList(attributes, 2, 0, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # PROC_THREAD_ATTRIBUTE_HANDLE_LIST and PROC_THREAD_ATTRIBUTE_JOB_LIST.
        for key, value in ((0x00020002, inherited), (0x0002000D, jobs)):
            if not kernel.UpdateProcThreadAttribute(attributes, 0, key, value, ctypes.sizeof(value), None, None):
                raise ctypes.WinError(ctypes.get_last_error())
        startup = _StartupInfoEx()
        startup.StartupInfo.cb = ctypes.sizeof(startup)
        startup.StartupInfo.dwFlags = 0x0100  # STARTF_USESTDHANDLES
        startup.StartupInfo.hStdInput = std_in
        startup.StartupInfo.hStdOutput = startup.StartupInfo.hStdError = std_out
        startup.AttributeList = ctypes.addressof(attributes)
        info = _ProcessInfo()
        command = ctypes.create_unicode_buffer(subprocess.list2cmdline(args))
        environment = ctypes.create_unicode_buffer("\0".join(f"{key}={env[key]}" for key in sorted(env, key=str.upper)) + "\0\0")
        # CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT
        try:
            for handle in inherited:
                os.set_handle_inheritable(handle, True)
            if not kernel.CreateProcessW(args[0], command, None, None, True, 0x08080400, environment, str(cwd),
                                         ctypes.byref(startup), ctypes.byref(info)):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            for handle in inherited:
                os.set_handle_inheritable(handle, False)
    finally:
        kernel.DeleteProcThreadAttributeList(attributes)
    kernel.CloseHandle(info.hThread)
    return info.hProcess


def _wait_process(kernel, process, args, timeout_s, deadline):
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(args, timeout_s)
        status = kernel.WaitForSingleObject(process, min(100, math.ceil(remaining * 1000)))
        if status == 0:  # WAIT_OBJECT_0
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(process, ctypes.byref(code)):
                raise ctypes.WinError(ctypes.get_last_error())
            return code.value
        if status != 258:  # WAIT_TIMEOUT
            raise ctypes.WinError(ctypes.get_last_error())
