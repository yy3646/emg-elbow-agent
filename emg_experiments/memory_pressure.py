"""Read-only host memory guard for the formal coordinator."""

import math
import time

from .benchmark_telemetry import WindowsSampler

SAMPLE_SECONDS = 5
PRESSURE_SAMPLES = 5
PHYSICAL_FLOOR_MIB = 4096
COMMIT_FLOOR_MIB = 6144
LOW_PHYSICAL_MIB = 6144
LOW_COMMIT_MIB = 8192
PAGES_PER_SECOND = 256
PAGEFILE_GROWTH_PCT = 0.01

REQUIRED_COUNTERS = (
    "physical_available_mib", "commit_available_mib", "pages_in_per_s", "pages_out_per_s",
)


def memory_pressure_policy():
    return {
        "sample_s": SAMPLE_SECONDS,
        "pressure_samples": PRESSURE_SAMPLES,
        "physical_floor_mib": PHYSICAL_FLOOR_MIB,
        "commit_floor_mib": COMMIT_FLOOR_MIB,
        "low_physical_mib": LOW_PHYSICAL_MIB,
        "low_commit_mib": LOW_COMMIT_MIB,
        "pages_per_s": PAGES_PER_SECOND,
        "pagefile_growth_percentage_points": PAGEFILE_GROWTH_PCT,
    }


def _nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class LiveMemoryPressure:
    """Latch a pause until a fresh coordinator can verify safe admission."""

    def __init__(self):
        self.observation = None
        self._pause = None
        self._sampler = None
        self._ready_at = None
        self._attempted_at = None
        self._evaluated_at = None
        self._pagefile = None
        self._consecutive = 0

    def __enter__(self):
        try:
            self._sampler = WindowsSampler()
            self._sampler.__enter__()
            self._sampler.sample()
            # PDH rate counters need a second reading over a measurable interval.
            self._ready_at = time.monotonic() + 1
        except Exception as error:
            self._unavailable(error)
        return self

    def __exit__(self, *exc):
        if self._sampler is not None:
            self._sampler.__exit__(*exc)
            self._sampler = None

    def _record(self, sample, reason=None, **details):
        self.observation = {
            "status": "paused" if reason or self._pause else "monitoring",
            "sample": sample,
            "policy": memory_pressure_policy(),
            "consecutive_pressure_samples": self._consecutive,
            **details,
        }
        if self._pause is not None:
            self.observation["reason"] = self._pause["reason"]
        elif reason:
            self.observation["reason"] = reason
            self._pause = self.observation
        return self._pause

    def _unavailable(self, error):
        return self._record(None, "Live memory monitoring is unavailable.",
                            telemetry_status="unavailable", error_type=type(error).__name__, error=str(error))

    def check(self, *, force=False):
        if self._sampler is None or self._ready_at is None:
            if self._pause is not None:
                return self._pause
            return self._unavailable(RuntimeError("The coordinator did not initialize the memory sampler."))

        now_s = time.monotonic()
        if now_s < self._ready_at:
            time.sleep(self._ready_at - now_s)
            now_s = time.monotonic()
        if not force and self._attempted_at is not None and now_s - self._attempted_at < SAMPLE_SECONDS:
            return self._pause
        self._attempted_at = now_s
        elapsed = None if self._evaluated_at is None else now_s - self._evaluated_at
        on_interval = elapsed is None or elapsed >= SAMPLE_SECONDS

        try:
            counters = self._sampler.sample()
            missing = [name for name in REQUIRED_COUNTERS if not _nonnegative(counters.get(name))]
            if missing:
                raise ValueError("Invalid or missing counters: " + ", ".join(missing))
            physical, commit, reads, writes = (counters[name] for name in REQUIRED_COUNTERS)
            pagefile = counters.get("paging_file_used_pct")
            if not _nonnegative(pagefile):
                pagefile = None
        except Exception as error:
            return self._unavailable(error)

        sample = {name: counters[name] for name in REQUIRED_COUNTERS}
        sample["paging_file_used_pct"] = pagefile
        if physical < PHYSICAL_FLOOR_MIB or commit < COMMIT_FLOOR_MIB:
            return self._record(sample, f"Host memory fell below a hard floor ({physical:.0f} MiB RAM, "
                                        f"{commit:.0f} MiB commit available).")

        if on_interval:
            if elapsed is not None and elapsed > 2 * SAMPLE_SECONDS:
                # A long gap cannot establish continuous pressure.
                self._consecutive = 0
            grows = (pagefile is not None and self._pagefile is not None
                     and pagefile - self._pagefile >= PAGEFILE_GROWTH_PCT)
            heavy_paging = writes > PAGES_PER_SECOND and (reads > PAGES_PER_SECOND or grows)
            low = physical < LOW_PHYSICAL_MIB or commit < LOW_COMMIT_MIB
            self._consecutive = self._consecutive + 1 if low and heavy_paging else 0
            self._pagefile = pagefile
            self._evaluated_at = now_s
        if self._consecutive >= PRESSURE_SAMPLES:
            return self._record(sample, "Sustained paging with low available host RAM or commit.")
        return self._record(sample)
