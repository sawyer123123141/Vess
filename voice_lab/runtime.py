"""Windows host telemetry and continuous idle-window gating for Voice Lab."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import csv
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import subprocess
import threading
import time
from typing import Protocol


_MIB = 1024 * 1024
_NVIDIA_SMI_COMMAND = (
    "nvidia-smi",
    "--query-gpu=utilization.gpu,memory.used,memory.total,name,driver_version",
    "--format=csv,noheader,nounits",
)
_NVIDIA_SMI_TIMEOUT_SECONDS = 5.0
_NVIDIA_SMI_SAMPLE_INTERVAL_SECONDS = 1.0
_SAMPLER_STOP_TIMEOUT_SECONDS = 5.0
_SHARED_GPU_SCRIPT = (
    "$ErrorActionPreference = 'Stop'; "
    "try { Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage' "
    "-Continuous -SampleInterval 1 | ForEach-Object { "
    "($_.CounterSamples | Measure-Object -Property CookedValue -Sum).Sum } } "
    "catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }"
)


@dataclass(frozen=True)
class IdleThresholds:
    sample_interval_seconds: float = 0.1
    window_seconds: float = 60.0
    timeout_seconds: float = 900.0
    cpu_p95_max: float = 20.0
    gpu_p95_max: float = 10.0
    available_ram_mib_min: float = 6144.0
    dedicated_vram_mib_max: float = 2048.0


@dataclass(frozen=True)
class ResourceSample:
    monotonic_ns: int
    wall_time_utc: str
    cpu_percent: float
    ram_total_mib: float
    ram_available_mib: float
    gpu_percent: float
    dedicated_vram_mib: float
    shared_gpu_mib: float | None
    shared_gpu_unavailable_reason: str | None
    child_pid: int | None
    phase: str


class _ResourceReader(Protocol):
    def sample(self, child_pid: int | None, phase: str) -> ResourceSample: ...


class _FILETIME(ctypes.Structure):
    _fields_ = (
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    )


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = (
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    )


def _filetime_value(value: _FILETIME) -> int:
    return (value.dwHighDateTime << 32) | value.dwLowDateTime


def _utc_timestamp() -> str:
    value = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    return value.replace("+00:00", "Z")


class _SharedGpuCounter:
    """Own one continuous PowerShell counter and expose its latest complete value."""

    def __init__(self, popen: Callable[..., subprocess.Popen[str]]) -> None:
        self._popen = popen
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._value_mib: float | None = None
        self._reason = "shared GPU counter has not produced a sample yet"
        self._stderr: list[str] = []
        self._started = False

    def __call__(self) -> tuple[float | None, str | None]:
        self._ensure_started()
        with self._lock:
            process = self._process
            value = self._value_mib
            reason = self._reason
            stderr = self._stderr[-1] if self._stderr else None
        if process is not None and process.poll() is not None:
            return None, stderr or f"shared GPU counter exited with code {process.returncode}"
        if value is None:
            return None, reason
        return value, None

    def _ensure_started(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        try:
            process = self._popen(
                ("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _SHARED_GPU_SCRIPT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            with self._lock:
                self._reason = f"shared GPU counter could not start: {error}"
            return
        with self._lock:
            self._process = process
        threading.Thread(target=self._read_stdout, args=(process,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(process,), daemon=True).start()

    def _read_stdout(self, process: subprocess.Popen[str]) -> None:
        if process.stdout is None:
            return
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                value_mib = float(line) / _MIB
                if not math.isfinite(value_mib) or value_mib < 0.0:
                    raise ValueError
            except ValueError:
                with self._lock:
                    self._reason = f"shared GPU counter returned a non-numeric value: {line!r}"
                continue
            with self._lock:
                self._value_mib = value_mib
                self._reason = ""

    def _read_stderr(self, process: subprocess.Popen[str]) -> None:
        if process.stderr is None:
            return
        for raw_line in process.stderr:
            line = raw_line.strip()
            if line:
                with self._lock:
                    self._stderr.append(line)

    def close(self) -> None:
        with self._lock:
            process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2.0)


class WindowsResourceReader:
    """Read required Windows CPU/RAM/NVIDIA metrics and optional shared GPU memory."""

    def __init__(
        self,
        *,
        kernel32: object | None = None,
        run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        popen: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
        shared_gpu_reader: Callable[[], tuple[float | None, str | None]] | None = None,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        utc_now: Callable[[], str] = _utc_timestamp,
        gpu_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if kernel32 is None:
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                raise RuntimeError("WindowsResourceReader requires Windows")
            kernel32 = windll.kernel32
        self._kernel32 = kernel32
        self._run = run
        self._shared_counter = _SharedGpuCounter(popen) if shared_gpu_reader is None else None
        self._shared_gpu_reader = shared_gpu_reader or self._shared_counter
        self._monotonic_ns = monotonic_ns
        self._utc_now = utc_now
        self._gpu_clock = gpu_clock
        self._gpu_sampled_at: float | None = None
        self._gpu_sample: tuple[float, float] | None = None
        self._previous_cpu: tuple[int, int] | None = None

    def sample(self, child_pid: int | None, phase: str) -> ResourceSample:
        cpu_percent = self._read_cpu_percent()
        ram_total_mib, ram_available_mib = self._read_memory()
        gpu_percent, dedicated_vram_mib = self._read_nvidia()
        assert self._shared_gpu_reader is not None
        shared_gpu_mib, shared_reason = self._shared_gpu_reader()
        if shared_gpu_mib is None and not shared_reason:
            shared_reason = "shared GPU counter unavailable without a reason"
        if shared_gpu_mib is not None:
            shared_reason = None
        return ResourceSample(
            monotonic_ns=self._monotonic_ns(),
            wall_time_utc=self._utc_now(),
            cpu_percent=cpu_percent,
            ram_total_mib=ram_total_mib,
            ram_available_mib=ram_available_mib,
            gpu_percent=gpu_percent,
            dedicated_vram_mib=dedicated_vram_mib,
            shared_gpu_mib=shared_gpu_mib,
            shared_gpu_unavailable_reason=shared_reason,
            child_pid=child_pid,
            phase=phase,
        )

    def _read_cpu_percent(self) -> float:
        idle = _FILETIME()
        kernel = _FILETIME()
        user = _FILETIME()
        if not self._kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            raise OSError(ctypes.get_last_error(), "GetSystemTimes failed")
        idle_value = _filetime_value(idle)
        total_value = _filetime_value(kernel) + _filetime_value(user)
        previous = self._previous_cpu
        self._previous_cpu = (idle_value, total_value)
        if previous is None:
            return 0.0
        idle_delta = idle_value - previous[0]
        total_delta = total_value - previous[1]
        if total_delta <= 0:
            return 0.0
        busy_percent = 100.0 * (total_delta - idle_delta) / total_delta
        return min(max(busy_percent, 0.0), 100.0)

    def _read_memory(self) -> tuple[float, float]:
        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not self._kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
        return status.ullTotalPhys / _MIB, status.ullAvailPhys / _MIB

    def _read_nvidia(self) -> tuple[float, float]:
        now = self._gpu_clock()
        if (
            self._gpu_sample is not None
            and self._gpu_sampled_at is not None
            and 0.0 <= now - self._gpu_sampled_at < _NVIDIA_SMI_SAMPLE_INTERVAL_SECONDS
        ):
            return self._gpu_sample
        try:
            result = self._run(
                _NVIDIA_SMI_COMMAND,
                capture_output=True,
                text=True,
                check=False,
                timeout=_NVIDIA_SMI_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"nvidia-smi timed out after {_NVIDIA_SMI_TIMEOUT_SECONDS} seconds"
            ) from error
        except OSError as error:
            raise RuntimeError(f"nvidia-smi could not start: {error}") from error
        if result.returncode != 0:
            detail = result.stderr.strip() or "no error output"
            raise RuntimeError(f"nvidia-smi failed with code {result.returncode}: {detail}")
        rows = [row for row in csv.reader(result.stdout.splitlines()) if row]
        if len(rows) != 1 or len(rows[0]) != 5:
            raise RuntimeError("nvidia-smi must return exactly one GPU row with five columns")
        try:
            gpu_percent, used_mib, total_mib = (float(value.strip()) for value in rows[0][:3])
        except ValueError as error:
            raise RuntimeError("nvidia-smi utilization and memory values must be numeric") from error
        if not all(math.isfinite(value) and value >= 0.0 for value in (gpu_percent, used_mib, total_mib)):
            raise RuntimeError("nvidia-smi utilization and memory values must be numeric and non-negative")
        self._gpu_sampled_at = now
        self._gpu_sample = (gpu_percent, used_mib)
        return self._gpu_sample

    def close(self) -> None:
        if self._shared_counter is not None:
            self._shared_counter.close()


class ResourceSampler:
    def __init__(
        self,
        reader: _ResourceReader,
        interval_seconds: float,
        on_sample: Callable[[ResourceSample], None],
        *,
        stop_timeout_seconds: float = _SAMPLER_STOP_TIMEOUT_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
        wait: Callable[[float], bool] | None = None,
    ) -> None:
        self._reader = reader
        self._interval_seconds = interval_seconds
        self._on_sample = on_sample
        self._stop = threading.Event()
        self._stop_timeout_seconds = stop_timeout_seconds
        self._monotonic = monotonic
        self._wait = wait or self._stop.wait
        self._context_lock = threading.Lock()
        self._context: tuple[int | None, str] = (None, "unassigned")
        self._thread: threading.Thread | None = None
        self._error: Exception | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("resource sampler has already been started")
        self._thread = threading.Thread(target=self._run, name="voice-lab-resources", daemon=True)
        self._thread.start()

    def set_context(self, child_pid: int | None, phase: str) -> None:
        with self._context_lock:
            self._context = (child_pid, phase)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._stop_timeout_seconds)
            if self._thread.is_alive():
                raise TimeoutError(
                    "resource sampler did not stop within "
                    f"{self._stop_timeout_seconds} seconds"
                )
        if self._error is not None:
            raise RuntimeError("resource sampler failed") from self._error

    def _run(self) -> None:
        try:
            next_sample_at = self._monotonic()
            while not self._stop.is_set():
                with self._context_lock:
                    child_pid, phase = self._context
                self._on_sample(self._reader.sample(child_pid, phase))
                now = self._monotonic()
                next_sample_at = max(next_sample_at + self._interval_seconds, now)
                if self._wait(max(next_sample_at - now, 0.0)):
                    return
        except Exception as error:
            self._error = error
            self._stop.set()


def nearest_rank(values: Iterable[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("nearest_rank requires at least one value")
    if not 0.0 < percentile <= 100.0:
        raise ValueError("percentile must be greater than 0 and at most 100")
    rank = math.ceil((percentile / 100.0) * len(ordered))
    return ordered[rank - 1]


def wait_for_idle(
    reader: _ResourceReader,
    thresholds: IdleThresholds,
    on_sample: Callable[[ResourceSample], None],
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[ResourceSample, ...]:
    started = monotonic()
    timeout_at = started + thresholds.timeout_seconds
    candidate_started = started
    next_sample_at = started + thresholds.sample_interval_seconds
    candidate: list[ResourceSample] = []
    while True:
        now = monotonic()
        sleep(max(next_sample_at - now, 0.0))
        now = monotonic()
        if now >= timeout_at:
            raise TimeoutError("timed out waiting for a continuous idle resource window")
        row = reader.sample(None, "idle_gate")
        on_sample(row)
        now = monotonic()
        if now >= timeout_at:
            raise TimeoutError("timed out waiting for a continuous idle resource window")
        next_sample_at = max(
            next_sample_at + thresholds.sample_interval_seconds,
            now,
        )
        memory_ok = (
            row.ram_available_mib >= thresholds.available_ram_mib_min
            and row.dedicated_vram_mib <= thresholds.dedicated_vram_mib_max
        )
        if not memory_ok:
            candidate.clear()
            candidate_started = now
            continue
        candidate.append(row)
        if now - candidate_started < thresholds.window_seconds:
            continue
        cpu_p95 = nearest_rank((item.cpu_percent for item in candidate), 95.0)
        gpu_p95 = nearest_rank((item.gpu_percent for item in candidate), 95.0)
        if cpu_p95 <= thresholds.cpu_p95_max and gpu_p95 <= thresholds.gpu_p95_max:
            return tuple(candidate)
        candidate.clear()
        candidate_started = now
