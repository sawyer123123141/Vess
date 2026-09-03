"""Deterministic Windows resource sampling and idle-gate tests."""

from __future__ import annotations

from collections.abc import Iterator
import subprocess
import threading
import unittest

from voice_lab.runtime import (
    IdleThresholds,
    ResourceSample,
    ResourceSampler,
    WindowsResourceReader,
    nearest_rank,
    wait_for_idle,
)


_MIB = 1024 * 1024


def _set_filetime(filetime: object, value: int) -> None:
    filetime.dwLowDateTime = value & 0xFFFFFFFF
    filetime.dwHighDateTime = value >> 32


class _FakeKernel32:
    def __init__(
        self,
        system_times: list[tuple[int, int, int]],
        *,
        total_mib: int = 16_384,
        available_mib: int = 8_192,
    ) -> None:
        self._system_times: Iterator[tuple[int, int, int]] = iter(system_times)
        self._total_bytes = total_mib * _MIB
        self._available_bytes = available_mib * _MIB

    def GetSystemTimes(self, idle_ptr: object, kernel_ptr: object, user_ptr: object) -> int:
        idle, kernel, user = next(self._system_times)
        _set_filetime(idle_ptr._obj, idle)
        _set_filetime(kernel_ptr._obj, kernel)
        _set_filetime(user_ptr._obj, user)
        return 1

    def GlobalMemoryStatusEx(self, status_ptr: object) -> int:
        status_ptr._obj.ullTotalPhys = self._total_bytes
        status_ptr._obj.ullAvailPhys = self._available_bytes
        return 1


class _FakeReader:
    def __init__(self, samples: list[ResourceSample]) -> None:
        self._samples = iter(samples)

    def sample(self, child_pid: int | None, phase: str) -> ResourceSample:
        row = next(self._samples)
        return ResourceSample(
            monotonic_ns=row.monotonic_ns,
            wall_time_utc=row.wall_time_utc,
            cpu_percent=row.cpu_percent,
            ram_total_mib=row.ram_total_mib,
            ram_available_mib=row.ram_available_mib,
            gpu_percent=row.gpu_percent,
            dedicated_vram_mib=row.dedicated_vram_mib,
            shared_gpu_mib=row.shared_gpu_mib,
            shared_gpu_unavailable_reason=row.shared_gpu_unavailable_reason,
            child_pid=child_pid,
            phase=phase,
        )


class _FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _sample(
    *,
    cpu: float,
    gpu: float,
    ram: float,
    vram: float,
) -> ResourceSample:
    return ResourceSample(
        monotonic_ns=0,
        wall_time_utc="2026-09-03T00:00:00Z",
        cpu_percent=cpu,
        ram_total_mib=16_384.0,
        ram_available_mib=ram,
        gpu_percent=gpu,
        dedicated_vram_mib=vram,
        shared_gpu_mib=None,
        shared_gpu_unavailable_reason="counter unavailable in test",
        child_pid=None,
        phase="fixture",
    )


class WindowsResourceReaderTests(unittest.TestCase):
    def _reader(
        self,
        stdout: str,
        *,
        returncode: int = 0,
        stderr: str = "",
        system_times: list[tuple[int, int, int]] | None = None,
        shared_gpu_reader=lambda: (256.0, None),
        run_exception: Exception | None = None,
    ) -> tuple[WindowsResourceReader, list[tuple[tuple[str, ...], dict[str, object]]]]:
        calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

        def run(command: tuple[str, ...], **kwargs: object) -> subprocess.CompletedProcess[str]:
            calls.append((command, kwargs))
            if run_exception is not None:
                raise run_exception
            return subprocess.CompletedProcess(command, returncode, stdout, stderr)

        reader = WindowsResourceReader(
            kernel32=_FakeKernel32(system_times or [(100, 200, 100), (140, 260, 140)]),
            run=run,
            shared_gpu_reader=shared_gpu_reader,
            monotonic_ns=iter([10, 20]).__next__,
            utc_now=iter(["2026-09-03T00:00:00Z", "2026-09-03T00:00:01Z"]).__next__,
        )
        return reader, calls

    def test_reader_uses_filetime_deltas_memory_status_and_nvidia_csv(self) -> None:
        reader, calls = self._reader(
            "7, 1024, 8192, NVIDIA GeForce RTX 3070, 555.99\n"
        )

        first = reader.sample(None, "idle_gate")
        second = reader.sample(4321, "warm")

        self.assertEqual(first.cpu_percent, 0.0)
        self.assertEqual(second.cpu_percent, 60.0)
        self.assertEqual(second.ram_total_mib, 16_384.0)
        self.assertEqual(second.ram_available_mib, 8_192.0)
        self.assertEqual(second.gpu_percent, 7.0)
        self.assertEqual(second.dedicated_vram_mib, 1024.0)
        self.assertEqual(second.shared_gpu_mib, 256.0)
        self.assertIsNone(second.shared_gpu_unavailable_reason)
        self.assertEqual(second.child_pid, 4321)
        self.assertEqual(second.phase, "warm")
        self.assertEqual(second.monotonic_ns, 20)
        self.assertEqual(second.wall_time_utc, "2026-09-03T00:00:01Z")
        self.assertEqual(
            calls[0][0],
            (
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,name,driver_version",
                "--format=csv,noheader,nounits",
            ),
        )
        self.assertEqual(calls[0][1]["capture_output"], True)
        self.assertEqual(calls[0][1]["text"], True)
        self.assertEqual(calls[0][1]["check"], False)
        self.assertEqual(calls[0][1]["timeout"], 5.0)

    def test_reader_converts_nvidia_timeout_to_required_telemetry_failure(self) -> None:
        reader, _calls = self._reader(
            "",
            system_times=[(100, 200, 100)],
            run_exception=subprocess.TimeoutExpired("nvidia-smi", 5.0),
        )

        with self.assertRaisesRegex(RuntimeError, "nvidia-smi timed out after 5.0 seconds"):
            reader.sample(None, "idle_gate")

    def test_reader_rejects_missing_multiple_nonnumeric_or_failed_nvidia_output(self) -> None:
        cases = (
            ("missing", "", 0, "", "exactly one GPU row"),
            ("multiple", "1, 2, 3, A, 4\n5, 6, 7, B, 8\n", 0, "", "exactly one GPU row"),
            ("nonnumeric", "busy, 2, 3, A, 4\n", 0, "", "numeric"),
            ("failed", "", 1, "driver unavailable", "nvidia-smi failed"),
        )
        for name, stdout, returncode, stderr, message in cases:
            with self.subTest(name=name):
                reader, _calls = self._reader(
                    stdout,
                    returncode=returncode,
                    stderr=stderr,
                    system_times=[(100, 200, 100)],
                )
                with self.assertRaisesRegex(RuntimeError, message):
                    reader.sample(None, "idle_gate")

    def test_reader_keeps_optional_shared_gpu_failure_reason(self) -> None:
        reader, _calls = self._reader(
            "3, 512, 8192, NVIDIA GeForce RTX 3070, 555.99\n",
            system_times=[(100, 200, 100)],
            shared_gpu_reader=lambda: (None, "shared counter is absent"),
        )

        row = reader.sample(None, "idle_gate")

        self.assertIsNone(row.shared_gpu_mib)
        self.assertEqual(row.shared_gpu_unavailable_reason, "shared counter is absent")

    def test_reader_reuses_gpu_query_for_subsecond_resource_samples(self) -> None:
        gpu_outputs = iter(
            (
                "7, 512, 8192, NVIDIA GeForce RTX 3070, 555.99\n",
                "8, 520, 8192, NVIDIA GeForce RTX 3070, 555.99\n",
            )
        )

        def run(command: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(command, 0, next(gpu_outputs), "")

        reader = WindowsResourceReader(
            kernel32=_FakeKernel32(
                [(100, 200, 100), (140, 260, 140), (180, 320, 180)]
            ),
            run=run,
            shared_gpu_reader=lambda: (256.0, None),
            monotonic_ns=iter([10, 20, 30]).__next__,
            utc_now=iter(
                [
                    "2026-09-03T00:00:00Z",
                    "2026-09-03T00:00:00.500Z",
                    "2026-09-03T00:00:01Z",
                ]
            ).__next__,
            gpu_clock=iter([0.0, 0.5, 1.0]).__next__,
        )

        rows = [reader.sample(None, "idle_gate") for _ in range(3)]

        self.assertEqual([row.gpu_percent for row in rows], [7.0, 7.0, 8.0])


class ResourceSamplerTests(unittest.TestCase):
    def test_sampler_applies_latest_child_and_phase_context(self) -> None:
        delivered = threading.Event()
        rows: list[ResourceSample] = []

        def on_sample(row: ResourceSample) -> None:
            rows.append(row)
            delivered.set()

        sampler = ResourceSampler(
            _FakeReader([_sample(cpu=2, gpu=3, ram=8000, vram=1000)]),
            interval_seconds=0.01,
            on_sample=on_sample,
        )
        sampler.set_context(777, "cold")
        sampler.start()
        self.assertTrue(delivered.wait(1.0))
        sampler.stop()

        self.assertEqual(rows[0].child_pid, 777)
        self.assertEqual(rows[0].phase, "cold")

    def test_sampler_stop_reports_reader_failure(self) -> None:
        attempted = threading.Event()

        class FailingReader:
            def sample(self, child_pid: int | None, phase: str) -> ResourceSample:
                attempted.set()
                raise OSError("counter read failed")

        sampler = ResourceSampler(FailingReader(), 0.01, lambda _row: None)
        sampler.start()
        self.assertTrue(attempted.wait(1.0))

        with self.assertRaisesRegex(RuntimeError, "resource sampler failed"):
            sampler.stop()

    def test_sampler_stop_times_out_when_reader_does_not_return(self) -> None:
        attempted = threading.Event()
        release = threading.Event()

        class BlockingReader:
            def sample(self, child_pid: int | None, phase: str) -> ResourceSample:
                attempted.set()
                release.wait()
                return _sample(cpu=2, gpu=3, ram=8000, vram=1000)

        sampler = ResourceSampler(
            BlockingReader(),
            0.1,
            lambda _row: None,
            stop_timeout_seconds=0.01,
        )
        sampler.start()
        self.assertTrue(attempted.wait(1.0))

        try:
            with self.assertRaisesRegex(TimeoutError, "resource sampler did not stop"):
                sampler.stop()
        finally:
            release.set()
            sampler.stop()

    def test_sampler_deducts_read_and_callback_time_from_next_wait(self) -> None:
        clock = _FakeTime()
        finished = threading.Event()
        waits: list[float] = []

        class TimedReader:
            def sample(self, child_pid: int | None, phase: str) -> ResourceSample:
                clock.advance(0.03)
                return _sample(cpu=2, gpu=3, ram=8000, vram=1000)

        def on_sample(_row: ResourceSample) -> None:
            clock.advance(0.02)

        def wait(seconds: float) -> bool:
            waits.append(seconds)
            finished.set()
            return True

        sampler = ResourceSampler(
            TimedReader(),
            0.1,
            on_sample,
            monotonic=clock.monotonic,
            wait=wait,
        )
        sampler.start()
        self.assertTrue(finished.wait(1.0))
        sampler.stop()

        self.assertEqual(len(waits), 1)
        self.assertAlmostEqual(waits[0], 0.05)


class IdleGateTests(unittest.TestCase):
    def test_nearest_rank_p95_uses_the_nineteenth_of_twenty_values(self) -> None:
        self.assertEqual(nearest_rank([5.0] * 19 + [90.0], 95.0), 5.0)
        self.assertEqual(nearest_rank([5.0] * 18 + [90.0, 91.0], 95.0), 90.0)

    def test_idle_window_resets_after_one_busy_sample(self) -> None:
        thresholds = IdleThresholds(
            sample_interval_seconds=1.0,
            window_seconds=3.0,
            timeout_seconds=8.0,
        )
        samples = [
            _sample(cpu=5, gpu=2, ram=8000, vram=1000),
            _sample(cpu=5, gpu=2, ram=8000, vram=1000),
            _sample(cpu=90, gpu=2, ram=8000, vram=1000),
            _sample(cpu=5, gpu=2, ram=8000, vram=1000),
            _sample(cpu=5, gpu=2, ram=8000, vram=1000),
            _sample(cpu=5, gpu=2, ram=8000, vram=1000),
        ]
        observed: list[ResourceSample] = []
        clock = _FakeTime()

        accepted = wait_for_idle(
            _FakeReader(samples),
            thresholds,
            observed.append,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )

        self.assertEqual(len(observed), 6)
        self.assertEqual(len(accepted), 3)
        self.assertTrue(all(row.cpu_percent == 5 for row in accepted))
        self.assertTrue(all(row.phase == "idle_gate" for row in accepted))

    def test_low_ram_row_is_not_retained_in_candidate_window(self) -> None:
        thresholds = IdleThresholds(
            sample_interval_seconds=1.0,
            window_seconds=2.0,
            timeout_seconds=6.0,
        )
        samples = [
            _sample(cpu=5, gpu=2, ram=5000, vram=1000),
            _sample(cpu=5, gpu=2, ram=8000, vram=1000),
            _sample(cpu=5, gpu=2, ram=8000, vram=1000),
        ]
        clock = _FakeTime()

        accepted = wait_for_idle(
            _FakeReader(samples),
            thresholds,
            lambda _row: None,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )

        self.assertEqual(len(accepted), 2)
        self.assertTrue(all(row.ram_available_mib == 8000 for row in accepted))

    def test_idle_wait_times_out_without_returning_partial_window(self) -> None:
        thresholds = IdleThresholds(
            sample_interval_seconds=1.0,
            window_seconds=3.0,
            timeout_seconds=2.0,
        )
        observed: list[ResourceSample] = []
        clock = _FakeTime()

        with self.assertRaisesRegex(TimeoutError, "idle resource window"):
            wait_for_idle(
                _FakeReader([_sample(cpu=5, gpu=2, ram=8000, vram=1000)]),
                thresholds,
                observed.append,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )

        self.assertEqual(len(observed), 1)

    def test_idle_wait_rechecks_timeout_after_a_blocking_sample(self) -> None:
        thresholds = IdleThresholds(
            sample_interval_seconds=0.1,
            window_seconds=3.0,
            timeout_seconds=2.0,
        )
        clock = _FakeTime()
        observed: list[ResourceSample] = []

        class SlowReader:
            def sample(self, child_pid: int | None, phase: str) -> ResourceSample:
                clock.advance(2.0)
                return _sample(cpu=5, gpu=2, ram=8000, vram=1000)

        with self.assertRaisesRegex(TimeoutError, "idle resource window"):
            wait_for_idle(
                SlowReader(),
                thresholds,
                observed.append,
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )

        self.assertEqual(len(observed), 1)
        self.assertEqual(clock.sleeps, [0.1])

    def test_idle_wait_deducts_sampling_time_from_next_interval(self) -> None:
        thresholds = IdleThresholds(
            sample_interval_seconds=0.1,
            window_seconds=0.2,
            timeout_seconds=1.0,
        )
        clock = _FakeTime()

        class TimedReader:
            def sample(self, child_pid: int | None, phase: str) -> ResourceSample:
                clock.advance(0.03)
                return _sample(cpu=5, gpu=2, ram=8000, vram=1000)

        def on_sample(_row: ResourceSample) -> None:
            clock.advance(0.02)

        accepted = wait_for_idle(
            TimedReader(),
            thresholds,
            on_sample,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )

        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(clock.sleeps), 2)
        self.assertAlmostEqual(clock.sleeps[0], 0.1)
        self.assertAlmostEqual(clock.sleeps[1], 0.05)


if __name__ == "__main__":
    unittest.main()
