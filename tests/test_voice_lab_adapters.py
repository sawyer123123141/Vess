"""Headless real-time playback and render-health adapter tests."""

from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from state import State
from voice_lab.adapters import RenderProbe, SilentRealtimePlayer, TelemetrySink


class FakeClock:
    def __init__(self) -> None:
        self.elapsed = 0.0

    def __call__(self) -> float:
        return self.elapsed

    def sleep(self, seconds: float) -> None:
        self.elapsed += seconds


class PauseDuringSecondChunk:
    def __init__(self) -> None:
        self.calls = 0
        self.second_started = threading.Event()

    def __call__(self, seconds: float) -> None:
        self.calls += 1
        if self.calls == 2:
            self.second_started.set()
            threading.Event().wait(timeout=0.05)


class BlockingWait:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, seconds: float) -> None:
        self.started.set()
        self.release.wait(timeout=2.0)


class TimedAnimator:
    def __init__(self, durations: list[float]) -> None:
        self._durations = durations
        self.calls = 0

    def tick(self, state: State, dt: float) -> np.ndarray:
        index = min(self.calls, len(self._durations) - 1)
        self.calls += 1
        time.sleep(self._durations[index])
        return np.zeros((64, 64, 3), dtype=np.uint8)


class BlockingAnimator:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def tick(self, state: State, dt: float) -> np.ndarray:
        self.started.set()
        self.release.wait(timeout=2.0)
        return np.zeros((64, 64, 3), dtype=np.uint8)


class TelemetrySinkTests(unittest.TestCase):
    def test_record_uses_injected_clock_and_snapshot_is_detached(self) -> None:
        clock = FakeClock()
        clock.elapsed = 2.5
        telemetry = TelemetrySink(clock=clock)

        telemetry.record("ready", generation_id=4)
        first = telemetry.snapshot()
        first[0]["generation_id"] = 99

        self.assertEqual(first[0]["timestamp"], 2.5)
        self.assertEqual(telemetry.snapshot()[0]["generation_id"], 4)

    def test_concurrent_records_are_timestamped_in_published_order(self) -> None:
        first_clock_started = threading.Event()
        release_first_clock = threading.Event()
        clock_lock = threading.Lock()
        clock_calls = 0

        def clock() -> float:
            nonlocal clock_calls
            with clock_lock:
                clock_calls += 1
                call_number = clock_calls
            if call_number == 1:
                first_clock_started.set()
                release_first_clock.wait(timeout=0.5)
            return float(call_number)

        telemetry = TelemetrySink(clock=clock)
        first = threading.Thread(target=lambda: telemetry.record("first"))
        second = threading.Thread(target=lambda: telemetry.record("second"))
        first.start()
        self.assertTrue(first_clock_started.wait(timeout=0.5))
        second.start()
        second.join(timeout=0.02)
        second_finished_while_first_was_timestamping = not second.is_alive()
        release_first_clock.set()
        first.join(timeout=0.5)
        second.join(timeout=0.5)

        self.assertFalse(second_finished_while_first_was_timestamping)
        self.assertEqual(
            [(row["event"], row["timestamp"]) for row in telemetry.snapshot()],
            [("first", 1.0), ("second", 2.0)],
        )

    def test_wait_for_returns_the_matching_synchronized_snapshot(self) -> None:
        telemetry = TelemetrySink()
        writer = threading.Thread(
            target=lambda: (time.sleep(0.01), telemetry.record("ready", value=3)),
        )
        writer.start()

        events = telemetry.wait_for(
            lambda rows: any(row["event"] == "ready" for row in rows),
            timeout_seconds=0.5,
        )
        writer.join(timeout=0.5)

        self.assertFalse(writer.is_alive())
        self.assertEqual(events[-1]["value"], 3)

    def test_wait_for_timeout_is_bounded(self) -> None:
        telemetry = TelemetrySink(clock=lambda: 0.0)
        started = time.perf_counter()

        with self.assertRaises(TimeoutError):
            telemetry.wait_for(lambda rows: False, timeout_seconds=0.02)

        self.assertLess(time.perf_counter() - started, 0.5)


class SilentRealtimePlayerTests(unittest.TestCase):
    def test_silent_player_reports_first_call_and_preserves_duration(self) -> None:
        clock = FakeClock()
        telemetry = TelemetrySink(clock=clock)
        events_seen_at_wait: list[tuple[dict[str, object], ...]] = []

        def wait(seconds: float) -> None:
            events_seen_at_wait.append(telemetry.snapshot())
            clock.sleep(seconds)

        player = SilentRealtimePlayer(
            telemetry,
            chunk_frames=4,
            clock=clock,
            wait=wait,
        )

        receipt = player.play(np.ones(8, dtype=np.float32), 8, 7)

        self.assertEqual(receipt.status, "completed")
        self.assertEqual(receipt.frames_started, 0)
        self.assertEqual(receipt.frames_completed, 8)
        self.assertEqual(receipt.total_frames, 8)
        self.assertEqual(receipt.sample_rate, 8)
        self.assertEqual(clock.elapsed, 1.0)
        first = telemetry.snapshot()[0]
        self.assertEqual(first["event"], "silent_player_call")
        self.assertEqual(first["generation_id"], 7)
        self.assertEqual(events_seen_at_wait[0][0]["event"], "silent_player_call")

    def test_pause_retains_exact_cursor_and_resume_uses_same_generation(self) -> None:
        telemetry = TelemetrySink()
        wait = PauseDuringSecondChunk()
        rendered: list[np.ndarray] = []
        player = SilentRealtimePlayer(
            telemetry,
            chunk_frames=2,
            wait=wait,
            render_callback=lambda block: rendered.append(block.samples),
        )
        original = np.arange(6, dtype=np.float32)
        playback_result: list[object] = []
        play_thread = threading.Thread(
            target=lambda: playback_result.append(player.play(original, 20, 31)),
        )
        play_thread.start()
        self.assertTrue(wait.second_started.wait(timeout=0.5))
        original[4:] = 99.0

        paused = player.pause_for_interruption()
        play_thread.join(timeout=0.5)

        self.assertFalse(play_thread.is_alive())
        self.assertIsNotNone(paused)
        assert paused is not None
        self.assertEqual(paused.status, "paused")
        self.assertEqual(paused.generation_id, 31)
        self.assertEqual(paused.frames_started, 0)
        self.assertEqual(paused.frames_completed, 4)
        self.assertEqual(paused.total_frames, 6)
        self.assertEqual(playback_result, [paused])

        resumed = player.resume()

        self.assertEqual(resumed.status, "completed")
        self.assertEqual(resumed.generation_id, 31)
        self.assertEqual(resumed.frames_started, 4)
        self.assertEqual(resumed.frames_completed, 6)
        self.assertEqual(resumed.total_frames, 6)
        self.assertEqual(rendered[-1].tolist(), [4.0, 5.0])

    def test_discard_after_concurrent_pause_removes_only_retained_waveform(self) -> None:
        wait = PauseDuringSecondChunk()
        player = SilentRealtimePlayer(TelemetrySink(), chunk_frames=2, wait=wait)
        playback_result: list[object] = []
        play_thread = threading.Thread(
            target=lambda: playback_result.append(
                player.play(np.arange(6, dtype=np.float32), 20, 47)
            ),
        )
        play_thread.start()
        self.assertTrue(wait.second_started.wait(timeout=0.5))

        paused = player.pause_for_interruption()
        play_thread.join(timeout=0.5)
        player.discard_paused()

        self.assertFalse(play_thread.is_alive())
        self.assertIsNotNone(paused)
        assert paused is not None
        self.assertEqual(paused.generation_id, 47)
        self.assertEqual(paused.frames_completed, 4)
        with self.assertRaises(RuntimeError):
            player.resume()

    def test_render_callback_receives_a_copied_block_for_each_paced_chunk(self) -> None:
        clock = FakeClock()
        blocks = []
        original = np.arange(5, dtype=np.float64)
        player = SilentRealtimePlayer(
            TelemetrySink(clock=clock),
            chunk_frames=2,
            clock=clock,
            wait=clock.sleep,
            render_callback=blocks.append,
        )

        player.play(original, 10, 5)
        original[:] = 99.0

        self.assertEqual(
            [block.samples.tolist() for block in blocks],
            [[0.0, 1.0], [2.0, 3.0], [4.0]],
        )
        self.assertTrue(all(block.samples.dtype == np.float32 for block in blocks))
        self.assertTrue(all(block.sample_rate == 10 for block in blocks))
        self.assertTrue(all(block.dac_time is None for block in blocks))

    def test_chunk_deadlines_account_for_work_between_waits(self) -> None:
        clock = FakeClock()
        waits: list[float] = []
        rendered = 0

        def wait(seconds: float) -> None:
            waits.append(seconds)
            clock.sleep(seconds)

        def render(block: object) -> None:
            nonlocal rendered
            rendered += 1
            if rendered == 1:
                clock.sleep(0.1)

        player = SilentRealtimePlayer(
            TelemetrySink(clock=clock),
            chunk_frames=4,
            clock=clock,
            wait=wait,
            render_callback=render,
        )

        player.play(np.ones(8, dtype=np.float32), 8, 13)

        self.assertEqual(waits, [0.5, 0.4])
        self.assertEqual(clock.elapsed, 1.0)

    def test_pause_wait_is_bounded_when_playback_wait_does_not_return(self) -> None:
        wait = BlockingWait()
        player = SilentRealtimePlayer(TelemetrySink(), chunk_frames=1, wait=wait)
        play_thread = threading.Thread(
            target=lambda: player.play(np.ones(2, dtype=np.float32), 2, 59),
        )
        play_thread.start()
        self.assertTrue(wait.started.wait(timeout=0.5))
        started = time.perf_counter()

        paused = player.pause_for_interruption()

        self.assertIsNone(paused)
        self.assertLess(time.perf_counter() - started, 1.2)
        wait.release.set()
        play_thread.join(timeout=0.5)
        self.assertFalse(play_thread.is_alive())


class RenderProbeTests(unittest.TestCase):
    def test_one_slow_tick_reports_one_missed_deadline(self) -> None:
        telemetry = TelemetrySink()
        animator = TimedAnimator([0.04, 0.002])
        probe = RenderProbe(animator, State(), telemetry, fps=30.0)
        probe.start()
        events = telemetry.wait_for(
            lambda rows: sum(row["event"] == "render_tick_ms" for row in rows) >= 2,
            timeout_seconds=0.5,
        )
        probe.stop()

        ticks = [row for row in events if row["event"] == "render_tick_ms"]
        misses = [row for row in events if row["event"] == "render_missed_deadline"]
        self.assertEqual(len(ticks), 2)
        self.assertEqual(len(misses), 1)
        self.assertGreater(float(ticks[0]["duration_ms"]), 33.0)

    def test_fast_ticks_report_no_missed_deadlines(self) -> None:
        telemetry = TelemetrySink()
        probe = RenderProbe(TimedAnimator([0.002]), State(), telemetry, fps=30.0)
        probe.start()
        events = telemetry.wait_for(
            lambda rows: sum(row["event"] == "render_tick_ms" for row in rows) >= 2,
            timeout_seconds=0.5,
        )
        probe.stop()

        self.assertFalse(
            any(row["event"] == "render_missed_deadline" for row in events)
        )

    def test_stop_is_bounded_when_animator_tick_does_not_return(self) -> None:
        animator = BlockingAnimator()
        probe = RenderProbe(animator, State(), TelemetrySink())
        probe.start()
        self.assertTrue(animator.started.wait(timeout=0.5))
        started = time.perf_counter()

        with self.assertRaises(TimeoutError):
            probe.stop()

        self.assertLess(time.perf_counter() - started, 1.2)
        animator.release.set()
        probe.stop()


if __name__ == "__main__":
    unittest.main()
