"""Headless playback and render-health adapters for Voice Lab."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import threading
import time

import numpy as np

from output.animator import FaceAnimator
from output.audio_player import PlaybackReceipt
from perception.audio_preprocess import RenderedAudioBlock
from state import State


_PAUSE_TIMEOUT_SECONDS = 1.0
_RENDER_STOP_TIMEOUT_SECONDS = 1.0


class TelemetrySink:
    """Keep timestamped events and wake bounded predicate waiters safely."""

    def __init__(self, *, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._condition = threading.Condition()
        self._events: list[dict[str, object]] = []

    def record(self, event: str, **payload: object) -> None:
        with self._condition:
            row = {
                **payload,
                "timestamp": self._clock(),
                "event": event,
            }
            self._events.append(row)
            self._condition.notify_all()

    def wait_for(
        self,
        predicate: Callable[[tuple[dict[str, object], ...]], bool],
        timeout_seconds: float,
    ) -> tuple[dict[str, object], ...]:
        latest: tuple[dict[str, object], ...] = ()

        def matches() -> bool:
            nonlocal latest
            latest = self._copy_events()
            return predicate(latest)

        with self._condition:
            if not self._condition.wait_for(
                matches,
                timeout=max(float(timeout_seconds), 0.0),
            ):
                raise TimeoutError("timed out waiting for telemetry")
            return latest

    def snapshot(self) -> tuple[dict[str, object], ...]:
        with self._condition:
            return self._copy_events()

    def _copy_events(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(row) for row in self._events)


@dataclass
class _CurrentPlayback:
    audio: np.ndarray
    sample_rate: int
    generation_id: int | None
    start_frame: int
    pause_requested: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    receipt: PlaybackReceipt | None = None


@dataclass(frozen=True)
class _PausedPlayback:
    audio: np.ndarray
    sample_rate: int
    generation_id: int | None
    completed_frames: int


class SilentRealtimePlayer:
    """Pace copied audio in real time without opening an output device."""

    def __init__(
        self,
        telemetry: TelemetrySink,
        *,
        chunk_frames: int = 256,
        clock: Callable[[], float] = time.perf_counter,
        wait: Callable[[float], None] = time.sleep,
        render_callback: Callable[[RenderedAudioBlock], None] | None = None,
    ) -> None:
        self._telemetry = telemetry
        self._chunk_frames = max(int(chunk_frames), 1)
        self._clock = clock
        self._wait = wait
        self._render_callback = render_callback
        self._lock = threading.Lock()
        self._current: _CurrentPlayback | None = None
        self._paused: _PausedPlayback | None = None

    def play(
        self,
        audio: np.ndarray,
        sample_rate: int,
        generation_id: int | None,
    ) -> PlaybackReceipt:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
        return self._play_segment(
            samples,
            sample_rate,
            generation_id,
            start_frame=0,
        )

    def pause_for_interruption(self) -> PlaybackReceipt | None:
        with self._lock:
            if self._current is None:
                if self._paused is None:
                    return None
                paused = self._paused
                return PlaybackReceipt(
                    status="paused",
                    generation_id=paused.generation_id,
                    frames_started=0,
                    frames_completed=paused.completed_frames,
                    total_frames=paused.audio.size,
                    sample_rate=paused.sample_rate,
                )
            current = self._current
            current.pause_requested.set()
            done = current.done

        if not done.wait(timeout=_PAUSE_TIMEOUT_SECONDS):
            return None
        receipt = current.receipt
        if receipt is None or receipt.status != "paused":
            return None
        return receipt

    def resume(self) -> PlaybackReceipt:
        with self._lock:
            paused = self._paused
            if paused is None:
                raise RuntimeError("no paused waveform to resume")
            self._paused = None

        return self._play_segment(
            paused.audio,
            paused.sample_rate,
            paused.generation_id,
            start_frame=paused.completed_frames,
        )

    def discard_paused(self) -> None:
        with self._lock:
            self._paused = None

    def _play_segment(
        self,
        audio: np.ndarray,
        sample_rate: int,
        generation_id: int | None,
        *,
        start_frame: int,
    ) -> PlaybackReceipt:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        total_frames = int(audio.size)
        start = min(max(int(start_frame), 0), total_frames)
        current = _CurrentPlayback(
            audio=audio,
            sample_rate=sample_rate,
            generation_id=generation_id,
            start_frame=start,
        )

        with self._lock:
            if self._current is not None:
                raise RuntimeError("audio playback is already active")
            self._current = current

        self._telemetry.record(
            "silent_player_call",
            generation_id=generation_id,
            frames_started=start,
            total_frames=total_frames,
            sample_rate=sample_rate,
        )
        completed = start
        playback_error = False
        next_chunk_at = self._clock()
        try:
            while completed < total_frames and not current.pause_requested.is_set():
                end = min(completed + self._chunk_frames, total_frames)
                chunk = audio[completed:end]
                next_chunk_at += (end - completed) / sample_rate
                self._wait(max(next_chunk_at - self._clock(), 0.0))
                completed = end
                self._publish_rendered(chunk, sample_rate)
        except Exception:
            playback_error = True

        with self._lock:
            if playback_error:
                status = "error"
            elif current.pause_requested.is_set() and completed < total_frames:
                status = "paused"
            else:
                status = "completed"
            receipt = PlaybackReceipt(
                status=status,
                generation_id=generation_id,
                frames_started=start,
                frames_completed=completed,
                total_frames=total_frames,
                sample_rate=sample_rate,
            )
            current.receipt = receipt
            if status == "paused":
                self._paused = _PausedPlayback(
                    audio=audio,
                    sample_rate=sample_rate,
                    generation_id=generation_id,
                    completed_frames=completed,
                )
            if self._current is current:
                self._current = None
            current.done.set()

        return receipt

    def _publish_rendered(self, samples: np.ndarray, sample_rate: int) -> None:
        if self._render_callback is None:
            return
        self._render_callback(
            RenderedAudioBlock(
                samples=np.asarray(samples, dtype=np.float32).reshape(-1).copy(),
                sample_rate=sample_rate,
                dac_time=None,
            )
        )


class RenderProbe:
    """Run the production animator cadence without storing or displaying frames."""

    def __init__(
        self,
        animator: FaceAnimator,
        state: State,
        telemetry: TelemetrySink,
        *,
        fps: float = 30.0,
    ) -> None:
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        self._animator = animator
        self._state = state
        self._telemetry = telemetry
        self._frame_budget = 1.0 / fps
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("render probe has already been started")
            thread = threading.Thread(
                target=self._run,
                name="voice-lab-render",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            thread = self._thread
        if thread is None:
            return
        thread.join(timeout=_RENDER_STOP_TIMEOUT_SECONDS)
        if thread.is_alive():
            raise TimeoutError(
                "render probe did not stop within "
                f"{_RENDER_STOP_TIMEOUT_SECONDS} second"
            )

    def _run(self) -> None:
        last_tick = time.perf_counter()
        while not self._stop.is_set():
            started = time.perf_counter()
            dt = min(started - last_tick, 0.1)
            last_tick = started
            self._animator.tick(self._state, dt)
            duration = time.perf_counter() - started
            duration_ms = duration * 1000.0
            self._telemetry.record("render_tick_ms", duration_ms=duration_ms)
            if duration > self._frame_budget:
                self._telemetry.record(
                    "render_missed_deadline",
                    duration_ms=duration_ms,
                    frame_budget_ms=self._frame_budget * 1000.0,
                )
            self._stop.wait(timeout=max(self._frame_budget - duration, 0.0))
