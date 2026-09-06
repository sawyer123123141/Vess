"""Execute Voice Lab trials through the production voice graph without devices."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, TextIO

from state import State
from voice_lab.adapters import RenderProbe, SilentRealtimePlayer, TelemetrySink
from voice_lab.corpus import (
    BaselineTrial,
    CorpusItem,
    CorpusManifest,
    load_corpus_manifest,
    input_identity,
    read_wav,
)
from voice_lab.runtime import nearest_rank
from voice_lab.metrics import REQUIRED_METRICS
from voice_lab.whisper import word_error_rate


_TRIAL_TIMEOUT_SECONDS = 120.0
_SHUTDOWN_TIMEOUT_SECONDS = 5.0
_STALE_RELEASE_EVENTS = frozenset(("stale_tts_skipped", "stale_response_cancelled"))


@dataclass(frozen=True)
class TrialResult:
    trial_id: str
    status: str
    metrics: dict[str, object]
    events: tuple[dict[str, object], ...]
    error: str | None = None


@dataclass(frozen=True)
class SessionDependencies:
    """Inject model construction and clocks while retaining the production graph."""

    load_config: Callable[[], dict[str, object]]
    load_moods: Callable[[], dict[str, dict[str, object]]]
    load_performances: Callable[[], dict[str, dict[str, object]]]
    make_transcriber: Callable[[dict[str, object]], Callable[[Any], str] | object]
    make_ollama_client: Callable[[], object]
    build_voice_runtime: Callable[..., object]
    make_animator: Callable[..., object]
    perf_counter: Callable[[], float] = time.perf_counter
    perf_counter_ns: Callable[[], int] | None = None
    wall_clock_ns: Callable[[], int] = time.time_ns
    timeout_clock: Callable[[], float] = time.monotonic
    timer_factory: Callable[[float, Callable[[], None]], object] = threading.Timer

    @classmethod
    def production(cls) -> SessionDependencies:
        """Return lazy factories for the local production models and graph."""

        def load_config() -> dict[str, object]:
            import main

            return main._load("config.json")

        def load_moods() -> dict[str, dict[str, object]]:
            import main

            return main._load("moods.json")

        def load_performances() -> dict[str, dict[str, object]]:
            import main

            return main._load_performances()

        def make_transcriber(config: dict[str, object]) -> Callable[[Any], str]:
            from perception.audio import _make_transcriber

            return _make_transcriber(config)

        def make_ollama_client() -> object:
            from brain.llm import OllamaClient

            return OllamaClient()

        def make_animator(
            moods: dict[str, dict[str, object]],
            performances: dict[str, dict[str, object]],
        ) -> object:
            from output.animator import FaceAnimator

            return FaceAnimator(moods, performances)

        def build_voice_runtime(
            config: dict[str, object],
            moods: dict[str, dict[str, object]],
            performances: dict[str, dict[str, object]],
            state: State,
            event_log: object,
            transcriber: Callable[[Any], str],
            client: object,
            telemetry: TelemetrySink,
        ) -> object:
            import main
            from output.voice import VoiceOutput
            from perception.audio import AudioLoop

            def player_factory(*, render_callback: Callable[[Any], None] | None = None) -> SilentRealtimePlayer:
                return SilentRealtimePlayer(
                    telemetry,
                    render_callback=render_callback,
                )

            def voice_factory(*args: object, **kwargs: object) -> VoiceOutput:
                production_delivery = kwargs.pop("on_delivery", None)
                production_synthesis = kwargs.pop("on_synthesis_timing", None)

                def on_delivery(event_type: str, payload: dict[str, object]) -> None:
                    try:
                        if callable(production_delivery):
                            production_delivery(event_type, payload)
                    finally:
                        telemetry.record(event_type, **payload)

                def on_synthesis_timing(payload: dict[str, object]) -> None:
                    try:
                        if callable(production_synthesis):
                            production_synthesis(payload)
                    finally:
                        telemetry.record("synthesis_timing", **payload)

                return VoiceOutput(
                    *args,
                    **kwargs,
                    on_delivery=on_delivery,
                    on_synthesis_timing=on_synthesis_timing,
                )

            def audio_factory(*args: object, **kwargs: object) -> AudioLoop:
                kwargs["transcribe"] = transcriber
                return AudioLoop(*args, **kwargs)

            return main._build_voice_runtime(
                config,
                moods,
                performances,
                state,
                event_log,
                client=client,
                durable_memory=None,
                command_registry=None,
                player_factory=player_factory,
                voice_factory=voice_factory,
                audio_factory=audio_factory,
            )

        return cls(
            load_config=load_config,
            load_moods=load_moods,
            load_performances=load_performances,
            make_transcriber=make_transcriber,
            make_ollama_client=make_ollama_client,
            build_voice_runtime=build_voice_runtime,
            make_animator=make_animator,
            perf_counter_ns=time.perf_counter_ns,
        )


class _TelemetryState(State):
    """Mirror production State debug writes into the session event stream."""

    def __init__(self, telemetry: TelemetrySink) -> None:
        super().__init__()
        self._telemetry = telemetry

    def update_debug(self, **values: object) -> None:
        super().update_debug(**values)
        self._telemetry.record("state_values_updated", **values)

    def record_debug(self, event_type: str, **payload: object) -> None:
        super().record_debug(event_type, **payload)
        self._telemetry.record(event_type, **payload)


class _NullEventLog:
    def append(self, _event_type: str, _payload: dict[str, object]) -> None:
        return None


class _BoundaryTelemetry:
    """Attach raw clocks at the exact silent-player publication boundary."""

    def __init__(
        self,
        telemetry: TelemetrySink,
        perf_counter_ns: Callable[[], int],
        wall_clock_ns: Callable[[], int],
    ) -> None:
        self._telemetry = telemetry
        self._perf_counter_ns = perf_counter_ns
        self._wall_clock_ns = wall_clock_ns

    def record(self, event: str, **payload: object) -> None:
        if event == "silent_player_call":
            payload = {
                **payload,
                "player_perf_counter_ns": self._perf_counter_ns(),
                "first_silent_player_wall_ns": self._wall_clock_ns(),
            }
        self._telemetry.record(event, **payload)

    def wait_for(self, predicate: Callable[..., bool], timeout_seconds: float):
        return self._telemetry.wait_for(predicate, timeout_seconds)

    def snapshot(self) -> tuple[dict[str, object], ...]:
        return self._telemetry.snapshot()


class BenchmarkSession:
    """Own one warm model graph and execute registered trials serially."""

    def __init__(
        self,
        config: dict[str, object],
        manifest: CorpusManifest,
        telemetry: TelemetrySink,
        *,
        dependencies: SessionDependencies | None = None,
    ) -> None:
        self._config = config
        self._manifest = manifest
        self.input_identity = input_identity(config, manifest)
        self._dependencies = dependencies or SessionDependencies.production()
        perf_counter_ns = self._dependencies.perf_counter_ns
        if perf_counter_ns is None:
            perf_counter_ns = lambda: round(self._dependencies.perf_counter() * 1_000_000_000)
        self._perf_counter_ns = perf_counter_ns
        self._telemetry = _BoundaryTelemetry(
            telemetry,
            perf_counter_ns,
            self._dependencies.wall_clock_ns,
        )
        self._items = {item.id: item for item in manifest.items}
        self._state = _TelemetryState(telemetry)
        self._runtime: object | None = None
        self._render_probe: RenderProbe | None = None
        self._started = False
        self._closed = False
        self._trial_lock = threading.Lock()

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("benchmark session is closed")
        if self._started:
            return

        moods = self._dependencies.load_moods()
        performances = self._dependencies.load_performances()
        transcriber = self._dependencies.make_transcriber(self._config)
        client = self._dependencies.make_ollama_client()
        runtime = self._dependencies.build_voice_runtime(
            self._config,
            moods,
            performances,
            self._state,
            _NullEventLog(),
            transcriber,
            client,
            self._telemetry,
        )
        animator = self._dependencies.make_animator(moods, performances)
        render_probe = RenderProbe(animator, self._state, self._telemetry)

        self._runtime = runtime
        self._render_probe = render_probe
        runtime.voice.start()
        runtime.conversation.start()
        render_probe.start()
        self._started = True

    def run_trial(self, trial: BaselineTrial, timeout_seconds: float) -> TrialResult:
        if not self._started or self._runtime is None:
            raise RuntimeError("benchmark session has not been started")
        if self._closed:
            raise RuntimeError("benchmark session is closed")
        timeout = float(timeout_seconds)
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError("timeout_seconds must be positive and finite")
        if not self._trial_lock.acquire(blocking=False):
            raise RuntimeError("benchmark session already has an active trial")

        event_offset = len(self._telemetry.snapshot())
        deadline = self._dependencies.timeout_clock() + timeout
        timer: object | None = None
        try:
            self._telemetry.record(
                "trial_started",
                trial_id=trial.trial_id,
                category=trial.category,
            )
            primary = self._require_item(trial.audio_id)
            samples = read_wav(primary, expected_sha256=self.input_identity["audio_hashes"][primary.id])
            submission_perf_counter_ns = self._perf_counter_ns()
            started_at = submission_perf_counter_ns / 1_000_000_000.0
            self._call_before_deadline(
                lambda: self._runtime.audio.handle_utterance(
                    samples,
                    speech_ended_at=started_at,
                    utterance_finalized_at=started_at,
                ),
                deadline,
                "primary utterance",
            )
            primary_generation = self._active_generation()
            primary_player = self._wait_for_event(
                event_offset,
                lambda event: event.get("event") == "silent_player_call"
                and event.get("generation_id") == primary_generation,
                deadline,
                "primary silent-player call",
            )

            replacement_generation: int | None = None
            if trial.category == "interrupt":
                interrupt_item = self._interrupt_item(trial)
                timer = self._schedule_interruption(
                    trial,
                    interrupt_item,
                    primary_player,
                    primary_generation,
                    deadline,
                )
                replacement_generation = self._wait_for_replacement_generation(
                    event_offset,
                    primary_generation,
                    deadline,
                )
                target_generation = replacement_generation
                self._wait_for_interrupt_completion(
                    event_offset,
                    primary_generation,
                    replacement_generation,
                    deadline,
                )
            else:
                target_generation = primary_generation
                self._wait_for_event(
                    event_offset,
                    lambda event: event.get("event") == "generation_playback_drained"
                    and event.get("generation_id") == target_generation,
                    deadline,
                    "generation playback drain",
                )

            self._wait_for_event(
                event_offset,
                lambda event: event.get("event") == "render_tick_ms",
                deadline,
                "render probe tick",
            )
            events = self._events_since(event_offset)
            metrics, missing = self._derive_metrics(
                trial,
                primary,
                events,
                started_at,
                submission_perf_counter_ns,
                primary_player,
                primary_generation,
                target_generation,
                replacement_generation,
            )
            if missing:
                return TrialResult(
                    trial.trial_id,
                    "failed",
                    metrics,
                    events,
                    "missing required metrics: " + ", ".join(sorted(missing)),
                )
            return TrialResult(trial.trial_id, "completed", metrics, events)
        except Exception as error:
            return TrialResult(
                trial.trial_id,
                "failed",
                {},
                self._events_since(event_offset),
                str(error),
            )
        finally:
            cancel = getattr(timer, "cancel", None)
            if callable(cancel):
                cancel()
            self._trial_lock.release()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors: list[BaseException] = []
        if self._render_probe is not None:
            try:
                self._render_probe.stop()
            except BaseException as error:
                errors.append(error)
        if self._runtime is not None:
            try:
                self._bounded_runtime_close(self._runtime)
            except BaseException as error:
                errors.append(error)
        if errors:
            raise errors[0]

    def _bounded_runtime_close(self, runtime: object) -> None:
        completed = threading.Event()
        errors: list[BaseException] = []

        def close_runtime() -> None:
            try:
                runtime.close()
            except BaseException as error:
                errors.append(error)
            finally:
                completed.set()

        threading.Thread(
            target=close_runtime,
            name="voice-lab-runtime-close",
            daemon=True,
        ).start()
        if not completed.wait(timeout=_SHUTDOWN_TIMEOUT_SECONDS):
            raise TimeoutError("voice runtime did not close within 5 seconds")
        if errors:
            raise errors[0]

    def _schedule_interruption(
        self,
        trial: BaselineTrial,
        item: CorpusItem,
        primary_player: dict[str, object],
        primary_generation: int,
        deadline: float,
    ) -> object:
        assert trial.interrupt_after_ms is not None

        def interrupt() -> None:
            try:
                runtime = self._runtime
                if runtime is None:
                    raise RuntimeError("voice runtime is unavailable")
                if not runtime.coordinator.on_candidate():
                    raise RuntimeError("interruption candidate did not pause playback")
                queued = getattr(
                    runtime.coordinator,
                    "on_utterance_queued_for_transcription",
                    None,
                )
                if callable(queued):
                    queued()
                interrupted_at = self._dependencies.perf_counter()
                samples = read_wav(item, expected_sha256=self.input_identity["audio_hashes"][item.id])
                runtime.audio.handle_barge_in_utterance(
                    samples,
                    speech_ended_at=interrupted_at,
                    utterance_finalized_at=interrupted_at,
                )
                replacement_generation = self._active_generation()
                if replacement_generation == primary_generation:
                    raise RuntimeError("barge-in transcript did not submit a replacement generation")
                self._telemetry.record(
                    "interruption_submitted",
                    primary_generation_id=primary_generation,
                    replacement_generation_id=replacement_generation,
                )
            except Exception as error:
                self._telemetry.record("interruption_error", error=str(error))

        self._remaining(deadline, "interruption timer")
        player_at_ns = primary_player.get("player_perf_counter_ns")
        if not _is_int(player_at_ns):
            raise RuntimeError("primary silent-player call is missing its raw timestamp")
        interrupt_at_ns = int(player_at_ns) + round(
            float(trial.interrupt_after_ms) * 1_000_000.0
        )
        delay = max(
            (interrupt_at_ns - self._perf_counter_ns()) / 1_000_000_000.0,
            0.0,
        )
        timer = self._dependencies.timer_factory(delay, interrupt)
        daemon = getattr(timer, "daemon", None)
        if daemon is not None:
            try:
                timer.daemon = True
            except (AttributeError, RuntimeError):
                pass
        timer.start()
        return timer

    def _wait_for_replacement_generation(
        self,
        offset: int,
        primary_generation: int,
        deadline: float,
    ) -> int:
        events = self._wait_for_events(
            offset,
            lambda rows: self._replacement_submission_event(rows, primary_generation) is not None
            or any(row.get("event") == "interruption_error" for row in rows),
            deadline,
            "replacement generation submission",
        )
        interruption_error = next(
            (row for row in events if row.get("event") == "interruption_error"),
            None,
        )
        if interruption_error is not None:
            raise RuntimeError(str(interruption_error.get("error", "interruption failed")))
        submission = self._replacement_submission_event(events, primary_generation)
        if submission is None or not isinstance(
            submission.get("replacement_generation_id"), int
        ):
            raise RuntimeError("replacement generation is missing")
        replacement_generation = int(submission["replacement_generation_id"])
        if replacement_generation == primary_generation:
            raise RuntimeError("replacement generation matches the primary generation")
        self._wait_for_event(
            offset,
            lambda event: event.get("event") == "silent_player_call"
            and event.get("generation_id") == replacement_generation,
            deadline,
            "replacement silent-player call",
        )
        return replacement_generation

    @staticmethod
    def _replacement_submission_event(
        events: tuple[dict[str, object], ...],
        primary_generation: int,
    ) -> dict[str, object] | None:
        return next(
            (
                event
                for event in events
                if event.get("event") == "interruption_submitted"
                and event.get("primary_generation_id") == primary_generation
            ),
            None,
        )

    def _wait_for_interrupt_completion(
        self,
        offset: int,
        primary_generation: int,
        replacement_generation: int,
        deadline: float,
    ) -> None:
        def complete(events: tuple[dict[str, object], ...]) -> bool:
            return (
                any(
                    event.get("event") == "clause_paused"
                    and event.get("generation_id") == primary_generation
                    for event in events
                )
                and any(
                    event.get("event") == "barge_in_committed"
                    and event.get("generation_id") == primary_generation
                    for event in events
                )
                and any(
                    event.get("event") == "generation_cancelled"
                    and event.get("expected_generation") == primary_generation
                    for event in events
                )
                and any(
                    event.get("event") == "generation_playback_drained"
                    and event.get("generation_id") == replacement_generation
                    for event in events
                )
                and any(
                    event.get("event") in _STALE_RELEASE_EVENTS
                    and event.get("generation_id") == primary_generation
                    for event in events
                )
            )

        self._wait_for_events(
            offset,
            complete,
            deadline,
            "interruption lifecycle",
        )

    def _active_generation(self) -> int:
        value = self._state.debug_snapshot()["values"].get("active_generation")
        if not isinstance(value, int):
            raise RuntimeError("utterance did not create a generation")
        return value

    def _call_before_deadline(
        self,
        action: Callable[[], None],
        deadline: float,
        label: str,
    ) -> None:
        completed = threading.Event()
        errors: list[BaseException] = []

        def run() -> None:
            try:
                action()
            except BaseException as error:
                errors.append(error)
            finally:
                completed.set()

        threading.Thread(
            target=run,
            name=f"voice-lab-{label.replace(' ', '-')}",
            daemon=True,
        ).start()
        if not completed.wait(timeout=self._remaining(deadline, label)):
            raise TimeoutError(f"timed out waiting for {label}")
        if errors:
            raise errors[0]

    def _wait_for_event(
        self,
        offset: int,
        predicate: Callable[[dict[str, object]], bool],
        deadline: float,
        label: str,
    ) -> dict[str, object]:
        events = self._wait_for_events(
            offset,
            lambda rows: any(predicate(row) for row in rows),
            deadline,
            label,
        )
        return next(row for row in events if predicate(row))

    def _wait_for_events(
        self,
        offset: int,
        predicate: Callable[[tuple[dict[str, object], ...]], bool],
        deadline: float,
        label: str,
    ) -> tuple[dict[str, object], ...]:
        initial_generation = self._active_generation()

        def failure(rows: tuple[dict[str, object], ...]) -> dict[str, object] | None:
            # Use telemetry's generation transitions: never take the State lock
            # while the telemetry condition is held, or fail a replacement on
            # a late error from its cancelled predecessor.
            generation = next(
                (row["active_generation"] for row in reversed(rows)
                 if row.get("event") == "state_values_updated" and "active_generation" in row),
                initial_generation,
            )
            return next((row for row in rows if row.get("event") == "conversation_error"
                         and row.get("generation_id") == generation), None)

        try:
            snapshot = self._telemetry.wait_for(
                lambda rows: failure(rows[offset:]) is not None or predicate(rows[offset:]),
                timeout_seconds=self._remaining(deadline, label),
            )
        except TimeoutError as error:
            raise TimeoutError(f"timed out waiting for {label}") from error
        events = tuple(snapshot[offset:])
        failed = failure(events)
        if failed is not None:
            raise RuntimeError(f"conversation failed while waiting for {label}: {failed.get('error', 'unknown error')}")
        return events

    def _remaining(self, deadline: float, label: str) -> float:
        remaining = deadline - self._dependencies.timeout_clock()
        if remaining <= 0.0:
            raise TimeoutError(f"timed out waiting for {label}")
        return remaining

    def _derive_metrics(
        self,
        trial: BaselineTrial,
        primary_item: CorpusItem,
        events: tuple[dict[str, object], ...],
        started_at: float,
        submission_perf_counter_ns: int,
        primary_player: dict[str, object],
        primary_generation: int,
        target_generation: int,
        replacement_generation: int | None,
    ) -> tuple[dict[str, object], set[str]]:
        metrics: dict[str, object] = {
            "playback_boundary": "silent_player_call",
            "primary_generation_id": primary_generation,
        }
        if replacement_generation is not None:
            metrics["replacement_generation_id"] = replacement_generation

        transcript_event = next(
            (
                event
                for event in events
                if event.get("event") == "transcript"
                and event.get("source") != "barge_in"
                and isinstance(event.get("transcript"), str)
            ),
            None,
        )
        if transcript_event is not None:
            transcript = str(transcript_event["transcript"])
            metrics["transcript"] = transcript
            metrics["word_error_rate"] = round(
                word_error_rate(primary_item.transcript, transcript),
                6,
            )

        clauses = [
            str(event["text"])
            for event in events
            if event.get("event") == "clause_started"
            and event.get("generation_id") == target_generation
            and isinstance(event.get("text"), str)
        ]
        if clauses:
            response = " ".join(clauses)
            metrics.update(
                response_text=response,
                response_characters=len(response),
                response_words=len(response.split()),
            )

        player_calls = [
            event
            for event in events
            if event.get("event") == "silent_player_call"
            and event.get("generation_id") == target_generation
            and event.get("frames_started") == 0
        ]
        rates = {
            int(event["sample_rate"])
            for event in player_calls
            if isinstance(event.get("sample_rate"), int)
            and not isinstance(event.get("sample_rate"), bool)
            and int(event["sample_rate"]) > 0
        }
        frame_values = [
            int(event["total_frames"])
            for event in player_calls
            if isinstance(event.get("total_frames"), int)
            and not isinstance(event.get("total_frames"), bool)
            and int(event["total_frames"]) >= 0
        ]
        synthesis = [
            event
            for event in events
            if event.get("event") == "synthesis_timing"
            and event.get("generation_id") == target_generation
        ]
        if len(rates) == 1 and len(frame_values) == len(player_calls) and player_calls:
            sample_rate = next(iter(rates))
            frames = sum(frame_values)
            audio_seconds = frames / sample_rate
            metrics.update(
                synthesized_frames=frames,
                synthesized_sample_rate=sample_rate,
                synthesized_audio_seconds=round(audio_seconds, 6),
            )
            synthesis_values = [
                float(event["synthesis_ms"])
                for event in synthesis
                if _is_number(event.get("synthesis_ms"))
            ]
            if (
                audio_seconds > 0.0
                and synthesis
                and len(synthesis_values) == len(player_calls)
            ):
                metrics["synthesized_rtf"] = round(
                    sum(synthesis_values) / 1000.0 / audio_seconds,
                    6,
                )

        transcription_ms = _first_numeric_state_value(events, "transcription_ms")
        if transcription_ms is not None:
            metrics["transcription_ms"] = transcription_ms
        llm_event = next(
            (
                event
                for event in events
                if event.get("event") == "llm_first_clause"
                and event.get("generation_id") == target_generation
                and _is_number(event.get("latency_ms"))
            ),
            None,
        )
        if llm_event is not None:
            metrics["llm_first_clause_ms"] = float(llm_event["latency_ms"])
        if synthesis:
            first_synthesis = synthesis[0]
            if _is_number(first_synthesis.get("worker_wait_ms")):
                metrics["tts_worker_wait_ms"] = float(first_synthesis["worker_wait_ms"])
            if _is_number(first_synthesis.get("synthesis_ms")):
                metrics["tts_first_synthesis_ms"] = float(first_synthesis["synthesis_ms"])

        player_perf_counter_ns = primary_player.get("player_perf_counter_ns")
        first_silent_player_wall_ns = primary_player.get("first_silent_player_wall_ns")
        if (
            primary_player.get("generation_id") == primary_generation
            and _is_int(submission_perf_counter_ns)
            and _is_int(player_perf_counter_ns)
            and _is_int(first_silent_player_wall_ns)
            and submission_perf_counter_ns >= 0
            and int(player_perf_counter_ns) >= submission_perf_counter_ns
            and int(first_silent_player_wall_ns) > 0
        ):
            metrics["submission_perf_counter_ns"] = submission_perf_counter_ns
            metrics["player_perf_counter_ns"] = int(player_perf_counter_ns)
            metrics["first_silent_player_wall_ns"] = int(first_silent_player_wall_ns)
            metrics["first_silent_player_ms"] = round(
                (int(player_perf_counter_ns) - submission_perf_counter_ns)
                / 1_000_000.0,
                3,
            )
        drain = next(
            (
                event
                for event in events
                if event.get("event") == "generation_playback_drained"
                and event.get("generation_id") == target_generation
                and _is_number(event.get("timestamp"))
            ),
            None,
        )
        if drain is not None:
            metrics["total_model_pipeline_ms"] = round(
                max(float(drain["timestamp"]) - started_at, 0.0) * 1000.0,
                3,
            )

        render_values = [
            float(event["duration_ms"])
            for event in events
            if event.get("event") == "render_tick_ms"
            and _is_number(event.get("duration_ms"))
        ]
        if render_values:
            metrics["render_p95_ms"] = nearest_rank(render_values, 95.0)
            metrics["render_missed_deadlines"] = sum(
                event.get("event") == "render_missed_deadline" for event in events
            )

        return metrics, REQUIRED_METRICS.difference(metrics)

    def _require_item(self, item_id: str) -> CorpusItem:
        try:
            return self._items[item_id]
        except KeyError as error:
            raise ValueError(f"unknown corpus audio id: {item_id}") from error

    def _interrupt_item(self, trial: BaselineTrial) -> CorpusItem:
        if trial.interrupt_audio_id is None or trial.interrupt_after_ms is None:
            raise ValueError("interrupt trial requires audio and offset")
        return self._require_item(trial.interrupt_audio_id)

    def _events_since(self, offset: int) -> tuple[dict[str, object], ...]:
        return tuple(self._telemetry.snapshot()[offset:])


def _first_numeric_state_value(
    events: tuple[dict[str, object], ...],
    name: str,
) -> float | None:
    for event in events:
        if event.get("event") == "state_values_updated" and _is_number(event.get(name)):
            return float(event[name])
    return None


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@contextmanager
def _redirect_worker_stdout(
    protocol_output: TextIO,
    diagnostic_output: TextIO,
):
    """Reserve a duplicated protocol handle and route Python/native fd 1 to stderr."""

    try:
        protocol_fd = protocol_output.fileno()
        diagnostic_fd = diagnostic_output.fileno()
    except (AttributeError, OSError, ValueError):
        with redirect_stdout(diagnostic_output):
            yield protocol_output
        return

    protocol_output.flush()
    diagnostic_output.flush()
    saved_stdout_fd: int | None = None
    dedicated_protocol_fd: int | None = None
    dedicated_protocol: TextIO | None = None
    redirected = False
    try:
        saved_stdout_fd = os.dup(1)
        dedicated_protocol_fd = os.dup(protocol_fd)
        encoding = getattr(protocol_output, "encoding", None) or "utf-8"
        errors = getattr(protocol_output, "errors", None) or "strict"
        dedicated_protocol = os.fdopen(
            dedicated_protocol_fd,
            "w",
            encoding=encoding,
            errors=errors,
            newline="\n",
        )
        dedicated_protocol_fd = None
        os.dup2(diagnostic_fd, 1)
        redirected = True
        with redirect_stdout(diagnostic_output):
            yield dedicated_protocol
    finally:
        try:
            if dedicated_protocol is not None:
                dedicated_protocol.flush()
        finally:
            try:
                if redirected and saved_stdout_fd is not None:
                    os.dup2(saved_stdout_fd, 1)
            finally:
                if saved_stdout_fd is not None:
                    os.close(saved_stdout_fd)
                if dedicated_protocol is not None:
                    dedicated_protocol.close()
                elif dedicated_protocol_fd is not None:
                    os.close(dedicated_protocol_fd)


def worker_main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    dependencies: SessionDependencies | None = None,
    timeout_seconds: float = _TRIAL_TIMEOUT_SECONDS,
) -> int:
    """Run the line-oriented child protocol while reserving stdout for JSON."""

    parser = argparse.ArgumentParser(prog="python -m voice_lab.session")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--phase", choices=("cold", "warm"), required=True)
    arguments = parser.parse_args(argv)
    input_stream = stdin or sys.stdin
    protocol_output = stdout or sys.stdout
    diagnostic_output = stderr or sys.stderr
    deps = dependencies or SessionDependencies.production()
    session: BenchmarkSession | None = None

    def emit(payload: dict[str, object]) -> None:
        protocol_output.write(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
            + "\n"
        )
        protocol_output.flush()

    with _redirect_worker_stdout(protocol_output, diagnostic_output) as protocol_output:
        try:
            config = deps.load_config()
            wake_variants = tuple(
                str(value)
                for value in config.get("audio", {}).get("wake_variants", ())
            )
            manifest = load_corpus_manifest(
                arguments.manifest,
                require_baseline=True,
                wake_variants=wake_variants,
            )
            assert manifest.baseline is not None
            trials = {
                trial.trial_id: trial
                for trial in getattr(manifest.baseline, arguments.phase)
            }
            telemetry = TelemetrySink(clock=deps.perf_counter)
            session = BenchmarkSession(
                config,
                manifest,
                telemetry,
                dependencies=deps,
            )
            session.start()
            emit({"event": "ready", "input_identity": session.input_identity})

            for raw_line in input_stream:
                try:
                    command = json.loads(raw_line)
                    if not isinstance(command, dict):
                        raise ValueError("command must be a JSON object")
                    command_name = command.get("command")
                    if command_name == "close":
                        session.close()
                        session = None
                        emit({"event": "closed"})
                        return 0
                    if command_name != "trial":
                        raise ValueError("unsupported command")
                    trial_id = command.get("trial_id")
                    if not isinstance(trial_id, str) or trial_id not in trials:
                        raise ValueError("trial_id is not registered for this phase")
                    result = session.run_trial(
                        trials[trial_id],
                        timeout_seconds=timeout_seconds,
                    )
                    emit({"event": "trial_result", "result": asdict(result)})
                except Exception as error:
                    emit({"event": "error", "error": str(error)})

            session.close()
            session = None
            emit({"event": "closed"})
            return 0
        except Exception as error:
            diagnostic_output.write(f"voice-lab worker failed: {error}\n")
            diagnostic_output.flush()
            return 1
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception as error:
                    diagnostic_output.write(f"voice-lab worker cleanup failed: {error}\n")
                    diagnostic_output.flush()


def main(argv: Sequence[str] | None = None) -> int:
    return worker_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
