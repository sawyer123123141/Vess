"""Production-graph Voice Lab session tests."""

from __future__ import annotations

from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import wave

import numpy as np

from brain.llm import TurnPlan
from state import State
from voice_lab.adapters import TelemetrySink
from voice_lab.corpus import BaselineTrial, load_corpus_manifest, read_wav
from voice_lab.metrics import validate_result
from voice_lab.session import (
    BenchmarkSession,
    SessionDependencies,
    worker_main,
)
from output.tts.base import SynthesisResult


class VoiceLabSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        _write_wav(self.root / "wake.wav", 0.1)
        _write_wav(self.root / "stop.wav", 0.2)
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(
            json.dumps(_manifest_payload()),
            encoding="utf-8",
        )
        self.config = _config()
        self.manifest = load_corpus_manifest(
            self.manifest_path,
            require_baseline=True,
            wake_variants=("hey vess",),
        )
        assert self.manifest.baseline is not None
        self.schedule = self.manifest.baseline

    def test_ordinary_trial_enters_audio_loop_and_finishes_on_matching_generation(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()

        result = session.run_trial(self.schedule.warm[10], timeout_seconds=1.0)
        session.close()

        self.assertEqual(graph.audio.utterance_ids, ["wake"])
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.metrics["response_text"], "Water cycles.")
        trial = self.schedule.warm[10]
        self.assertEqual(
            validate_result(json.loads(json.dumps(asdict(result))), trial.trial_id, trial.category),
            [],
        )
        self.assertEqual(result.metrics["playback_boundary"], "silent_player_call")
        self.assertEqual(result.metrics["synthesized_frames"], 2400)
        self.assertEqual(result.metrics["synthesized_sample_rate"], 24_000)
        self.assertEqual(result.metrics["synthesized_audio_seconds"], 0.1)
        self.assertEqual(result.metrics["primary_generation_id"], 1)
        self.assertIn("submission_perf_counter_ns", result.metrics)
        self.assertIn("player_perf_counter_ns", result.metrics)
        self.assertIn("first_silent_player_wall_ns", result.metrics)
        submission_ns = result.metrics["submission_perf_counter_ns"]
        player_ns = result.metrics["player_perf_counter_ns"]
        wall_ns = result.metrics["first_silent_player_wall_ns"]
        self.assertIsInstance(submission_ns, int)
        self.assertIsInstance(player_ns, int)
        self.assertIsInstance(wall_ns, int)
        self.assertLessEqual(submission_ns, player_ns)
        self.assertGreater(wall_ns, 0)
        self.assertEqual(
            result.metrics["first_silent_player_ms"],
            round((player_ns - submission_ns) / 1_000_000.0, 3),
        )

    def test_multi_clause_trial_does_not_finish_until_generation_playback_drains(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry, hold_drain=True, response="First. Second.")
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()
        results = []
        runner = threading.Thread(
            target=lambda: results.append(
                session.run_trial(self.schedule.warm[20], timeout_seconds=1.0)
            )
        )
        runner.start()
        self.assertTrue(graph.first_player_call.wait(timeout=0.5))

        self.assertTrue(runner.is_alive())
        graph.release_drain.set()
        runner.join(timeout=0.5)
        session.close()

        self.assertFalse(runner.is_alive())
        self.assertEqual(results[0].status, "completed")
        self.assertEqual(results[0].metrics["response_text"], "First. Second.")

    def test_interruption_offset_begins_at_player_call_and_uses_production_boundaries(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()
        trial = BaselineTrial(
            "interrupt-check",
            "wake",
            "interrupt",
            interrupt_audio_id="stop",
            interrupt_after_ms=30.0,
        )

        result = session.run_trial(trial, timeout_seconds=1.0)
        session.close()

        self.assertEqual(result.status, "completed")
        self.assertEqual(graph.audio.utterance_ids, ["wake", "stop"])
        self.assertEqual(graph.calls[:2], ["on_candidate", "handle_barge_in_utterance"])
        self.assertGreaterEqual(
            graph.candidate_at - graph.primary_player_at,
            0.02,
        )
        self.assertLess(graph.candidate_at - graph.primary_player_at, 0.08)
        self.assertEqual(result.metrics["primary_generation_id"], 1)
        self.assertEqual(result.metrics["replacement_generation_id"], 3)
        names = [event["event"] for event in result.events]
        self.assertIn("clause_paused", names)
        self.assertIn("barge_in_committed", names)
        self.assertIn("generation_cancelled", names)
        self.assertIn("stale_tts_skipped", names)

    def test_delayed_player_observation_uses_remaining_registered_offset(self) -> None:
        telemetry = DelayedObservationTelemetry(delay_seconds=0.06)
        graph = FakeVoiceGraph(telemetry)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()
        trial = BaselineTrial(
            "interrupt-delayed-observation",
            "wake",
            "interrupt",
            interrupt_audio_id="stop",
            interrupt_after_ms=100.0,
        )

        result = session.run_trial(trial, timeout_seconds=1.0)
        session.close()

        observed_offset = graph.candidate_at - graph.primary_player_at
        self.assertEqual(result.status, "completed", result.error)
        self.assertGreaterEqual(observed_offset, 0.08)
        self.assertLess(observed_offset, 0.14)

    def test_stale_primary_playback_does_not_satisfy_replacement_completion(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry, hold_replacement=True)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()
        trial = BaselineTrial(
            "interrupt-stale",
            "wake",
            "interrupt",
            interrupt_audio_id="stop",
            interrupt_after_ms=10.0,
        )
        results = []
        runner = threading.Thread(
            target=lambda: results.append(session.run_trial(trial, timeout_seconds=1.0))
        )
        runner.start()
        self.assertTrue(graph.stale_drain_emitted.wait(timeout=0.5))

        self.assertTrue(runner.is_alive())
        graph.release_replacement.set()
        runner.join(timeout=0.5)
        session.close()

        self.assertFalse(runner.is_alive())
        self.assertEqual(results[0].status, "completed")
        self.assertEqual(results[0].metrics["replacement_generation_id"], 3)

    def test_wrong_generation_interruption_events_cannot_satisfy_completion(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry, wrong_generation_distractors=True)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()
        trial = BaselineTrial(
            "interrupt-wrong-generation",
            "wake",
            "interrupt",
            interrupt_audio_id="stop",
            interrupt_after_ms=10.0,
        )
        results = []
        runner = threading.Thread(
            target=lambda: results.append(session.run_trial(trial, timeout_seconds=1.0))
        )
        runner.start()
        self.assertTrue(graph.distractors_emitted.wait(timeout=0.5))
        time.sleep(0.08)
        still_waiting = runner.is_alive()

        graph.release_correct_events.set()
        runner.join(timeout=0.5)
        session.close()

        self.assertTrue(still_waiting)
        self.assertFalse(runner.is_alive())
        self.assertEqual(results[0].status, "completed", results[0].error)
        self.assertEqual(results[0].metrics["replacement_generation_id"], 3)

    def test_trial_timeout_is_finite_and_returns_failed_result(self) -> None:
        telemetry = RecordingTelemetry()
        graph = FakeVoiceGraph(telemetry, omit_drain=True)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()
        started = time.perf_counter()

        result = session.run_trial(self.schedule.warm[10], timeout_seconds=0.03)
        elapsed = time.perf_counter() - started
        session.close()

        self.assertEqual(result.status, "failed")
        self.assertIn("timed out", result.error or "")
        self.assertLess(elapsed, 0.5)
        self.assertTrue(telemetry.wait_timeouts)
        self.assertTrue(all(0.0 < value <= 0.031 for value in telemetry.wait_timeouts))

    def test_terminal_conversation_error_ends_wait_with_original_reason(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry)
        def fail(generation_id, response, **kwargs):
            graph.state.update_debug(active_generation=generation_id)
            graph.state.record_debug("conversation_error", generation_id=generation_id,
                                     error="Ollama response headers: timed out")
        graph.emit_generation = fail
        session = BenchmarkSession(self.config, self.manifest, telemetry,
                                   dependencies=fake_dependencies(graph))
        self.addCleanup(session.close)
        session.start()
        started = time.perf_counter()
        result = session.run_trial(self.schedule.warm[10], timeout_seconds=1.0)
        self.assertEqual(result.status, "failed")
        self.assertIn("Ollama response headers: timed out", result.error)
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertTrue(any(row["event"] == "conversation_error" for row in result.events))

    def test_stale_conversation_error_does_not_fail_current_generation(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry)
        original = graph.emit_generation
        def emit(generation_id, response, **kwargs):
            graph.state.record_debug("conversation_error", generation_id=999, error="old timeout")
            original(generation_id, response, **kwargs)
        graph.emit_generation = emit
        session = BenchmarkSession(self.config, self.manifest, telemetry,
                                   dependencies=fake_dependencies(graph))
        self.addCleanup(session.close)
        session.start()
        result = session.run_trial(self.schedule.warm[10], timeout_seconds=1.0)
        self.assertEqual(result.status, "completed", result.error)

    def test_warm_latency_starts_after_wav_decode_at_utterance_submission(self) -> None:
        clock = ManualClock()
        telemetry = TelemetrySink(clock=clock)
        graph = FakeVoiceGraph(telemetry)
        dependencies = replace(
            fake_dependencies(graph),
            perf_counter=clock,
        )
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=dependencies,
        )
        session.start()

        def slow_decode(item, **kwargs):
            samples = read_wav(item, **kwargs)
            clock.advance(0.5)
            return samples

        with mock.patch("voice_lab.session.read_wav", side_effect=slow_decode):
            result = session.run_trial(self.schedule.warm[10], timeout_seconds=1.0)
        session.close()

        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(result.metrics["first_silent_player_ms"], 0.0)

    def test_missing_required_metric_fails_instead_of_inventing_zero(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry, omit_synthesis_timing=True)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()

        result = session.run_trial(self.schedule.warm[10], timeout_seconds=1.0)
        session.close()

        self.assertEqual(result.status, "failed")
        self.assertIn("tts_worker_wait_ms", result.error or "")
        self.assertNotIn("tts_worker_wait_ms", result.metrics)
        self.assertNotIn("synthesized_rtf", result.metrics)

    def test_negative_raw_player_timing_pair_fails_the_trial(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry)
        dependencies = replace(
            fake_dependencies(graph),
            perf_counter_ns=SequenceClockNs(200_000_000, 100_000_000),
            wall_clock_ns=lambda: 1_700_000_000_000_000_000,
        )
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=dependencies,
        )
        session.start()

        result = session.run_trial(self.schedule.warm[10], timeout_seconds=1.0)
        session.close()

        self.assertEqual(result.status, "failed")
        self.assertIn("submission_perf_counter_ns", result.error or "")
        self.assertIn("player_perf_counter_ns", result.error or "")
        self.assertNotIn("first_silent_player_ms", result.metrics)

    def test_missing_raw_player_timing_pair_fails_the_trial(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()
        graph.telemetry = telemetry

        result = session.run_trial(self.schedule.warm[10], timeout_seconds=1.0)
        session.close()

        self.assertEqual(result.status, "failed")
        self.assertIn("first_silent_player_wall_ns", result.error or "")
        self.assertNotIn("first_silent_player_ms", result.metrics)

    def test_start_avoids_audio_hardware_and_acknowledgement_and_close_is_ordered(self) -> None:
        telemetry = TelemetrySink()
        order: list[str] = []
        graph = FakeVoiceGraph(telemetry, close_order=order)
        dependencies = fake_dependencies(graph)
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=dependencies,
        )
        fake_probe = FakeRenderProbe(order)

        with mock.patch("voice_lab.session.RenderProbe", return_value=fake_probe):
            session.start()
            session.close()

        self.assertEqual(graph.voice.starts, 1)
        self.assertEqual(graph.conversation.starts, 1)
        self.assertEqual(graph.audio.starts, 0)
        self.assertEqual(graph.voice.acknowledgement_prepares, 0)
        self.assertEqual(order, ["render", "runtime"])

    def test_runtime_shutdown_wait_is_bounded(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry)
        graph.close_release = threading.Event()
        session = BenchmarkSession(
            self.config,
            self.manifest,
            telemetry,
            dependencies=fake_dependencies(graph),
        )
        session.start()
        started = time.perf_counter()

        with (
            mock.patch("voice_lab.session._SHUTDOWN_TIMEOUT_SECONDS", 0.02),
            self.assertRaisesRegex(TimeoutError, "voice runtime did not close"),
        ):
            session.close()

        self.assertLess(time.perf_counter() - started, 0.5)
        graph.close_release.set()

    def test_worker_stdout_contains_only_protocol_json(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry, print_on_start=True)
        dependencies = fake_dependencies(graph)
        stdin = io.StringIO(
            json.dumps({"command": "trial", "trial_id": "ordinary-01"})
            + "\n"
            + json.dumps({"command": "close"})
            + "\n"
        )
        stdout = io.StringIO()
        stderr = io.StringIO()

        exit_code = worker_main(
            ["--worker", "--manifest", str(self.manifest_path), "--phase", "warm"],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            dependencies=dependencies,
            timeout_seconds=1.0,
        )

        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(exit_code, 0)
        self.assertEqual([row["event"] for row in rows], ["ready", "trial_result", "closed"])
        self.assertEqual(rows[1]["result"]["status"], "completed")
        worker_metrics = rows[1]["result"]["metrics"]
        self.assertIn("submission_perf_counter_ns", worker_metrics)
        self.assertIn("player_perf_counter_ns", worker_metrics)
        self.assertIn("first_silent_player_wall_ns", worker_metrics)
        self.assertNotIn("incidental model output", stdout.getvalue())
        self.assertIn("incidental model output", stderr.getvalue())

    def test_worker_redirects_native_descriptor_one_output_away_from_protocol(self) -> None:
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry, native_write_on_start=True)
        dependencies = fake_dependencies(graph)
        stdin = io.StringIO(json.dumps({"command": "close"}) + "\n")

        with (
            tempfile.TemporaryFile(mode="w+b") as protocol_raw,
            tempfile.TemporaryFile(mode="w+b") as diagnostic_raw,
        ):
            saved_stdout_fd = os.dup(1)
            protocol = os.fdopen(
                os.dup(protocol_raw.fileno()),
                "w",
                encoding="utf-8",
                newline="\n",
            )
            diagnostic = os.fdopen(
                os.dup(diagnostic_raw.fileno()),
                "w",
                encoding="utf-8",
                newline="\n",
            )
            try:
                sys.stdout.flush()
                os.dup2(protocol_raw.fileno(), 1)
                exit_code = worker_main(
                    [
                        "--worker",
                        "--manifest",
                        str(self.manifest_path),
                        "--phase",
                        "warm",
                    ],
                    stdin=stdin,
                    stdout=protocol,
                    stderr=diagnostic,
                    dependencies=dependencies,
                    timeout_seconds=1.0,
                )
                protocol.flush()
                diagnostic.flush()
                os.write(1, b"restored stdout\n")
            finally:
                os.dup2(saved_stdout_fd, 1)
                os.close(saved_stdout_fd)
                protocol.close()
                diagnostic.close()

            protocol_raw.seek(0)
            protocol_lines = protocol_raw.read().decode("utf-8").splitlines()
            diagnostic_raw.seek(0)
            diagnostic_text = diagnostic_raw.read().decode("utf-8")

        self.assertEqual(exit_code, 0)
        self.assertEqual(protocol_lines[-1], "restored stdout")
        worker_lines = protocol_lines[:-1]
        self.assertTrue(all(line.startswith("{") for line in worker_lines))
        rows = [json.loads(line) for line in worker_lines]
        self.assertEqual([row["event"] for row in rows], ["ready", "closed"])
        self.assertIn("native model output", diagnostic_text)


class ProductionSessionDependenciesTests(unittest.TestCase):
    def test_production_builder_injects_one_transcriber_and_headless_player(self) -> None:
        telemetry = TelemetrySink()
        dependencies = SessionDependencies.production()
        captured: dict[str, object] = {}
        transcriber = lambda _samples: "Hey Vess test"
        fake_runtime = object()

        def fake_build(config, moods, performances, state, event_log, **kwargs):
            captured.update(kwargs)
            audio = kwargs["audio_factory"](
                config,
                state,
                event_log,
                lambda _text: None,
            )
            player = kwargs["player_factory"](render_callback=lambda _block: None)
            captured["audio"] = audio
            captured["player"] = player
            return fake_runtime

        with (
            mock.patch("perception.audio._make_transcriber", return_value=transcriber) as make,
            mock.patch("main._build_voice_runtime", side_effect=fake_build),
        ):
            made_transcriber = dependencies.make_transcriber(_config())
            runtime = dependencies.build_voice_runtime(
                _config(),
                {"neutral": {}},
                {},
                State(),
                NullLog(),
                made_transcriber,
                object(),
                telemetry,
            )

        self.assertIs(runtime, fake_runtime)
        self.assertIs(captured["audio"]._transcribe, transcriber)
        self.assertEqual(captured["player"].__class__.__name__, "SilentRealtimePlayer")
        self.assertIsNone(captured["durable_memory"])
        self.assertIsNone(captured["command_registry"])
        make.assert_called_once()

    def test_fake_models_execute_through_the_real_production_voice_graph(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        _write_wav(root / "wake.wav", 0.1)
        _write_wav(root / "stop.wav", 0.2)
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(_manifest_payload()), encoding="utf-8")
        manifest = load_corpus_manifest(
            manifest_path,
            require_baseline=True,
            wake_variants=("hey vess",),
        )
        assert manifest.baseline is not None
        dependencies = replace(
            SessionDependencies.production(),
            load_config=lambda: _config(),
            load_moods=lambda: {"neutral": {}},
            load_performances=lambda: {},
            make_transcriber=lambda _config: lambda _samples: "Hey Vess explain rain",
            make_ollama_client=FakeOllamaClient,
            make_animator=lambda _moods, _performances: FakeAnimator(),
        )
        telemetry = TelemetrySink()
        session = BenchmarkSession(
            _config(),
            manifest,
            telemetry,
            dependencies=dependencies,
        )

        with mock.patch("output.tts.factory.create_tts_engine", return_value=FakeTtsEngine()):
            session.start()
            result = session.run_trial(manifest.baseline.warm[10], timeout_seconds=1.0)
            session.close()

        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(result.metrics["response_text"], "Water cycles.")
        trial = manifest.baseline.warm[10]
        self.assertEqual(
            validate_result(json.loads(json.dumps(asdict(result))), trial.trial_id, trial.category),
            [],
        )
        self.assertEqual(
            [turn.assistant for turn in session._state.conversation_turns],
            ["Water cycles."],
        )
        self.assertTrue(
            any(event["event"] == "generation_playback_drained" for event in result.events)
        )

    def test_fake_models_interrupt_through_the_real_production_voice_graph(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        _write_wav(root / "wake.wav", 0.1)
        _write_wav(root / "stop.wav", 0.2)
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(_manifest_payload()), encoding="utf-8")
        manifest = load_corpus_manifest(
            manifest_path,
            require_baseline=True,
            wake_variants=("hey vess",),
        )
        assert manifest.baseline is not None
        dependencies = replace(
            SessionDependencies.production(),
            load_config=lambda: _config(),
            load_moods=lambda: {"neutral": {}},
            load_performances=lambda: {},
            make_transcriber=lambda _config: lambda samples: (
                "Stop" if float(np.mean(samples)) > 0.15 else "Hey Vess explain rain"
            ),
            make_ollama_client=InterruptingFakeOllamaClient,
            make_animator=lambda _moods, _performances: FakeAnimator(),
        )
        telemetry = TelemetrySink()
        session = BenchmarkSession(
            _config(),
            manifest,
            telemetry,
            dependencies=dependencies,
        )

        with mock.patch("output.tts.factory.create_tts_engine", return_value=FakeTtsEngine()):
            session.start()
            result = session.run_trial(manifest.baseline.warm[25], timeout_seconds=2.0)
            session.close()

        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(result.metrics["response_text"], "Okay.")
        trial = manifest.baseline.warm[25]
        self.assertEqual(
            validate_result(json.loads(json.dumps(asdict(result))), trial.trial_id, trial.category),
            [],
        )
        self.assertNotEqual(
            result.metrics["primary_generation_id"],
            result.metrics["replacement_generation_id"],
        )
        names = [event["event"] for event in result.events]
        self.assertIn("clause_paused", names)
        self.assertIn("stale_tts_skipped", names)


class RecordingTelemetry(TelemetrySink):
    def __init__(self) -> None:
        super().__init__()
        self.wait_timeouts: list[float] = []

    def wait_for(self, predicate, timeout_seconds):
        self.wait_timeouts.append(timeout_seconds)
        return super().wait_for(predicate, timeout_seconds)


class DelayedObservationTelemetry(TelemetrySink):
    def __init__(self, *, delay_seconds: float) -> None:
        super().__init__()
        self.delay_seconds = delay_seconds
        self.delayed = False

    def wait_for(self, predicate, timeout_seconds):
        events = super().wait_for(predicate, timeout_seconds)
        if not self.delayed and any(
            event.get("event") == "silent_player_call" for event in events
        ):
            self.delayed = True
            time.sleep(self.delay_seconds)
        return events


class ManualClock:
    def __init__(self) -> None:
        self.value = 100.0
        self.lock = threading.Lock()

    def __call__(self) -> float:
        with self.lock:
            return self.value

    def advance(self, seconds: float) -> None:
        with self.lock:
            self.value += seconds


class SequenceClockNs:
    def __init__(self, *values: int) -> None:
        self.values = list(values)
        self.lock = threading.Lock()

    def __call__(self) -> int:
        with self.lock:
            if len(self.values) > 1:
                return self.values.pop(0)
            return self.values[0]


class FakeVoiceGraph:
    def __init__(
        self,
        telemetry: TelemetrySink,
        *,
        response: str = "Water cycles.",
        hold_drain: bool = False,
        hold_replacement: bool = False,
        omit_drain: bool = False,
        omit_synthesis_timing: bool = False,
        wrong_generation_distractors: bool = False,
        close_order: list[str] | None = None,
        print_on_start: bool = False,
        native_write_on_start: bool = False,
    ) -> None:
        self.telemetry = telemetry
        self.response = response
        self.hold_drain = hold_drain
        self.hold_replacement = hold_replacement
        self.omit_drain = omit_drain
        self.omit_synthesis_timing = omit_synthesis_timing
        self.wrong_generation_distractors = wrong_generation_distractors
        self.close_order = close_order
        self.print_on_start = print_on_start
        self.native_write_on_start = native_write_on_start
        self.close_release: threading.Event | None = None
        self.release_drain = threading.Event()
        self.release_replacement = threading.Event()
        self.first_player_call = threading.Event()
        self.stale_drain_emitted = threading.Event()
        self.distractors_emitted = threading.Event()
        self.release_correct_events = threading.Event()
        self.calls: list[str] = []
        self.primary_player_at = 0.0
        self.candidate_at = 0.0
        self.state = None
        self.voice = FakeVoice(self)
        self.conversation = FakeConversation()
        self.coordinator = FakeCoordinator(self)
        self.audio = FakeAudio(self)

    def build(
        self,
        _config,
        _moods,
        _performances,
        state,
        _event_log,
        _transcriber,
        _client,
        _telemetry,
    ):
        self.state = state
        self.telemetry = _telemetry
        return self

    def close(self) -> None:
        if self.close_release is not None:
            self.close_release.wait(timeout=0.5)
        if self.close_order is not None:
            self.close_order.append("runtime")

    def emit_generation(self, generation_id: int, response: str, *, replacement: bool = False) -> None:
        assert self.state is not None
        self.state.update_debug(
            active_generation=generation_id,
            transcription_ms=12.5,
            llm_first_clause_ms=22.5,
            tts_worker_wait_ms=None,
            tts_first_synthesis_ms=None,
        )
        clauses = ["First.", "Second."] if response == "First. Second." else [response]
        for index, clause in enumerate(clauses):
            if index == 0:
                self.state.record_debug(
                    "llm_first_clause",
                    generation_id=generation_id,
                    clause=clause,
                    latency_ms=22.5,
                )
            if not self.omit_synthesis_timing:
                self.telemetry.record(
                    "synthesis_timing",
                    generation_id=generation_id,
                    text=clause,
                    worker_wait_ms=3.5,
                    synthesis_ms=10.0,
                )
            self.telemetry.record(
                "clause_started",
                generation_id=generation_id,
                text=clause,
            )
            self.telemetry.record(
                "silent_player_call",
                generation_id=generation_id,
                frames_started=0,
                total_frames=2400,
                sample_rate=24_000,
            )
            if generation_id == 1 and index == 0:
                self.primary_player_at = time.perf_counter()
                self.first_player_call.set()
        if replacement and self.hold_replacement:
            self.telemetry.record(
                "silent_player_call",
                generation_id=1,
                frames_started=0,
                total_frames=2400,
                sample_rate=24_000,
            )
            self.telemetry.record("generation_playback_drained", generation_id=1)
            self.stale_drain_emitted.set()
            self.release_replacement.wait(timeout=0.5)
        if self.hold_drain and not replacement:
            self.release_drain.wait(timeout=0.5)
        if not self.omit_drain:
            self.telemetry.record(
                "generation_playback_drained",
                generation_id=generation_id,
            )


class FakeVoice:
    def __init__(self, graph: FakeVoiceGraph) -> None:
        self.graph = graph
        self.starts = 0
        self.acknowledgement_prepares = 0

    def start(self) -> None:
        self.starts += 1
        if self.graph.print_on_start:
            print("incidental model output")
        if self.graph.native_write_on_start:
            os.write(1, b"native model output\n")

    def prepare_acknowledgement(self) -> None:
        self.acknowledgement_prepares += 1


class FakeConversation:
    def __init__(self) -> None:
        self.starts = 0

    def start(self) -> None:
        self.starts += 1


class FakeCoordinator:
    def __init__(self, graph: FakeVoiceGraph) -> None:
        self.graph = graph

    def on_candidate(self) -> bool:
        self.graph.calls.append("on_candidate")
        self.graph.candidate_at = time.perf_counter()
        self.graph.telemetry.record("clause_paused", generation_id=1)
        return True

    def on_utterance_queued_for_transcription(self) -> None:
        return None


class FakeAudio:
    def __init__(self, graph: FakeVoiceGraph) -> None:
        self.graph = graph
        self.starts = 0
        self.utterance_ids: list[str] = []

    def start(self) -> None:
        self.starts += 1

    def handle_utterance(self, samples, *, speech_ended_at, utterance_finalized_at) -> None:
        self.utterance_ids.append(_sample_id(samples))
        assert self.graph.state is not None
        self.graph.state.record_debug("transcript", transcript="Hey Vess explain rain")
        threading.Thread(
            target=lambda: self.graph.emit_generation(1, self.graph.response),
            daemon=True,
        ).start()

    def handle_barge_in_utterance(
        self,
        samples,
        *,
        speech_ended_at,
        utterance_finalized_at,
    ) -> None:
        self.graph.calls.append("handle_barge_in_utterance")
        self.utterance_ids.append(_sample_id(samples))
        assert self.graph.state is not None
        self.graph.state.record_debug("transcript", transcript="Stop", source="barge_in")
        if self.graph.wrong_generation_distractors:
            self.graph.telemetry.record(
                "generation_cancelled",
                expected_generation=1,
                replacement_generation=2,
                reason="barge_in",
            )
            self.graph.telemetry.record(
                "barge_in_committed",
                generation_id=999,
                generation_cancelled=True,
                transcript="wrong",
            )
            self.graph.telemetry.record(
                "stale_tts_skipped",
                generation_id=999,
                stage="prepared",
            )
            self.graph.emit_generation(999, "Wrong.")
            self.graph.distractors_emitted.set()
            self.graph.release_correct_events.wait(timeout=0.5)
            self.graph.state.update_debug(active_generation=3)
            self.graph.telemetry.record(
                "barge_in_committed",
                generation_id=1,
                generation_cancelled=True,
                transcript="Stop",
            )
            self.graph.telemetry.record(
                "stale_tts_skipped",
                generation_id=1,
                stage="prepared",
            )
            threading.Thread(
                target=lambda: self.graph.emit_generation(3, "Okay.", replacement=True),
                daemon=True,
            ).start()
            return
        self.graph.state.update_debug(active_generation=3)
        self.graph.telemetry.record(
            "barge_in_committed",
            generation_id=1,
            generation_cancelled=True,
            transcript="Stop",
        )
        self.graph.telemetry.record(
            "generation_cancelled",
            expected_generation=1,
            replacement_generation=2,
            reason="barge_in",
        )
        self.graph.telemetry.record("stale_tts_skipped", generation_id=1, stage="prepared")
        threading.Thread(
            target=lambda: self.graph.emit_generation(3, "Okay.", replacement=True),
            daemon=True,
        ).start()


class FakeAnimator:
    def tick(self, _state, _dt) -> None:
        return None


class FakeRenderProbe:
    def __init__(self, order: list[str]) -> None:
        self.order = order

    def start(self) -> None:
        return None

    def stop(self) -> None:
        self.order.append("render")


class NullLog:
    def append(self, _event_type: str, _payload: dict[str, object]) -> None:
        return None


class FakeOllamaClient:
    def stream(self, _prompt, _config):
        yield "Water cycles."

    def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
        return TurnPlan("neutral", False, None)


class InterruptingFakeOllamaClient(FakeOllamaClient):
    def stream(self, prompt, _config):
        if prompt.rstrip().endswith("Stop"):
            yield "Okay."
        else:
            yield "Water cycles through clouds and rain."


class FakeTtsEngine:
    def synthesize(self, _text, _performance, *, style=None):
        return SynthesisResult(np.ones(2400, dtype=np.float32), 24_000)

    def synthesize_cancellable(
        self,
        text,
        performance,
        should_cancel,
        *,
        style=None,
    ):
        if should_cancel():
            raise AssertionError("ordinary generation unexpectedly became stale")
        return self.synthesize(text, performance, style=style)


def fake_dependencies(graph: FakeVoiceGraph) -> SessionDependencies:
    return SessionDependencies(
        load_config=lambda: _config(),
        load_moods=lambda: {"neutral": {}},
        load_performances=lambda: {},
        make_transcriber=lambda _config: object(),
        make_ollama_client=lambda: object(),
        build_voice_runtime=graph.build,
        make_animator=lambda _moods, _performances: FakeAnimator(),
    )


def _sample_id(samples: np.ndarray) -> str:
    return "stop" if float(np.mean(samples)) > 0.15 else "wake"


def _write_wav(path: Path, value: float) -> None:
    samples = np.full(160, round(value * 32768), dtype="<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(samples.tobytes())


def _config() -> dict[str, object]:
    return {
        "audio": {
            "sample_rate": 16_000,
            "wake_variants": ["hey vess"],
            "wake_max_distance": 2,
        },
        "barge_in": {
            "enabled": True,
            "pause_after_speech_seconds": 0.25,
            "false_interruption_timeout_seconds": 1.0,
            "max_interruption_decision_seconds": 1.0,
            "preprocessor": "passthrough",
        },
        "voice": {"sample_rate": 24_000},
    }


def _manifest_payload() -> dict[str, object]:
    warm: list[dict[str, object]] = [
        {"trial_id": f"direct-{index:02}", "audio_id": "wake", "category": "direct"}
        for index in range(1, 11)
    ]
    warm.extend(
        {"trial_id": f"ordinary-{index:02}", "audio_id": "wake", "category": "ordinary"}
        for index in range(1, 11)
    )
    warm.extend(
        {"trial_id": f"multi-{index:02}", "audio_id": "wake", "category": "multi_clause"}
        for index in range(1, 6)
    )
    warm.extend(
        {
            "trial_id": f"interrupt-{index:02}",
            "audio_id": "wake",
            "category": "interrupt",
            "interrupt_audio_id": "stop",
            "interrupt_after_ms": 10.0,
        }
        for index in range(1, 6)
    )
    return {
        "items": [
            {"id": "wake", "audio": "wake.wav", "transcript": "Hey Vess explain rain"},
            {"id": "stop", "audio": "stop.wav", "transcript": "Stop"},
        ],
        "baseline": {
            "protocol_version": 1,
            "cold": [
                {"trial_id": f"cold-{index:02}", "audio_id": "wake", "category": "ordinary"}
                for index in range(1, 6)
            ],
            "warm": warm,
        },
    }


if __name__ == "__main__":
    unittest.main()
