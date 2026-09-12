"""Serialized speech-output behavior."""

import time
import threading
import unittest

import numpy as np

from output.tts.base import SynthesisResult
from output.voice import VoiceOutput
from performance import PerformanceCue
from state import State
from tests.tts_fakes import FakeTTSEngine
from voice_style import VocalStyle, VoiceStyleResolver


CONFIG = {
    "voice": {
        "name": "af_heart",
        "sample_rate": 24_000,
    }
}


class VoiceOutputTests(unittest.TestCase):
    def test_startup_becomes_ready_only_after_acknowledgement_prewarm(self) -> None:
        synthesis_started = threading.Event()
        release_synthesis = threading.Event()

        def synthesize(text, performance):
            synthesis_started.set()
            release_synthesis.wait(timeout=1.0)
            return SynthesisResult(np.ones(20, dtype=np.float32), 24_000)

        state = State()
        voice = VoiceOutput(
            CONFIG,
            state,
            RecordingLog(),
            engine=FakeTTSEngine(synthesize),
            play=lambda audio, sample_rate: None,
        )

        voice.begin_startup()
        voice.start()
        voice.prepare_acknowledgement()
        self.assertTrue(synthesis_started.wait(timeout=0.5))
        self.assertFalse(state.ready)

        release_synthesis.set()
        voice.close()

        self.assertTrue(state.ready)
        self.assertEqual(state.debug_snapshot()["values"]["startup_stage"], "ready")
        self.assertIn(
            "voice_ready",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_enqueue_snapshots_mood_style_before_worker_synthesis(self) -> None:
        class StyleEngine:
            def __init__(self) -> None:
                self.styles: list[VocalStyle | None] = []

            def synthesize(
                self,
                text: str,
                performance: PerformanceCue,
                *,
                style: VocalStyle | None = None,
            ) -> SynthesisResult:
                self.styles.append(style)
                return SynthesisResult(np.ones(1, dtype=np.float32), 24_000)

        moods = {
            "neutral": {"voice": {}},
            "sad": {"voice": {
                "temperature": 0.6,
                "top_p": 0.85,
                "top_k": 450,
                "repetition_penalty": 1.25,
            }},
            "happy": {"voice": {
                "temperature": 1.0,
                "top_p": 0.98,
                "top_k": 1000,
                "repetition_penalty": 1.15,
            }},
        }
        performances = {
            "neutral": {"voice": {}},
            "sympathetic": {"voice": {
                "temperature_delta": -0.16,
                "top_p_delta": -0.08,
                "top_k_delta": -450,
                "repetition_penalty_delta": 0.04,
            }},
        }
        engine = StyleEngine()
        state = State(mood="sad")
        voice = VoiceOutput(
            CONFIG,
            state,
            RecordingLog(),
            engine=engine,
            style_resolver=VoiceStyleResolver(moods, performances),
            play=lambda audio, sample_rate: None,
        )

        voice.begin_generation(1)
        voice.enqueue(
            "I hear you.",
            generation_id=1,
            performance=PerformanceCue("sympathetic", 0.5),
        )
        with state.locked():
            state.mood = "happy"
        voice.start()
        voice.close()

        self.assertEqual(engine.styles, [VocalStyle(0.52, 0.81, 225, 1.27)])

    def test_voice_plays_in_order_and_clears_speaking(self) -> None:
        played: list[int] = []
        state = State()
        engine = FakeTTSEngine(
            lambda text, performance: SynthesisResult(
                np.array([len(text)], dtype=np.float32),
                24_000,
            )
        )
        voice = VoiceOutput(
            CONFIG,
            state,
            RecordingLog(),
            engine=engine,
            play=lambda audio, _: played.append(int(audio[0])),
        )

        started = time.time()
        voice.start()
        voice.enqueue("one")
        voice.enqueue("four")
        voice.close()

        self.assertEqual(played, [3, 4])
        self.assertFalse(state.speaking)
        self.assertGreaterEqual(state.last_spoke, started)
        self.assertEqual(
            [
                event["event"]
                for event in state.debug_snapshot()["events"]
                if event["event"].startswith("tts_")
            ],
            [
                "tts_started",
                "tts_playback_started",
                "tts_complete",
                "tts_started",
                "tts_playback_started",
                "tts_complete",
            ],
        )

    def test_engine_sample_rate_and_performance_reach_voice_pipeline(self) -> None:
        played_rates: list[int] = []
        cue = PerformanceCue("playful", 0.65)
        engine = FakeTTSEngine(sample_rate=16_000)
        voice = VoiceOutput(
            CONFIG,
            State(),
            RecordingLog(),
            engine=engine,
            play=lambda audio, sample_rate: played_rates.append(sample_rate),
        )

        voice.start()
        voice.enqueue("hello", performance=cue)
        voice.close()

        self.assertEqual(played_rates, [16_000])
        self.assertEqual(engine.calls, [("hello", cue)])

    def test_debug_records_standard_chatterbox_delivery_controls(self) -> None:
        state = State(mood="annoyed")
        voice = VoiceOutput(
            CONFIG,
            state,
            RecordingLog(),
            engine=FakeTTSEngine(),
            play=lambda audio, sample_rate: None,
            style_resolver=VoiceStyleResolver(
                {
                    "annoyed": {
                        "voice": {
                            "exaggeration": 0.75,
                            "cfg_weight": 0.3,
                            "reference_audio": "annoyed.wav",
                            "interruption_prelude_audio": "sigh.wav",
                        }
                    }
                },
                {"thoughtful": {"voice": {}}},
            ),
        )

        voice.start()
        voice.enqueue(
            "Fine.",
            performance=PerformanceCue("thoughtful", 0.55, "sigh"),
        )
        voice.close()

        started = next(
            event
            for event in state.debug_snapshot()["events"]
            if event["event"] == "tts_started"
        )
        self.assertEqual(started["exaggeration"], 0.75)
        self.assertEqual(started["cfg_weight"], 0.3)
        self.assertEqual(started["reference_audio"], "annoyed.wav")
        self.assertEqual(started["prelude_audio"], "sigh.wav")

    def test_cached_acknowledgement_preserves_engine_sample_rate(self) -> None:
        played_rates: list[int] = []
        engine = FakeTTSEngine(
            lambda text, performance: SynthesisResult(
                np.ones(20, dtype=np.float32),
                22_050,
            )
        )
        voice = VoiceOutput(
            CONFIG,
            State(),
            RecordingLog(),
            engine=engine,
            play=lambda audio, sample_rate: played_rates.append(sample_rate),
        )

        voice.start()
        voice.prepare_acknowledgement("Ready?")
        voice.enqueue_acknowledgement()
        voice.close()

        self.assertEqual(played_rates, [22_050])
        self.assertEqual(engine.calls, [("Ready?", PerformanceCue())])


class RecordingLog:
    def append(self, event_type: str, payload: dict[str, object]) -> None:
        pass


if __name__ == "__main__":
    unittest.main()
