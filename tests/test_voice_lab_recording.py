"""Interactive owner-corpus recording tests using fake capture only."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from voice_lab.corpus import CorpusItem, CorpusManifest, read_wav
from voice_lab.recording import CaptureResult, capture_utterance, record_owner_corpus


class VoiceLabRecordingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.settings = {
            "sample_rate": 16_000,
            "vad_threshold": 0.015,
            "min_utterance_seconds": 0.05,
            "silence_seconds": 0.05,
            "max_utterance_seconds": 1.0,
        }

    def corpus_manifest(self, path: Path, *, source: str = "owner") -> CorpusManifest:
        item = CorpusItem(
            id="wake",
            audio_path=path,
            audio_name=path.name,
            transcript="Hey Vess, explain rain.",
            source=source,
        )
        return CorpusManifest(path=self.root / "manifest.json", items=(item,), baseline=None)

    @staticmethod
    def capture(samples: np.ndarray, *, clipped_fraction: float = 0.0, peak: float | None = None):
        sample_array = np.asarray(samples, dtype=np.float32)
        measured_peak = float(np.max(np.abs(sample_array))) if sample_array.size else 0.0
        return lambda _settings: CaptureResult(
            samples=sample_array,
            clipped_fraction=clipped_fraction,
            peak=measured_peak if peak is None else peak,
        )

    @staticmethod
    def audible_samples(seconds: float = 0.12) -> np.ndarray:
        return np.full(int(16_000 * seconds), 0.25, dtype=np.float32)

    def test_existing_audio_is_not_overwritten_without_replace(self) -> None:
        existing = self.root / "wake.wav"
        existing.write_bytes(b"keep")
        manifest = self.corpus_manifest(existing)
        calls: list[bool] = []

        result = record_owner_corpus(
            manifest,
            self.settings,
            replace=False,
            capture=lambda _settings: calls.append(True),
            input_fn=lambda _prompt: "",
            output=lambda _message: None,
        )

        self.assertEqual(existing.read_bytes(), b"keep")
        self.assertEqual(calls, [])
        self.assertEqual(result["skipped_existing"], 1)

    def test_accepted_capture_writes_valid_mono_pcm16_and_shows_transcript(self) -> None:
        destination = self.root / "wake.wav"
        messages: list[str] = []

        result = record_owner_corpus(
            self.corpus_manifest(destination),
            self.settings,
            replace=False,
            capture=self.capture(self.audible_samples()),
            input_fn=lambda _prompt: "",
            output=messages.append,
        )

        self.assertEqual(result["recorded"], 1)
        self.assertTrue(any("Hey Vess, explain rain." in message for message in messages))
        with wave.open(str(destination), "rb") as recorded:
            self.assertEqual(recorded.getnchannels(), 1)
            self.assertEqual(recorded.getsampwidth(), 2)
            self.assertEqual(recorded.getframerate(), 16_000)
        decoded = read_wav(self.corpus_manifest(destination).items[0])
        self.assertEqual(decoded.dtype, np.float32)
        self.assertEqual(decoded.size, self.audible_samples().size)

    def test_silence_is_retried_only_after_operator_requests_retry(self) -> None:
        destination = self.root / "wake.wav"
        captures = iter([
            CaptureResult(np.zeros(2_000, dtype=np.float32), 0.0, 0.0),
            CaptureResult(self.audible_samples(), 0.0, 0.25),
        ])
        responses = iter(["", "r", ""])

        result = record_owner_corpus(
            self.corpus_manifest(destination),
            self.settings,
            replace=False,
            capture=lambda _settings: next(captures),
            input_fn=lambda _prompt: next(responses),
            output=lambda _message: None,
        )

        self.assertEqual(result["recorded"], 1)
        self.assertTrue(destination.exists())

    def test_near_clipped_peak_is_retried(self) -> None:
        destination = self.root / "wake.wav"
        captures = iter([
            CaptureResult(self.audible_samples(), 0.0, 0.999),
            CaptureResult(self.audible_samples(), 0.0, 0.25),
        ])
        responses = iter(["", "r", ""])

        result = record_owner_corpus(
            self.corpus_manifest(destination),
            self.settings,
            replace=False,
            capture=lambda _settings: next(captures),
            input_fn=lambda _prompt: next(responses),
            output=lambda _message: None,
        )

        self.assertEqual(result["recorded"], 1)
        self.assertTrue(destination.exists())

    def test_operator_can_skip_before_capture(self) -> None:
        destination = self.root / "wake.wav"
        calls: list[bool] = []

        result = record_owner_corpus(
            self.corpus_manifest(destination),
            self.settings,
            replace=False,
            capture=lambda _settings: calls.append(True),
            input_fn=lambda _prompt: "s",
            output=lambda _message: None,
        )

        self.assertEqual(result["skipped_operator"], 1)
        self.assertEqual(calls, [])
        self.assertFalse(destination.exists())

    def test_replace_explicitly_replaces_existing_audio(self) -> None:
        destination = self.root / "wake.wav"
        destination.write_bytes(b"old audio")

        result = record_owner_corpus(
            self.corpus_manifest(destination),
            self.settings,
            replace=True,
            capture=self.capture(self.audible_samples()),
            input_fn=lambda _prompt: "",
            output=lambda _message: None,
        )

        self.assertEqual(result["recorded"], 1)
        self.assertNotEqual(destination.read_bytes(), b"old audio")
        self.assertEqual(read_wav(self.corpus_manifest(destination).items[0]).size, 1_920)

    def test_failed_temporary_validation_preserves_destination_and_existing_sentinel_temp(self) -> None:
        destination = self.root / "wake.wav"
        destination.write_bytes(b"old audio")
        sentinel = self.root / "wake.wav.tmp.wav"
        sentinel.write_bytes(b"not ours")
        responses = iter(["", "s"])

        with patch("voice_lab.recording.read_wav", side_effect=ValueError("bad WAV")):
            result = record_owner_corpus(
                self.corpus_manifest(destination),
                self.settings,
                replace=True,
                capture=self.capture(self.audible_samples()),
                input_fn=lambda _prompt: next(responses),
                output=lambda _message: None,
            )

        self.assertEqual(result["skipped_operator"], 1)
        self.assertEqual(destination.read_bytes(), b"old audio")
        self.assertEqual(sentinel.read_bytes(), b"not ours")
        self.assertEqual(list(self.root.glob("*.tmp.wav")), [sentinel])

    def test_invalid_retry_choice_does_not_start_another_capture(self) -> None:
        destination = self.root / "wake.wav"
        captures: list[int] = []
        responses = iter(["", "", "", "s"])

        result = record_owner_corpus(
            self.corpus_manifest(destination),
            self.settings,
            replace=False,
            capture=lambda _settings: (
                captures.append(1)
                or CaptureResult(np.zeros(2_000, dtype=np.float32), 0.0, 0.0)
            ),
            input_fn=lambda _prompt: next(responses),
            output=lambda _message: None,
        )

        self.assertEqual(captures, [1])
        self.assertEqual(result["skipped_operator"], 1)
        self.assertFalse(destination.exists())

    def test_non_owner_items_are_ignored(self) -> None:
        destination = self.root / "fixture.wav"
        calls: list[bool] = []

        result = record_owner_corpus(
            self.corpus_manifest(destination, source="fixture"),
            self.settings,
            replace=False,
            capture=lambda _settings: calls.append(True),
            input_fn=lambda _prompt: "",
            output=lambda _message: None,
        )

        self.assertEqual(result["recorded"], 0)
        self.assertEqual(calls, [])
        self.assertFalse(destination.exists())

    def test_owner_recording_requires_16khz_captures(self) -> None:
        destination = self.root / "wake.wav"

        with self.assertRaisesRegex(ValueError, "16000 Hz"):
            record_owner_corpus(
                self.corpus_manifest(destination),
                {**self.settings, "sample_rate": 8_000},
                replace=False,
                capture=self.capture(self.audible_samples()),
                input_fn=lambda _prompt: "",
                output=lambda _message: None,
            )

        self.assertFalse(destination.exists())

    def test_module_import_does_not_import_sounddevice(self) -> None:
        original_recording = sys.modules.pop("voice_lab.recording", None)
        original_sounddevice = sys.modules.pop("sounddevice", None)
        try:
            import_module("voice_lab.recording")
            self.assertNotIn("sounddevice", sys.modules)
        finally:
            sys.modules.pop("voice_lab.recording", None)
            if original_recording is not None:
                sys.modules["voice_lab.recording"] = original_recording
            if original_sounddevice is not None:
                sys.modules["sounddevice"] = original_sounddevice

    def test_capture_utterance_endpoint_completes_from_copied_mono_float32_blocks(self) -> None:
        speech = np.column_stack((
            np.full(1_600, 0.25, dtype=np.float64),
            np.full(1_600, 0.90, dtype=np.float64),
        ))
        silence = np.zeros((800, 2), dtype=np.float64)
        streams: list[object] = []

        class FakeInputStream:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

            def __enter__(self) -> "FakeInputStream":
                callback = self.kwargs["callback"]
                assert callable(callback)
                callback(speech, len(speech), None, None)
                callback(silence, len(silence), None, None)
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        def input_stream(**kwargs: object) -> FakeInputStream:
            stream = FakeInputStream(**kwargs)
            streams.append(stream)
            return stream

        with patch.dict(sys.modules, {"sounddevice": SimpleNamespace(InputStream=input_stream)}):
            captured = capture_utterance(self.settings)

        self.assertEqual(len(streams), 1)
        stream = streams[0]
        assert isinstance(stream, FakeInputStream)
        self.assertEqual(stream.kwargs["samplerate"], 16_000)
        self.assertEqual(stream.kwargs["channels"], 1)
        self.assertEqual(stream.kwargs["dtype"], "float32")
        self.assertEqual(captured.samples.dtype, np.float32)
        np.testing.assert_allclose(captured.samples, np.full(1_600, 0.25, dtype=np.float32))
        self.assertEqual(captured.peak, 0.25)
        self.assertEqual(captured.clipped_fraction, 0.0)

    def test_capture_utterance_returns_empty_capture_after_bounded_timeout(self) -> None:
        class FakeInputStream:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def __enter__(self) -> "FakeInputStream":
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        with patch.dict(sys.modules, {"sounddevice": SimpleNamespace(InputStream=FakeInputStream)}):
            captured = capture_utterance({**self.settings, "max_utterance_seconds": 0.001})

        self.assertEqual(captured.samples.dtype, np.float32)
        self.assertEqual(captured.samples.size, 0)
        self.assertEqual(captured.peak, 0.0)
        self.assertEqual(captured.clipped_fraction, 0.0)


if __name__ == "__main__":
    unittest.main()
