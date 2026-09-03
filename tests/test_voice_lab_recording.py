"""Interactive owner-corpus recording tests using fake capture only."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from voice_lab.corpus import CorpusItem, CorpusManifest, read_wav
from voice_lab.recording import CaptureResult, record_owner_corpus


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

    def test_failed_temporary_validation_preserves_destination_and_removes_owned_temp(self) -> None:
        destination = self.root / "wake.wav"
        destination.write_bytes(b"old audio")
        temporary = self.root / "wake.wav.tmp.wav"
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
        self.assertFalse(temporary.exists())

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


if __name__ == "__main__":
    unittest.main()
