"""Voice Lab corpus tests."""

import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from voice_lab.corpus import (
    canonical_manifest_hash,
    canonical_schedule_hash,
    load_corpus_manifest,
    load_manifest,
    read_wav,
)


class VoiceLabCorpusTests(unittest.TestCase):
    @staticmethod
    def _valid_baseline() -> dict[str, object]:
        warm = [
            {"trial_id": f"direct-{index:02}", "audio_id": "wake", "category": "direct"}
            for index in range(1, 11)
        ]
        warm += [
            {"trial_id": f"ordinary-{index:02}", "audio_id": "wake", "category": "ordinary"}
            for index in range(1, 11)
        ]
        warm += [
            {"trial_id": f"multi-{index:02}", "audio_id": "wake", "category": "multi_clause"}
            for index in range(1, 6)
        ]
        warm += [
            {
                "trial_id": f"interrupt-{index:02}",
                "audio_id": "wake",
                "category": "interrupt",
                "interrupt_audio_id": "stop",
                "interrupt_after_ms": 250,
            }
            for index in range(1, 6)
        ]
        return {
            "protocol_version": 1,
            "cold": [
                {"trial_id": f"cold-{index:02}", "audio_id": "wake", "category": "ordinary"}
                for index in range(1, 6)
            ],
            "warm": warm,
        }

    def _write_manifest(self, payload: dict[str, object]) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manifest = Path(directory.name) / "manifest.json"
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        return manifest

    @staticmethod
    def _baseline_payload() -> dict[str, object]:
        return {
            "items": [
                {"id": "wake", "audio": "wake.wav", "transcript": "Hey Vess, explain rain."},
                {"id": "stop", "audio": "stop.wav", "transcript": "Stop."},
            ],
            "baseline": VoiceLabCorpusTests._valid_baseline(),
        }

    def test_registered_schedule_has_fixed_counts_and_references(self) -> None:
        manifest = self._write_manifest(self._baseline_payload())

        loaded = load_corpus_manifest(
            manifest,
            require_baseline=True,
            wake_variants=("hey vess",),
        )

        self.assertIsNotNone(loaded.baseline)
        assert loaded.baseline is not None
        self.assertEqual(len(loaded.baseline.cold), 5)
        self.assertEqual(len(loaded.baseline.warm), 30)

    def test_schedule_rejects_duplicate_trial_ids(self) -> None:
        payload = self._baseline_payload()
        baseline = payload["baseline"]
        assert isinstance(baseline, dict)
        warm = baseline["warm"]
        assert isinstance(warm, list)
        warm[0] = {**warm[0], "trial_id": "cold-01"}

        with self.assertRaisesRegex(ValueError, "duplicate baseline trial id"):
            load_corpus_manifest(self._write_manifest(payload), require_baseline=True)

    def test_schedule_rejects_missing_audio_id(self) -> None:
        payload = self._baseline_payload()
        baseline = payload["baseline"]
        assert isinstance(baseline, dict)
        cold = baseline["cold"]
        assert isinstance(cold, list)
        cold[0] = {**cold[0], "audio_id": "missing"}

        with self.assertRaisesRegex(ValueError, "unknown corpus audio id"):
            load_corpus_manifest(self._write_manifest(payload), require_baseline=True)

    def test_schedule_rejects_wrong_warm_category_counts(self) -> None:
        payload = self._baseline_payload()
        baseline = payload["baseline"]
        assert isinstance(baseline, dict)
        warm = baseline["warm"]
        assert isinstance(warm, list)
        warm[0] = {**warm[0], "category": "ordinary"}

        with self.assertRaisesRegex(ValueError, "warm baseline category counts"):
            load_corpus_manifest(self._write_manifest(payload), require_baseline=True)

    def test_schedule_rejects_nonpositive_interrupt_offset(self) -> None:
        payload = self._baseline_payload()
        baseline = payload["baseline"]
        assert isinstance(baseline, dict)
        warm = baseline["warm"]
        assert isinstance(warm, list)
        warm[-1] = {**warm[-1], "interrupt_after_ms": 0}

        with self.assertRaisesRegex(ValueError, "interrupt_after_ms must be positive"):
            load_corpus_manifest(self._write_manifest(payload), require_baseline=True)

    def test_schedule_rejects_interrupt_fields_on_noninterrupt_trial(self) -> None:
        payload = self._baseline_payload()
        baseline = payload["baseline"]
        assert isinstance(baseline, dict)
        cold = baseline["cold"]
        assert isinstance(cold, list)
        cold[0] = {**cold[0], "interrupt_audio_id": "stop", "interrupt_after_ms": 250}

        with self.assertRaisesRegex(ValueError, "only allowed for interrupt trials"):
            load_corpus_manifest(self._write_manifest(payload), require_baseline=True)

    def test_schedule_rejects_unsupported_protocol_version(self) -> None:
        payload = self._baseline_payload()
        baseline = payload["baseline"]
        assert isinstance(baseline, dict)
        baseline["protocol_version"] = 2

        with self.assertRaisesRegex(ValueError, "protocol_version must be 1"):
            load_corpus_manifest(self._write_manifest(payload), require_baseline=True)

    def test_schedule_rejects_primary_transcript_without_wake_prefix(self) -> None:
        payload = self._baseline_payload()
        items = payload["items"]
        assert isinstance(items, list)
        items[0] = {**items[0], "transcript": "Explain rain."}

        with self.assertRaisesRegex(ValueError, "wake prefix"):
            load_corpus_manifest(
                self._write_manifest(payload),
                require_baseline=True,
                wake_variants=("hey vess",),
            )

    def test_schedule_requires_a_complete_normalized_wake_phrase(self) -> None:
        payload = self._baseline_payload()
        items = payload["items"]
        assert isinstance(items, list)
        items[0] = {**items[0], "transcript": "Hey vessels, explain rain."}

        with self.assertRaisesRegex(ValueError, "wake prefix"):
            load_corpus_manifest(
                self._write_manifest(payload),
                require_baseline=True,
                wake_variants=("hey vess",),
            )

    def test_canonical_hashes_ignore_manifest_location_and_include_schedule(self) -> None:
        first = load_corpus_manifest(self._write_manifest(self._baseline_payload()), require_baseline=True)
        second = load_corpus_manifest(self._write_manifest(self._baseline_payload()), require_baseline=True)
        self.assertEqual(canonical_manifest_hash(first), canonical_manifest_hash(second))
        assert first.baseline is not None
        changed_payload = self._baseline_payload()
        changed_baseline = changed_payload["baseline"]
        assert isinstance(changed_baseline, dict)
        changed_warm = changed_baseline["warm"]
        assert isinstance(changed_warm, list)
        changed_warm[-1] = {**changed_warm[-1], "interrupt_after_ms": 300}
        changed = load_corpus_manifest(self._write_manifest(changed_payload), require_baseline=True)
        assert changed.baseline is not None
        self.assertNotEqual(canonical_schedule_hash(first.baseline), canonical_schedule_hash(changed.baseline))
        self.assertNotEqual(canonical_manifest_hash(first), canonical_manifest_hash(changed))

    def test_canonical_manifest_hash_supports_external_relative_audio_names(self) -> None:
        payload = self._baseline_payload()
        items = payload["items"]
        assert isinstance(items, list)
        items[0] = {**items[0], "audio": "../shared/wake.wav"}
        items[1] = {**items[1], "audio": "../shared/stop.wav"}

        first = load_corpus_manifest(self._write_manifest(payload), require_baseline=True)
        second = load_corpus_manifest(self._write_manifest(payload), require_baseline=True)

        self.assertEqual(canonical_manifest_hash(first), canonical_manifest_hash(second))

    def test_manifest_resolves_audio_and_defaults_performance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "pause.wav"
            self._write_wav(audio, np.array([0, 16384, -16384], dtype=np.int16))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"items": [{"id": "pause", "audio": "pause.wav", "transcript": "hello", "source": "owner", "tags": ["hesitation"]}]}), encoding="utf-8")

            [item] = load_manifest(manifest)

            self.assertEqual(item.audio_path, audio)
            self.assertEqual(item.expected_utterances, 1)
            self.assertEqual(item.expression, "neutral")
            self.assertEqual(item.intensity, 0.0)
            self.assertEqual(item.tags, ("hesitation",))

    def test_manifest_rejects_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"items": [
                {"id": "same", "audio": "a.wav", "transcript": "a"},
                {"id": "same", "audio": "b.wav", "transcript": "b"},
            ]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate corpus id"):
                load_manifest(manifest)

    def test_read_wav_decodes_mono_16khz_pcm16_float32(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            raw = np.array([0, 16384, -16384, 32767, -32768], dtype=np.int16)
            self._write_wav(path, raw)
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"items": [{"id": "x", "audio": "sample.wav", "transcript": "x"}]}), encoding="utf-8")
            [item] = load_manifest(manifest)

            audio = read_wav(item)

            self.assertEqual(audio.dtype, np.float32)
            np.testing.assert_allclose(audio, raw.astype(np.float32) / 32768.0)

    def test_read_wav_rejects_wrong_sample_rate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            self._write_wav(path, np.array([0, 1], dtype=np.int16), sample_rate=8000)
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"items": [{"id": "x", "audio": "sample.wav", "transcript": "x"}]}), encoding="utf-8")
            [item] = load_manifest(manifest)
            with self.assertRaisesRegex(ValueError, "16000 Hz"):
                read_wav(item)

    @staticmethod
    def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(sample_rate)
            output.writeframes(samples.astype("<i2").tobytes())


if __name__ == "__main__":
    unittest.main()
