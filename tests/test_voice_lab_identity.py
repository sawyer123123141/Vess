"""Benchmark identity must describe the exact bytes given to inference."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import wave

from voice_lab import corpus
from voice_lab.adapters import TelemetrySink
from voice_lab.session import BenchmarkSession
from tests.test_voice_lab_session import FakeVoiceGraph, fake_dependencies, _config, _manifest_payload


class InputIdentityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "manifest.json"
        self.path.write_text(json.dumps(_manifest_payload()), encoding="utf-8")
        for name in ("wake.wav", "stop.wav"):
            self.write_audio(name, 1)
        self.manifest = corpus.load_corpus_manifest(self.path, require_baseline=True)

    def write_audio(self, name, value):
        with wave.open(str(self.root / name), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(int(value).to_bytes(2, "little") * 160)

    def test_same_filename_with_different_pcm_changes_corpus_identity(self):
        first = corpus.input_identity(_config(), self.manifest)
        self.write_audio("wake.wav", 2)
        second = corpus.input_identity(_config(), self.manifest)
        self.assertNotEqual(first["corpus_hash"], second["corpus_hash"])
        self.assertEqual(first["manifest_hash"], second["manifest_hash"])
        self.assertEqual(second["audio_hashes"]["wake"], hashlib.sha256((self.root / "wake.wav").read_bytes()).hexdigest())

    def test_config_identity_changes_independently_of_corpus(self):
        first = corpus.input_identity({"llm": {"model": "one"}}, self.manifest)
        second = corpus.input_identity({"llm": {"model": "two"}}, self.manifest)
        self.assertNotEqual(first["config_hash"], second["config_hash"])
        self.assertEqual(first["corpus_hash"], second["corpus_hash"])

    def test_wav_decode_rejects_changed_bytes(self):
        item = self.manifest.items[0]
        expected = hashlib.sha256(item.audio_path.read_bytes()).hexdigest()
        self.write_audio("wake.wav", 2)
        with self.assertRaisesRegex(ValueError, "identity"):
            corpus.read_wav(item, expected_sha256=expected)

    def test_session_rejects_audio_changed_after_identity_capture(self):
        telemetry = TelemetrySink()
        graph = FakeVoiceGraph(telemetry)
        session = BenchmarkSession(_config(), self.manifest, telemetry, dependencies=fake_dependencies(graph))
        self.addCleanup(session.close)
        session.start()
        self.write_audio("wake.wav", 2)
        result = session.run_trial(self.manifest.baseline.warm[0], 1.0)
        self.assertEqual(result.status, "failed")
        self.assertIn("identity", result.error)
        self.assertEqual(graph.audio.utterance_ids, [])
