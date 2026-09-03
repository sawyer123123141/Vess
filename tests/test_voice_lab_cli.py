"""Voice Lab CLI contract tests."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.voice_lab import (
    _run_baseline,
    _run_record,
    artifact_path,
    build_parser,
    with_whisper_beam,
)


ROOT = Path(__file__).resolve().parents[1]


class VoiceLabCliTests(unittest.TestCase):
    def test_parser_accepts_endpoint_silence_and_whisper_beam_sweeps(self) -> None:
        parser = build_parser()
        endpoint = parser.parse_args(["endpoint", "--manifest", "corpus.json", "--silence", "0.30", "0.40"])
        whisper = parser.parse_args(["whisper", "--manifest", "corpus.json", "--beam-size", "1", "5"])
        self.assertEqual(endpoint.silence, [0.30, 0.40])
        self.assertEqual(whisper.beam_size, [1, 5])

    def test_whisper_variant_copies_config_without_mutating_original(self) -> None:
        config = {"whisper": {"beam_size": 5}, "audio": {"silence_seconds": 0.45}}
        variant = with_whisper_beam(config, 1)
        self.assertEqual(variant["whisper"]["beam_size"], 1)
        self.assertEqual(config["whisper"]["beam_size"], 5)
        self.assertIsNot(variant["whisper"], config["whisper"])

    def test_artifact_path_is_scoped_under_voice_lab(self) -> None:
        path = artifact_path(Path("artifacts"), "endpoint", "results.json")
        self.assertEqual(path, Path("artifacts") / "voice-lab" / "endpoint" / "results.json")

    def test_script_path_can_start_from_repository_root(self) -> None:
        completed = subprocess.run(
            [sys.executable, "tools/voice_lab.py", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("endpoint", completed.stdout)
        self.assertIn("cancel", completed.stdout)

    def test_baseline_modes_are_mutually_exclusive(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["baseline", "--manifest", "voice_corpus/manifest.json", "--dry-run", "--smoke"]
            )

    def test_baseline_dispatches_each_mode_and_propagates_status(self) -> None:
        cases = (
            (["--dry-run"], "dry_run", 0),
            (["--smoke"], "hardware_smoke", 1),
            ([], "full", 2),
        )
        for flags, expected_mode, expected_code in cases:
            with self.subTest(mode=expected_mode):
                args = build_parser().parse_args(
                    ["baseline", "--manifest", "corpus.json", *flags, "--intended-variable", "voice.engine"]
                )
                with patch(
                    "voice_lab.supervisor.run_baseline",
                    return_value=(expected_code, Path("attempt")),
                ) as run:
                    self.assertEqual(_run_baseline(args), expected_code)
                self.assertEqual(run.call_args.args[2], expected_mode)
                self.assertEqual(run.call_args.kwargs["intended_variable"], "voice.engine")

    def test_record_dispatches_replace_and_current_audio_settings(self) -> None:
        args = build_parser().parse_args(
            ["record", "--manifest", "corpus.json", "--replace"]
        )
        manifest = object()
        with (
            patch("tools.voice_lab._load_config", return_value={"audio": {"device": 3}}),
            patch("voice_lab.corpus.load_corpus_manifest", return_value=manifest),
            patch(
                "voice_lab.recording.record_owner_corpus",
                return_value={"recorded": 2, "failed_validation": 0},
            ) as record,
        ):
            self.assertEqual(_run_record(args), 0)
        record.assert_called_once_with(manifest, {"device": 3}, replace=True)


if __name__ == "__main__":
    unittest.main()
