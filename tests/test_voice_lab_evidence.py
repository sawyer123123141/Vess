from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from voice_lab.corpus import BaselineSchedule, BaselineTrial
from voice_lab.evidence import (
    AttemptStore,
    comparison_compatibility,
    nearest_rank,
    summarize_trials,
    validate_attempt,
)
from voice_lab.runtime import ResourceSample


def _schedule() -> BaselineSchedule:
    cold = tuple(
        BaselineTrial(f"cold-{number:02}", "wake", "ordinary")
        for number in range(1, 6)
    )
    warm = tuple(
        BaselineTrial(f"warm-{number:02}", "wake", "ordinary")
        for number in range(1, 31)
    )
    return BaselineSchedule(protocol_version=1, cold=cold, warm=warm)


class EvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.now = datetime(2026, 9, 2, 12, 30, tzinfo=timezone.utc)

    def test_trial_is_durable_before_execution_and_failure_is_appended(self) -> None:
        store = AttemptStore.create(self.root, self.now, "abc123")
        store.append_trial({"event": "scheduled", "trial_id": "cold-01"})
        store.append_trial(
            {"event": "failed", "trial_id": "cold-01", "failure": "turn_timeout"}
        )
        lines = [
            json.loads(line)
            for line in (store.path / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([row["event"] for row in lines], ["scheduled", "failed"])

    def test_attempt_directory_is_exclusive(self) -> None:
        AttemptStore.create(self.root, self.now, "abc123")
        with self.assertRaises(FileExistsError):
            AttemptStore.create(self.root, self.now, "abc123")

    def test_resource_rows_have_fixed_header_and_are_durable(self) -> None:
        store = AttemptStore.create(self.root, self.now, "abc123")
        store.append_resource(
            ResourceSample(
                monotonic_ns=7,
                wall_time_utc="2026-09-02T12:30:00Z",
                cpu_percent=1.5,
                ram_total_mib=16384.0,
                ram_available_mib=8192.0,
                gpu_percent=2.5,
                dedicated_vram_mib=1024.0,
                shared_gpu_mib=None,
                shared_gpu_unavailable_reason="counter unavailable",
                child_pid=None,
                phase="idle_gate",
            )
        )
        rows = (store.path / "resources.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(rows[0].split(","), list(ResourceSample.__dataclass_fields__))
        self.assertIn("counter unavailable", rows[1])

    def test_atomic_json_writes_reopen_after_each_replacement(self) -> None:
        store = AttemptStore.create(self.root, self.now, "abc123")
        store.write_environment({"run_id": "abc123"})
        self.assertEqual(
            json.loads((store.path / "environment.json").read_text(encoding="utf-8")),
            {"run_id": "abc123"},
        )
        store.write_summary({"trial_count": 1})
        store.write_failure("crash", "child exited", "warm")
        self.assertEqual(
            json.loads((store.path / "summary.json").read_text(encoding="utf-8")),
            {"trial_count": 1},
        )
        self.assertEqual(
            json.loads((store.path / "failure.json").read_text(encoding="utf-8")),
            {"kind": "crash", "message": "child exited", "phase": "warm"},
        )

    def test_nearest_rank_keeps_outliers(self) -> None:
        self.assertEqual(nearest_rank([10, 20, 30, 400], 95), 400)

    def test_failures_remain_in_summary_denominators(self) -> None:
        summary = summarize_trials(
            [
                {"event": "scheduled", "trial_id": "cold-01", "phase": "cold"},
                {
                    "event": "completed",
                    "trial_id": "cold-01",
                    "phase": "cold",
                    "response_length_tokens": 9,
                    "audio_duration_ms": 500.0,
                },
                {"event": "scheduled", "trial_id": "cold-02", "phase": "cold"},
                {"event": "failed", "trial_id": "cold-02", "phase": "cold"},
            ]
        )
        self.assertEqual(summary["scheduled_count"], 2)
        self.assertEqual(summary["completed_count"], 1)
        self.assertEqual(summary["failed_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["response_length_tokens"]["p95"], 9.0)
        self.assertEqual(summary["audio_duration_ms"]["p95"], 500.0)

    def test_incomplete_phase_transitions_invalidate_an_attempt(self) -> None:
        errors = validate_attempt(
            _schedule(),
            [
                {"event": "scheduled", "trial_id": "cold-01", "phase": "cold"},
                {"event": "started", "trial_id": "cold-01", "phase": "cold"},
            ],
            "smoke",
        )
        self.assertTrue(errors)
        self.assertIn("cold-01", " ".join(errors))

    def test_smoke_requires_one_cold_and_three_warm_trials(self) -> None:
        events = [
            {"event": "scheduled", "trial_id": "cold-01", "phase": "cold"},
            {"event": "started", "trial_id": "cold-01", "phase": "cold"},
            {"event": "completed", "trial_id": "cold-01", "phase": "cold"},
        ]
        for number in range(1, 4):
            events.extend(
                [
                    {"event": "scheduled", "trial_id": f"warm-{number:02}", "phase": "warm"},
                    {"event": "started", "trial_id": f"warm-{number:02}", "phase": "warm"},
                    {"event": "completed", "trial_id": f"warm-{number:02}", "phase": "warm"},
                ]
            )
        self.assertEqual(validate_attempt(_schedule(), events, "smoke"), [])
        self.assertTrue(validate_attempt(_schedule(), events, "full"))

    def test_comparison_rejects_registered_mismatches_except_intended_config(self) -> None:
        baseline = {
            "protocol_version": 1,
            "corpus_hash": "corpus-a",
            "schedule_hash": "schedule-a",
            "thresholds": {"cpu_p95_max": 20.0},
            "config": {"tts_voice": "one", "whisper_model": "small"},
        }
        changed_voice = {
            **baseline,
            "config": {"tts_voice": "two", "whisper_model": "small"},
        }
        self.assertEqual(
            comparison_compatibility(baseline, changed_voice, "tts_voice"),
            (True, ()),
        )
        for key, changed in (
            ("protocol_version", 2),
            ("corpus_hash", "corpus-b"),
            ("schedule_hash", "schedule-b"),
            ("thresholds", {"cpu_p95_max": 10.0}),
        ):
            with self.subTest(key=key):
                incompatible = {**baseline, key: changed}
                compatible, reasons = comparison_compatibility(
                    baseline, incompatible, "tts_voice"
                )
                self.assertFalse(compatible)
                self.assertTrue(reasons)
        incompatible = {
            **changed_voice,
            "config": {"tts_voice": "two", "whisper_model": "base"},
        }
        self.assertFalse(comparison_compatibility(baseline, incompatible, "tts_voice")[0])


if __name__ == "__main__":
    unittest.main()
