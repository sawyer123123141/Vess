"""Results must remain inspectable even when the worker contract is invalid."""

import json
import unittest

from tests import test_voice_lab_supervisor as supervisor_tests
from tests.voice_lab_fixtures import completed_metrics, completed_events
from voice_lab.evidence import summarize_trials
from voice_lab.supervisor import run_baseline
from voice_lab.metrics import validate_result


class ResultValidationTests(unittest.TestCase):
    def test_failed_result_keeps_backend_error_without_success_metric_noise(self):
        errors = validate_result({"trial_id": "cold-01", "status": "failed",
                                  "metrics": {}, "events": [], "error": "backend timed out"},
                                 "cold-01", "ordinary")
        self.assertEqual(errors, ["backend timed out"])

    def setUp(self):
        self.host = supervisor_tests.SupervisorTests()
        self.host.setUp()
        self.addCleanup(self.host.doCleanups)

    def run_mutated(self, mutate):
        def popen(command, **kwargs):
            process = self.host.processes(command, **kwargs)
            original = process.stdout.readline

            def readline():
                raw = original()
                message = json.loads(raw) if raw else {}
                if message.get("event") == "trial_result":
                    result = message["result"]
                    result["metrics"] = completed_metrics(process.launch_wall_ns + 3_000_000)
                    result["events"] = completed_events()
                    mutate(result)
                    return json.dumps(message) + "\n"
                return raw

            process.stdout.readline = readline
            return process

        return run_baseline(self.host.root, self.host.manifest_path, "hardware_smoke",
                            dependencies=self.host.dependencies(popen=popen))

    def test_wrong_worker_trial_id_is_rejected_and_original_result_retained(self):
        code, attempt = self.run_mutated(lambda result: result.update(trial_id="wrong-trial"))
        self.assertNotEqual(code, 0)
        saved = json.loads((attempt / "results.jsonl").read_text().splitlines()[0])
        self.assertEqual(saved["trial_id"], "cold-01")
        self.assertEqual(saved["result"]["trial_id"], "wrong-trial")

    def test_missing_required_metric_is_rejected(self):
        code, attempt = self.run_mutated(lambda result: result["metrics"].pop("tts_worker_wait_ms"))
        self.assertNotEqual(code, 0)
        self.assertIn("tts_worker_wait_ms", (attempt / "failure.json").read_text())

    def test_nonfinite_metric_is_rejected(self):
        code, _ = self.run_mutated(lambda result: result["metrics"].update(render_p95_ms=float("nan")))
        self.assertNotEqual(code, 0)

    def test_failed_trial_preserves_partial_metrics_and_events(self):
        code, attempt = self.run_mutated(lambda result: result.update(status="failed", error="transcription timeout"))
        self.assertNotEqual(code, 0)
        saved = json.loads((attempt / "results.jsonl").read_text().splitlines()[0])["result"]
        self.assertEqual(saved["error"], "transcription timeout")
        self.assertEqual(saved["metrics"]["tts_first_synthesis_ms"], 10.0)
        self.assertEqual(saved["events"][0]["event"], "silent_player_call")

    def test_missing_lifecycle_events_rejects_completed_result(self):
        code, _ = self.run_mutated(lambda result: result.update(events=[]))
        self.assertNotEqual(code, 0)

    def test_summary_separates_cold_and_warm_distributions(self):
        rows = [
            {"event": "completed", "trial_id": "c", "phase": "cold", "category": "ordinary", "first_silent_player_ms": 5000},
            {"event": "completed", "trial_id": "w", "phase": "warm", "category": "direct", "first_silent_player_ms": 100},
        ]
        summary = summarize_trials(rows)
        self.assertEqual(summary["by_phase"]["cold"]["metrics"]["first_silent_player_ms"]["p50"], 5000)
        self.assertEqual(summary["by_phase"]["warm"]["metrics"]["first_silent_player_ms"]["p50"], 100)
        self.assertEqual(summary["by_category"]["direct"]["completed_count"], 1)
