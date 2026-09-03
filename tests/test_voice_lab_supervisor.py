"""Lifecycle tests for the reproducible Voice Lab baseline supervisor."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import wave

from voice_lab.runtime import ResourceSample
from voice_lab.supervisor import (
    SupervisorDependencies,
    _close_child,
    _production_child_import_probe,
    run_baseline,
)


class _Sampler:
    def __init__(self) -> None:
        self.contexts: list[tuple[int | None, str]] = []
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def set_context(self, child_pid: int | None, phase: str) -> None:
        self.contexts.append((child_pid, phase))

    def stop(self) -> None:
        self.stopped = True


class _BrokenSampler(_Sampler):
    def stop(self) -> None:
        raise RuntimeError("sampler stuck")


class _Input:
    def __init__(self, process: "_Process") -> None:
        self.process = process

    def write(self, raw: str) -> int:
        command = json.loads(raw)
        if command["command"] == "trial":
            metrics = {
                "submission_perf_counter_ns": 1_000_000,
                "player_perf_counter_ns": 2_000_000,
                "first_silent_player_wall_ns": self.process.launch_wall_ns + 3_000_000,
            }
            self.process.responses.append(
                json.dumps(
                    {
                        "event": "trial_result",
                        "result": {
                            "trial_id": command["trial_id"],
                            "status": "completed",
                            "metrics": metrics,
                            "events": [],
                            "error": None,
                        },
                    }
                )
                + "\n"
            )
        elif command["command"] == "close":
            self.process.responses.append('{"event":"closed"}\n')
            self.process.returncode = 0
        return len(raw)

    def flush(self) -> None:
        return None


class _Output:
    def __init__(self, process: "_Process") -> None:
        self.process = process

    def readline(self) -> str:
        return self.process.responses.pop(0) if self.process.responses else ""


class _Process:
    def __init__(self, phase: str, pid: int, launch_wall_ns: int) -> None:
        self.phase = phase
        self.pid = pid
        self.launch_wall_ns = launch_wall_ns
        self.responses = ['{"event":"ready"}\n']
        self.stdin = _Input(self)
        self.stdout = _Output(self)
        self.stderr = io.StringIO()
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise TimeoutError("still running")
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class _ProcessFactory:
    def __init__(self, wall_clock) -> None:
        self.wall_clock = wall_clock
        self.processes: list[_Process] = []
        self.environments: list[dict[str, str]] = []

    def __call__(self, command, **kwargs) -> _Process:
        phase = command[command.index("--phase") + 1]
        process = _Process(phase, 100 + len(self.processes), self.wall_clock.last)
        self.processes.append(process)
        self.environments.append(kwargs["env"])
        return process


class _WallClock:
    def __init__(self) -> None:
        self.last = 1_000_000_000

    def __call__(self) -> int:
        self.last += 10_000_000
        return self.last


class SupervisorTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest_path = self.root / "manifest.json"
        _write_wav(self.root / "wake.wav")
        _write_wav(self.root / "stop.wav")
        self.manifest_path.write_text(json.dumps(_manifest()), encoding="utf-8")
        (self.root / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
        self.wall_clock = _WallClock()
        self.processes = _ProcessFactory(self.wall_clock)
        self.stopped_models: list[str] = []
        self.sampler = _Sampler()

    def dependencies(self, **overrides) -> SupervisorDependencies:
        values = {
            "git_snapshot": lambda _root: ("abc123", " M config.json\n"),
            "executable_version": lambda name: f"{name} version",
            "system_snapshot": lambda: {"gpu": "fake", "packages": {}},
            "list_installed_ollama_models": lambda: {"qwen2.5:7b"},
            "list_running_ollama_models": lambda: (
                set() if self.stopped_models else {"qwen2.5:7b"}
            ),
            "stop_ollama_model": self.stopped_models.append,
            "ollama_server_running": lambda: True,
            "start_ollama_server": lambda: None,
            "make_resource_reader": lambda: object(),
            "make_resource_sampler": lambda _reader, _interval, _append: self.sampler,
            "wait_for_idle": lambda _reader, _thresholds, on_sample: on_sample(_sample()),
            "popen": self.processes,
            "child_import_probe": lambda _root, _config, env: None,
            "now_utc": lambda: datetime(2026, 9, 3, tzinfo=timezone.utc),
            "wall_clock_ns": self.wall_clock,
            "uuid_hex": lambda: "run123",
            "sleep": lambda _seconds: None,
        }
        values.update(overrides)
        return SupervisorDependencies(**values)

    def test_full_run_uses_five_cold_children_and_one_warm_child(self) -> None:
        code, attempt = run_baseline(
            self.root, self.manifest_path, "full", dependencies=self.dependencies()
        )
        self.assertEqual(code, 0)
        self.assertEqual([process.phase for process in self.processes.processes], ["cold"] * 5 + ["warm"])
        self.assertTrue((attempt / "summary.json").exists())
        self.assertEqual(self.stopped_models, ["qwen2.5:7b"] * 5)

    def test_dry_run_starts_no_child_or_model(self) -> None:
        code, attempt = run_baseline(
            self.root, self.manifest_path, "dry_run", dependencies=self.dependencies()
        )
        self.assertEqual(code, 0)
        self.assertEqual(self.processes.processes, [])
        self.assertEqual(self.stopped_models, [])
        self.assertTrue((attempt / "environment.json").exists())

    def test_smoke_selects_registered_first_trials(self) -> None:
        code, attempt = run_baseline(
            self.root, self.manifest_path, "hardware_smoke", dependencies=self.dependencies()
        )
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in (attempt / "trials.jsonl").read_text().splitlines()]
        scheduled = [row["trial_id"] for row in rows if row["event"] == "scheduled"]
        self.assertEqual(scheduled, ["cold-01", "direct-01", "multi-01", "interrupt-01"])

    def test_dirty_tracked_path_other_than_config_fails_with_artifact(self) -> None:
        code, attempt = run_baseline(
            self.root,
            self.manifest_path,
            "dry_run",
            dependencies=self.dependencies(git_snapshot=lambda _root: ("abc123", " M main.py\n")),
        )
        self.assertNotEqual(code, 0)
        self.assertTrue((attempt / "failure.json").exists())
        self.assertTrue((attempt / "trials.jsonl").exists())

    def test_untracked_local_manifest_does_not_fail_git_gate(self) -> None:
        code, attempt = run_baseline(
            self.root,
            self.manifest_path,
            "dry_run",
            dependencies=self.dependencies(
                git_snapshot=lambda _root: ("abc123", "?? voice_corpus/manifest.json\n")
            ),
        )
        self.assertEqual(code, 0)
        environment = json.loads((attempt / "environment.json").read_text())
        self.assertEqual(environment["dirty_paths"], ["voice_corpus/manifest.json"])
        self.assertEqual(json.loads((attempt / "summary.json").read_text())["cleanup_status"], "complete")

    def test_offline_probe_allows_slow_constructor_imports(self) -> None:
        def simulated_probe(command, **kwargs):
            timeout = kwargs["timeout"]
            if timeout < 60:
                raise subprocess.TimeoutExpired(command, timeout)
            return subprocess.CompletedProcess(command, 0, "", "")

        with mock.patch(
            "voice_lab.supervisor.subprocess.run", side_effect=simulated_probe
        ):
            _production_child_import_probe(self.root, _config(), {})

    def test_preexisting_ollama_server_is_never_stopped(self) -> None:
        owned_server = _Process("serve", 77, 0)
        code, _attempt = run_baseline(
            self.root,
            self.manifest_path,
            "dry_run",
            dependencies=self.dependencies(start_ollama_server=lambda: owned_server),
        )
        self.assertEqual(code, 0)
        self.assertFalse(owned_server.terminated)

    def test_only_an_owned_ollama_server_is_stopped(self) -> None:
        owned_server = _Process("serve", 77, 0)
        code, _attempt = run_baseline(
            self.root,
            self.manifest_path,
            "hardware_smoke",
            dependencies=self.dependencies(
                ollama_server_running=lambda: False,
                start_ollama_server=lambda: owned_server,
            ),
        )
        self.assertEqual(code, 0)
        self.assertTrue(owned_server.terminated)

    def test_cleanup_failure_turns_success_into_a_failed_attempt(self) -> None:
        broken = _BrokenSampler()
        code, attempt = run_baseline(
            self.root,
            self.manifest_path,
            "hardware_smoke",
            dependencies=self.dependencies(
                make_resource_sampler=lambda _reader, _interval, _append: broken
            ),
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(json.loads((attempt / "failure.json").read_text())["kind"], "cleanup_failure")
        self.assertFalse(json.loads((attempt / "summary.json").read_text())["valid"])

    def test_hung_child_gets_close_then_targeted_terminate(self) -> None:
        process = _Process("warm", 88, 0)

        class HangingInput(_Input):
            def write(self, raw: str) -> int:
                self.process.responses.append(raw)
                return len(raw)

        process.stdin = HangingInput(process)
        _close_child(process)
        self.assertIn('"command":"close"', process.responses[-1])
        self.assertTrue(process.terminated)
        self.assertFalse(process.killed)

    def test_offline_flags_reach_child_processes(self) -> None:
        code, _attempt = run_baseline(
            self.root, self.manifest_path, "hardware_smoke", dependencies=self.dependencies()
        )
        self.assertEqual(code, 0)
        for environment in self.processes.environments:
            self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
            self.assertEqual(environment["TRANSFORMERS_OFFLINE"], "1")

    def test_idle_timeout_records_contaminated_environment(self) -> None:
        def timeout(*_args, **_kwargs):
            raise TimeoutError("busy")

        code, attempt = run_baseline(
            self.root,
            self.manifest_path,
            "hardware_smoke",
            dependencies=self.dependencies(wait_for_idle=timeout),
        )
        self.assertNotEqual(code, 0)
        failure = json.loads((attempt / "failure.json").read_text())
        self.assertEqual(failure["kind"], "contaminated_environment")

    def test_lock_conflict_fails_without_removing_foreign_lock(self) -> None:
        lock = self.root / "artifacts" / "voice-lab" / "baseline.lock"
        lock.parent.mkdir(parents=True)
        lock.write_text("foreign", encoding="utf-8")
        code, attempt = run_baseline(
            self.root, self.manifest_path, "dry_run", dependencies=self.dependencies()
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(lock.read_text(encoding="utf-8"), "foreign")
        self.assertTrue((attempt / "failure.json").exists())


def _sample() -> ResourceSample:
    return ResourceSample(1, "2026-09-03T00:00:00Z", 1, 16_384, 8_192, 1, 512, None, "fake", None, "idle_gate")


def _config() -> dict[str, object]:
    return {
        "llm": {"model": "qwen2.5:7b"},
        "audio": {"wake_variants": ["hey vess"]},
        "whisper": {"model": "small"},
        "voice": {"engine": "chatterbox_turbo"},
    }


def _manifest() -> dict[str, object]:
    cold = [{"trial_id": f"cold-{i:02}", "audio_id": "wake", "category": "ordinary"} for i in range(1, 6)]
    warm = (
        [{"trial_id": f"direct-{i:02}", "audio_id": "wake", "category": "direct"} for i in range(1, 11)]
        + [{"trial_id": f"ordinary-{i:02}", "audio_id": "wake", "category": "ordinary"} for i in range(1, 11)]
        + [{"trial_id": f"multi-{i:02}", "audio_id": "wake", "category": "multi_clause"} for i in range(1, 6)]
        + [{"trial_id": f"interrupt-{i:02}", "audio_id": "wake", "category": "interrupt", "interrupt_audio_id": "stop", "interrupt_after_ms": 50} for i in range(1, 6)]
    )
    return {
        "items": [
            {"id": "wake", "audio": "wake.wav", "transcript": "Hey Vess do this."},
            {"id": "stop", "audio": "stop.wav", "transcript": "Stop."},
        ],
        "baseline": {"protocol_version": 1, "cold": cold, "warm": warm},
    }


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(b"\0\0" * 160)


if __name__ == "__main__":
    unittest.main()
