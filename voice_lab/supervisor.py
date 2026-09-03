"""Own reproducible Voice Lab baseline processes, evidence, and cleanup."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Protocol
from urllib.error import URLError
from urllib.request import urlopen
import uuid

from .corpus import (
    BaselineSchedule,
    BaselineTrial,
    CorpusManifest,
    canonical_manifest_hash,
    canonical_schedule_hash,
    load_corpus_manifest,
    read_wav,
)
from .evidence import AttemptStore, summarize_trials, validate_attempt
from .runtime import IdleThresholds, ResourceSampler, WindowsResourceReader, wait_for_idle


_OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
_PROCESS_TIMEOUT_SECONDS = 5.0
_CHILD_MESSAGE_TIMEOUT_SECONDS = 300.0
_OFFLINE_PROBE_TIMEOUT_SECONDS = 120.0


class BaselineMode(str, Enum):
    DRY_RUN = "dry_run"
    HARDWARE_SMOKE = "hardware_smoke"
    FULL = "full"


class _Process(Protocol):
    pid: int
    stdin: Any
    stdout: Any
    stderr: Any

    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...


@dataclass(frozen=True)
class SupervisorDependencies:
    """Inject every host/process boundary used by the supervisor."""

    git_snapshot: Callable[[Path], tuple[str, str]]
    executable_version: Callable[[str], str]
    system_snapshot: Callable[[], dict[str, object]]
    list_installed_ollama_models: Callable[[], set[str]]
    list_running_ollama_models: Callable[[], set[str]]
    stop_ollama_model: Callable[[str], None]
    ollama_server_running: Callable[[], bool]
    start_ollama_server: Callable[[], _Process | None]
    make_resource_reader: Callable[[], object]
    make_resource_sampler: Callable[[object, float, Callable[[Any], None]], object]
    wait_for_idle: Callable[[object, IdleThresholds, Callable[[Any], None]], object]
    popen: Callable[..., _Process]
    child_import_probe: Callable[[Path, dict[str, object], dict[str, str]], None]
    now_utc: Callable[[], datetime]
    wall_clock_ns: Callable[[], int]
    uuid_hex: Callable[[], str]
    sleep: Callable[[float], None]

    @classmethod
    def production(cls) -> "SupervisorDependencies":
        return cls(
            git_snapshot=_production_git_snapshot,
            executable_version=_production_executable_version,
            system_snapshot=_production_system_snapshot,
            list_installed_ollama_models=_production_list_installed_ollama_models,
            list_running_ollama_models=_production_list_running_ollama_models,
            stop_ollama_model=_production_stop_ollama_model,
            ollama_server_running=_production_ollama_server_running,
            start_ollama_server=_production_start_ollama_server,
            make_resource_reader=WindowsResourceReader,
            make_resource_sampler=lambda reader, interval, callback: ResourceSampler(
                reader, interval, callback
            ),
            wait_for_idle=lambda reader, thresholds, callback: wait_for_idle(
                reader, thresholds, callback
            ),
            popen=subprocess.Popen,
            child_import_probe=_production_child_import_probe,
            now_utc=lambda: datetime.now(timezone.utc),
            wall_clock_ns=time.time_ns,
            uuid_hex=lambda: uuid.uuid4().hex,
            sleep=time.sleep,
        )


def preflight(
    root: Path,
    config: dict[str, object],
    manifest: CorpusManifest,
    mode: str,
    dependencies: SupervisorDependencies,
) -> dict[str, object]:
    """Validate immutable inputs and return the environment evidence payload."""

    normalized_mode = _mode(mode)
    if manifest.baseline is None:
        raise ValueError("voice corpus manifest requires a baseline schedule")
    for item in manifest.items:
        read_wav(item)

    versions = {
        name: dependencies.executable_version(name)
        for name in ("python", "ollama", "nvidia-smi")
    }
    git_sha, git_status = dependencies.git_snapshot(Path(root))
    dirty_paths = _dirty_paths(git_status)
    tracked_dirty_paths = _dirty_paths(git_status, tracked_only=True)
    disallowed = [path for path in tracked_dirty_paths if path != "config.json"]
    if disallowed:
        raise RuntimeError(
            "tracked worktree changes are not allowed: " + ", ".join(disallowed)
        )

    llm = config.get("llm", {})
    if not isinstance(llm, dict):
        raise ValueError("config llm section must be an object")
    model = str(llm.get("model", "")).strip()
    if not model:
        raise ValueError("config llm.model must be non-empty")
    models = dependencies.list_installed_ollama_models()
    if model not in models:
        raise RuntimeError(f"configured Ollama model is not installed locally: {model}")

    offline_environment = {**os.environ, **_OFFLINE_ENV}
    dependencies.child_import_probe(Path(root), config, offline_environment)

    thresholds = IdleThresholds()
    config_hash = _canonical_hash(config)
    threshold_payload = asdict(thresholds)
    return {
        "mode": normalized_mode.value,
        "arguments": {"mode": normalized_mode.value, "manifest": str(manifest.path)},
        "intended_variable": None,
        "protocol_version": manifest.baseline.protocol_version,
        "git_sha": git_sha,
        "git_status": git_status,
        "dirty_paths": dirty_paths,
        "config": config,
        "config_hash": config_hash,
        "corpus_hash": canonical_manifest_hash(manifest),
        "schedule_hash": canonical_schedule_hash(manifest.baseline),
        "thresholds": threshold_payload,
        "thresholds_hash": _canonical_hash(threshold_payload),
        "versions": versions,
        "hardware": dependencies.system_snapshot(),
        "playback_boundary": "silent_player_call",
        "started_utc": dependencies.now_utc().astimezone(timezone.utc).isoformat(),
    }


def run_baseline(
    root: Path,
    manifest_path: Path,
    mode: str,
    *,
    intended_variable: str | None = None,
    dependencies: SupervisorDependencies | None = None,
) -> tuple[int, Path]:
    """Run one isolated baseline attempt and return its status and artifact path."""

    deps = dependencies or SupervisorDependencies.production()
    root = Path(root).resolve()
    artifact_root = root / "artifacts" / "voice-lab" / "baseline"
    artifact_root.mkdir(parents=True, exist_ok=True)
    run_id = deps.uuid_hex()
    store = AttemptStore.create(artifact_root, deps.now_utc(), run_id)
    (store.path / "trials.jsonl").touch(exist_ok=True)
    lock_path = artifact_root.parent / "baseline.lock"
    lock_owned = False
    sampler: object | None = None
    reader: object | None = None
    owned_server: _Process | None = None
    trial_events: list[dict[str, object]] = []
    failure: tuple[str, str, str] | None = None
    cleanup_errors: list[str] = []
    summary_payload: dict[str, object] | None = None

    try:
        _acquire_lock(lock_path, run_id)
        lock_owned = True
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("config.json must contain an object")
        wake_variants = tuple(
            str(value) for value in _mapping(config, "audio").get("wake_variants", ())
        )
        manifest = load_corpus_manifest(
            Path(manifest_path), require_baseline=True, wake_variants=wake_variants
        )
        assert manifest.baseline is not None
        environment = preflight(root, config, manifest, mode, deps)
        environment["intended_variable"] = intended_variable
        environment["arguments"] = {
            "mode": _mode(mode).value,
            "manifest": str(Path(manifest_path).resolve()),
            "intended_variable": intended_variable,
        }
        _probe_writable(store.path)
        store.write_environment(environment)

        normalized_mode = _mode(mode)
        if normalized_mode is BaselineMode.DRY_RUN:
            summary_payload = {"mode": normalized_mode.value, "valid": True, "trials": 0}
        else:
            if not deps.ollama_server_running():
                owned_server = deps.start_ollama_server()
                if owned_server is None:
                    raise RuntimeError("Ollama server did not start")

            reader = deps.make_resource_reader()
            try:
                deps.wait_for_idle(reader, IdleThresholds(), store.append_resource)
            except TimeoutError as error:
                failure = ("contaminated_environment", str(error), "idle_gate")
                raise

            sampler = deps.make_resource_sampler(
                reader, IdleThresholds().sample_interval_seconds, store.append_resource
            )
            sampler.start()
            cold, warm = _selected_trials(manifest.baseline, normalized_mode)
            model = str(_mapping(config, "llm").get("model", ""))
            child_environment = {**os.environ, **_OFFLINE_ENV}

            for trial in cold:
                deps.stop_ollama_model(model)
                _confirm_model_stopped(model, deps)
                launch_wall_ns = deps.wall_clock_ns()
                process = _start_child(
                    root, manifest.path, "cold", child_environment, deps
                )
                sampler.set_context(process.pid, "cold")
                try:
                    _run_trial(process, trial, "cold", store, trial_events, launch_wall_ns)
                finally:
                    _close_child(process)

            if warm:
                process = _start_child(
                    root, manifest.path, "warm", child_environment, deps
                )
                sampler.set_context(process.pid, "warm")
                try:
                    for trial in warm:
                        _run_trial(process, trial, "warm", store, trial_events, None)
                finally:
                    _close_child(process)

            validation_mode = (
                "smoke" if normalized_mode is BaselineMode.HARDWARE_SMOKE else "full"
            )
            validation_errors = validate_attempt(
                manifest.baseline, trial_events, validation_mode
            )
            if validation_errors:
                raise RuntimeError("; ".join(validation_errors))
            summary_payload = {
                "mode": normalized_mode.value,
                "valid": True,
                **summarize_trials(trial_events),
            }
        return_code = 0
    except KeyboardInterrupt:
        failure = failure or ("interrupted", "baseline interrupted", "supervisor")
        return_code = 130
    except Exception as error:
        failure = failure or (type(error).__name__, str(error), "preflight_or_run")
        return_code = 1
    finally:
        if sampler is not None:
            try:
                sampler.stop()
            except Exception as error:
                cleanup_errors.append(f"resource sampler: {error}")
        if reader is not None and hasattr(reader, "close"):
            try:
                reader.close()
            except Exception as error:
                cleanup_errors.append(f"resource reader: {error}")
        if owned_server is not None:
            try:
                _stop_owned_process(owned_server)
            except Exception as error:
                cleanup_errors.append(f"owned Ollama server: {error}")
        if lock_owned:
            try:
                _release_owned_lock(lock_path, run_id)
            except Exception as error:
                cleanup_errors.append(f"lock: {error}")

        if cleanup_errors:
            failure = (
                "cleanup_failure",
                "; ".join(cleanup_errors),
                "cleanup",
            )
            return_code = 1
        if failure is not None:
            store.write_failure(*failure)
            store.write_summary(
                {
                    "mode": mode,
                    "valid": False,
                    "cleanup_status": "failed" if cleanup_errors else "complete",
                    **summarize_trials(trial_events),
                }
            )
        elif summary_payload is not None:
            store.write_summary({**summary_payload, "cleanup_status": "complete"})
    return return_code, store.path


def _mode(value: str) -> BaselineMode:
    try:
        return BaselineMode(value)
    except ValueError as error:
        raise ValueError(f"unsupported baseline mode: {value}") from error


def _selected_trials(
    schedule: BaselineSchedule, mode: BaselineMode
) -> tuple[tuple[BaselineTrial, ...], tuple[BaselineTrial, ...]]:
    if mode is BaselineMode.FULL:
        return schedule.cold, schedule.warm
    if mode is BaselineMode.HARDWARE_SMOKE:
        warm = tuple(
            next(trial for trial in schedule.warm if trial.category == category)
            for category in ("direct", "multi_clause", "interrupt")
        )
        return schedule.cold[:1], warm
    return (), ()


def _start_child(
    root: Path,
    manifest_path: Path,
    phase: str,
    environment: dict[str, str],
    dependencies: SupervisorDependencies,
) -> _Process:
    command = (
        sys.executable,
        "-m",
        "voice_lab.session",
        "--worker",
        "--manifest",
        str(manifest_path),
        "--phase",
        phase,
    )
    process = dependencies.popen(
        command,
        cwd=root,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    message = _read_message(process)
    if message.get("event") != "ready":
        raise RuntimeError(f"voice-lab child failed to become ready: {message}")
    return process


def _run_trial(
    process: _Process,
    trial: BaselineTrial,
    phase: str,
    store: AttemptStore,
    events: list[dict[str, object]],
    launch_wall_ns: int | None,
) -> None:
    scheduled = {"event": "scheduled", "trial_id": trial.trial_id, "phase": phase}
    started = {"event": "started", "trial_id": trial.trial_id, "phase": phase}
    for row in (scheduled, started):
        store.append_trial(row)
        events.append(row)
    try:
        _send(process, {"command": "trial", "trial_id": trial.trial_id})
        message = _read_message(process)
        if message.get("event") != "trial_result":
            raise RuntimeError(f"unexpected child response: {message}")
        result = message.get("result")
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise RuntimeError(str(result.get("error", "trial failed")) if isinstance(result, dict) else "trial failed")
        metrics = result.get("metrics")
        if not isinstance(metrics, dict):
            raise RuntimeError("child result is missing metrics")
        completed = {"event": "completed", "trial_id": trial.trial_id, "phase": phase, **metrics}
        if phase == "cold":
            wall_ns = metrics.get("first_silent_player_wall_ns")
            if not isinstance(wall_ns, int) or launch_wall_ns is None or wall_ns < launch_wall_ns:
                raise RuntimeError("cold trial has a missing or negative wall-clock pair")
            completed["cold_start_to_first_audio_ms"] = round(
                (wall_ns - launch_wall_ns) / 1_000_000.0, 3
            )
        else:
            submission = metrics.get("submission_perf_counter_ns")
            player = metrics.get("player_perf_counter_ns")
            if not isinstance(submission, int) or not isinstance(player, int) or player < submission:
                raise RuntimeError("warm trial has a missing or negative performance-clock pair")
        store.append_trial(completed)
        events.append(completed)
    except Exception as error:
        failed = {
            "event": "failed",
            "trial_id": trial.trial_id,
            "phase": phase,
            "failure": type(error).__name__,
            "message": str(error),
        }
        store.append_trial(failed)
        events.append(failed)
        raise


def _send(process: _Process, payload: dict[str, object]) -> None:
    if process.stdin is None:
        raise RuntimeError("voice-lab child stdin is unavailable")
    process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
    process.stdin.flush()


def _read_message(process: _Process) -> dict[str, object]:
    if process.stdout is None:
        raise RuntimeError("voice-lab child stdout is unavailable")
    messages: queue.Queue[object] = queue.Queue(maxsize=1)

    def read() -> None:
        try:
            messages.put(process.stdout.readline())
        except Exception as error:
            messages.put(error)

    threading.Thread(target=read, daemon=True).start()
    try:
        value = messages.get(timeout=_CHILD_MESSAGE_TIMEOUT_SECONDS)
    except queue.Empty as error:
        raise TimeoutError("timed out waiting for voice-lab child response") from error
    if isinstance(value, Exception):
        raise value
    if not isinstance(value, str) or not value:
        detail = ""
        if process.stderr is not None and process.poll() is not None:
            detail = process.stderr.read().strip()
        raise RuntimeError(f"voice-lab child exited without a response: {detail}")
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise RuntimeError("voice-lab child response must be an object")
    return payload


def _close_child(process: _Process) -> None:
    if process.poll() is not None:
        return
    try:
        _send(process, {"command": "close"})
    except Exception:
        pass
    _stop_owned_process(process)


def _stop_owned_process(process: _Process) -> None:
    if process.poll() is not None:
        return
    try:
        process.wait(timeout=_PROCESS_TIMEOUT_SECONDS)
        return
    except (subprocess.TimeoutExpired, TimeoutError):
        process.terminate()
    try:
        process.wait(timeout=_PROCESS_TIMEOUT_SECONDS)
        return
    except (subprocess.TimeoutExpired, TimeoutError):
        process.kill()
        process.wait(timeout=_PROCESS_TIMEOUT_SECONDS)


def _confirm_model_stopped(model: str, dependencies: SupervisorDependencies) -> None:
    for _ in range(50):
        if model not in dependencies.list_running_ollama_models():
            return
        dependencies.sleep(0.1)
    raise RuntimeError(f"Ollama model remained loaded after stop: {model}")


def _mapping(config: dict[str, object], key: str) -> dict[str, object]:
    value = config.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"config {key} section must be an object")
    return value


def _dirty_paths(status: str, *, tracked_only: bool = False) -> list[str]:
    paths: list[str] = []
    for line in status.splitlines():
        if len(line) < 4:
            continue
        if tracked_only and line[:2] == "??":
            continue
        value = line[3:].strip()
        if " -> " in value:
            value = value.split(" -> ", 1)[1]
        paths.append(value.strip('"').replace("\\", "/"))
    return paths


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _probe_writable(path: Path) -> None:
    probe = path / ".write-probe"
    probe.write_bytes(b"ok")
    probe.unlink()


def _acquire_lock(path: Path, run_id: str) -> None:
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as error:
        raise RuntimeError(f"another Voice Lab baseline owns {path}") from error
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        output.write(run_id + "\n")
        output.flush()
        os.fsync(output.fileno())


def _release_owned_lock(path: Path, run_id: str) -> None:
    if path.read_text(encoding="utf-8").strip() != run_id:
        raise RuntimeError("baseline lock ownership changed during the run")
    path.unlink()


def _production_git_snapshot(root: Path) -> tuple[str, str]:
    head = subprocess.run(
        ("git", "rev-parse", "HEAD"), cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--porcelain"), cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return head, status


def _production_executable_version(name: str) -> str:
    executable = sys.executable if name == "python" else shutil.which(name)
    if not executable:
        raise RuntimeError(f"required executable is unavailable: {name}")
    command = (executable, "--version")
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=10)
    if result.returncode != 0:
        raise RuntimeError(f"{name} --version failed: {result.stderr.strip()}")
    return (result.stdout or result.stderr).strip()


def _production_system_snapshot() -> dict[str, object]:
    packages: dict[str, str] = {}
    for name in ("faster-whisper", "chatterbox-tts", "numpy", "sounddevice"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    gpu = subprocess.run(
        (
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ),
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version,
        "gpu": gpu.stdout.strip() if gpu.returncode == 0 else None,
        "gpu_capture_error": gpu.stderr.strip() if gpu.returncode != 0 else None,
        "packages": packages,
    }


def _production_list_installed_ollama_models() -> set[str]:
    result = subprocess.run(("ollama", "list"), capture_output=True, text=True, check=False, timeout=10)
    if result.returncode != 0:
        raise RuntimeError(f"ollama list failed: {result.stderr.strip()}")
    lines = [line.split() for line in result.stdout.splitlines()[1:] if line.strip()]
    return {parts[0] for parts in lines if parts}


def _production_list_running_ollama_models() -> set[str]:
    result = subprocess.run(("ollama", "ps"), capture_output=True, text=True, check=False, timeout=10)
    if result.returncode != 0:
        raise RuntimeError(f"ollama ps failed: {result.stderr.strip()}")
    lines = [line.split() for line in result.stdout.splitlines()[1:] if line.strip()]
    return {parts[0] for parts in lines if parts}


def _production_stop_ollama_model(model: str) -> None:
    result = subprocess.run(("ollama", "stop", model), capture_output=True, text=True, check=False, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"ollama stop {model} failed: {result.stderr.strip()}")


def _production_ollama_server_running() -> bool:
    try:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=2):
            return True
    except (OSError, URLError):
        return False


def _production_start_ollama_server() -> _Process:
    return subprocess.Popen(
        ("ollama", "serve"),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _production_child_import_probe(root: Path, config: dict[str, object], environment: dict[str, str]) -> None:
    probe = (
        "import json, pathlib, sys; "
        "from perception.audio import _make_transcriber; "
        "from output.tts.factory import create_tts_engine; "
        "from faster_whisper.utils import download_model; "
        "cfg=json.loads(sys.stdin.read()); "
        "wm=str(cfg.get('whisper',{}).get('model','small')); "
        "pathlib.Path(wm).exists() or download_model(wm,local_files_only=True); "
        "engine=str(cfg.get('voice',{}).get('engine','kokoro')).lower(); "
        "create_tts_engine(cfg); "
        "exec(\"from chatterbox.tts_turbo import REPO_ID, ChatterboxTurboTTS\\n"
        "from huggingface_hub import snapshot_download\\n"
        "snapshot_download(repo_id=REPO_ID, local_files_only=True, "
        "allow_patterns=['*.safetensors','*.json','*.txt','*.pt','*.model'])\") "
        "if engine=='chatterbox_turbo' else None"
    )
    result = subprocess.run(
        (sys.executable, "-c", probe),
        cwd=root,
        env=environment,
        input=json.dumps(config),
        capture_output=True,
        text=True,
        check=False,
        timeout=_OFFLINE_PROBE_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(f"offline child import probe failed: {result.stderr.strip()}")
