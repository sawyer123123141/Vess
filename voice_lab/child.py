"""Bounded ownership of Voice Lab workers and their protocol pipes."""

from collections.abc import Callable
import json
from pathlib import Path
import queue
import subprocess
import threading
from typing import Any


MESSAGE_TIMEOUT_SECONDS = 300.0
STOP_TIMEOUT_SECONDS = 5.0


class ChildCleanupError(RuntimeError):
    """An owned worker could not be confirmed stopped during startup recovery."""


def send(process: Any, payload: dict[str, object]) -> None:
    if process.stdin is None:
        raise RuntimeError("voice-lab child stdin is unavailable")
    process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
    process.stdin.flush()


def read_message(process: Any, timeout_seconds: float = MESSAGE_TIMEOUT_SECONDS) -> dict[str, object]:
    if process.stdout is None:
        raise RuntimeError("voice-lab child stdout is unavailable")
    messages: queue.Queue[object] = queue.Queue(maxsize=1)

    def read() -> None:
        try:
            messages.put(process.stdout.readline())
        except Exception as error:
            messages.put(error)

    threading.Thread(target=read, name="voice-lab-protocol", daemon=True).start()
    try:
        value = messages.get(timeout=timeout_seconds)
    except queue.Empty as error:
        raise TimeoutError("timed out waiting for voice-lab child response") from error
    if isinstance(value, Exception):
        raise value
    if not isinstance(value, str) or not value:
        raise RuntimeError("voice-lab child exited without a response; see worker diagnostics")
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise RuntimeError("voice-lab child response must be an object")
    return payload


def stop_owned_process(process: Any, timeout_seconds: float = STOP_TIMEOUT_SECONDS) -> str:
    """Reap only the supplied owned process, reporting any escalation."""
    if process.poll() is not None:
        return "already_exited"
    process.terminate()
    try:
        process.wait(timeout=timeout_seconds)
        return "terminated"
    except (subprocess.TimeoutExpired, TimeoutError):
        process.kill()
        process.wait(timeout=timeout_seconds)
        return "killed"


def _close_pipes(process: Any) -> None:
    for stream in (process.stdin, process.stdout, process.stderr):
        close = getattr(stream, "close", None)
        if callable(close):
            close()


def start_child(
    command: tuple[str, ...],
    *,
    cwd: Path,
    environment: dict[str, str] | None,
    popen: Callable[..., Any],
    diagnostic_path: Path,
    expected_identity: dict[str, object],
    on_started: Callable[[Any], None] | None = None,
    timeout_seconds: float = MESSAGE_TIMEOUT_SECONDS,
) -> Any:
    process = None
    try:
        # A file cannot fill a parent-owned stderr pipe while model imports log.
        with diagnostic_path.open("xb") as diagnostics:
            process = popen(
                command, cwd=cwd, env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostics,
                text=True, encoding="utf-8", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if on_started is not None:
            on_started(process)
        message = read_message(process, timeout_seconds)
        if message.get("event") != "ready":
            raise RuntimeError(f"voice-lab child failed to become ready: {message}")
        if message.get("input_identity") != expected_identity:
            raise RuntimeError("voice-lab child input identity differs from preflight")
        return process
    except BaseException as error:
        if process is None:
            raise
        try:
            stop_owned_process(process)
        except Exception as cleanup_error:
            raise ChildCleanupError(
                f"child {process.pid} startup failed ({error}); cleanup failed: {cleanup_error}"
            ) from cleanup_error
        _close_pipes(process)
        raise


def close_child(process: Any, timeout_seconds: float = STOP_TIMEOUT_SECONDS) -> None:
    """Require both the worker's cleanup acknowledgement and a successful exit."""
    try:
        send(process, {"command": "close"})
        message = read_message(process, timeout_seconds)
        if message.get("event") != "closed":
            raise RuntimeError(f"expected closed acknowledgement, got {message}")
        code = process.wait(timeout=timeout_seconds)
        if code != 0:
            raise RuntimeError(f"child exited with code {code}")
    except BaseException as error:
        action = stop_owned_process(process, timeout_seconds)
        if isinstance(error, KeyboardInterrupt):
            raise
        raise RuntimeError(f"child cleanup failed ({action}): {error}") from error
    finally:
        # Closing stdout can block behind a reader while an unreaped child lives.
        if process.poll() is not None:
            _close_pipes(process)
