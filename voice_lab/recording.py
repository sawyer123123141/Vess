"""Interactive, atomic recording of owner-provided voice corpus WAVs."""

from __future__ import annotations

from dataclasses import dataclass, replace as replace_item
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Callable
import wave

import numpy as np

from perception.audio import UtteranceAssembler
from voice_lab.corpus import CorpusItem, CorpusManifest, read_wav


@dataclass(frozen=True)
class CaptureResult:
    """A single endpointed microphone capture and its clipping metrics."""

    samples: np.ndarray
    clipped_fraction: float
    peak: float


def capture_utterance(audio_settings: dict[str, object]) -> CaptureResult:
    """Capture one production-endpointed utterance from the configured input."""
    import sounddevice as sound_device

    sample_rate = int(audio_settings.get("sample_rate", 16_000))
    max_seconds = float(audio_settings.get("max_utterance_seconds", 15.0))
    assembler = UtteranceAssembler(
        sample_rate=sample_rate,
        threshold=float(audio_settings.get("vad_threshold", 0.015)),
        min_utterance_seconds=float(audio_settings.get("min_utterance_seconds", 0.25)),
        silence_seconds=float(audio_settings.get("silence_seconds", 0.8)),
        max_utterance_seconds=max_seconds,
        pre_roll_seconds=float(audio_settings.get("pre_roll_seconds", 0.25)),
    )
    completed: list[np.ndarray] = []
    done = threading.Event()

    def on_audio(indata: np.ndarray, _frames: int, _time: object, _status: object) -> None:
        if done.is_set():
            return
        block = np.ascontiguousarray(np.asarray(indata[:, 0], dtype=np.float32)).copy()
        utterance = assembler.push(block)
        if utterance is not None:
            completed.append(np.ascontiguousarray(utterance, dtype=np.float32))
            done.set()

    with sound_device.InputStream(
        device=audio_settings.get("device"),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=on_audio,
    ):
        done.wait(timeout=max_seconds)

    samples = completed[0] if completed else np.empty(0, dtype=np.float32)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    clipped_fraction = float(np.mean(np.abs(samples) >= 0.999)) if samples.size else 0.0
    return CaptureResult(samples=samples, clipped_fraction=clipped_fraction, peak=peak)


def record_owner_corpus(
    manifest: CorpusManifest,
    audio_settings: dict[str, object],
    *,
    replace: bool,
    capture: Callable[[dict[str, object]], CaptureResult] = capture_utterance,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
) -> dict[str, int]:
    """Interactively record only owner corpus rows without unsafe overwrites."""
    sample_rate = int(audio_settings.get("sample_rate", 16_000))
    if any(item.source == "owner" for item in manifest.items) and sample_rate != 16_000:
        raise ValueError("owner corpus recording requires a 16000 Hz capture rate")
    results = {
        "recorded": 0,
        "skipped_existing": 0,
        "skipped_operator": 0,
        "failed_validation": 0,
    }
    for item in manifest.items:
        if item.source != "owner":
            continue
        destination = item.audio_path
        if destination.exists() and not replace:
            output(f"Skipping existing owner audio: {destination}")
            results["skipped_existing"] += 1
            continue

        output(f"{item.id}: {item.transcript}")
        while True:
            action = input_fn(f"[{item.id}] Press Enter to record, or S to skip: ").strip().lower()
            if action == "s":
                results["skipped_operator"] += 1
                break
            if action:
                output("Enter records; S skips this item.")
                continue

            captured = capture(audio_settings)
            error = _capture_validation_error(captured, audio_settings)
            if error is None:
                try:
                    _write_validated_wav(item, captured.samples, sample_rate, replace)
                except ValueError as write_error:
                    error = str(write_error)
            if error is None:
                results["recorded"] += 1
                break

            results["failed_validation"] += 1
            output(f"Capture rejected: {error}")
            while True:
                retry = input_fn("Press R to retry or S to skip: ").strip().lower()
                if retry == "r":
                    break
                if retry == "s":
                    results["skipped_operator"] += 1
                    break
                output("R retries; S skips this item.")
            if retry == "s":
                break
    return results


def _capture_validation_error(result: CaptureResult, audio_settings: dict[str, object]) -> str | None:
    samples = np.asarray(result.samples, dtype=np.float32).reshape(-1)
    if not samples.size:
        return "capture was empty"
    if not np.all(np.isfinite(samples)):
        return "capture contains non-finite samples"
    if not math.isfinite(result.clipped_fraction) or result.clipped_fraction > 0.01:
        return "capture is clipped"
    if not math.isfinite(result.peak) or result.peak >= 0.999:
        return "capture peak is too close to clipping"

    sample_rate = int(audio_settings.get("sample_rate", 16_000))
    threshold = float(audio_settings.get("vad_threshold", 0.015))
    audible = int(np.count_nonzero(np.abs(samples) >= threshold))
    if audible < math.ceil(sample_rate * 0.10):
        return "capture has fewer than 0.10 seconds of audible samples"
    return None


def _write_validated_wav(item: CorpusItem, samples: np.ndarray, sample_rate: int, replace: bool) -> None:
    destination = Path(item.audio_path)
    temporary: Path | None = None
    descriptor: int | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp.wav",
            dir=destination.parent,
        )
        temporary = Path(temporary_name)
        pcm16 = np.rint(
            np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 32767.0 / 32768.0) * 32768.0
        ).astype("<i2")
        with os.fdopen(descriptor, "wb") as raw_wav:
            descriptor = None
            with wave.open(raw_wav, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(pcm16.tobytes())
        read_wav(replace_item(item, audio_path=temporary), sample_rate=sample_rate)
        if destination.exists() and not replace:
            raise ValueError(f"destination appeared while recording: {destination}")
        os.replace(temporary, destination)
    except Exception:
        if descriptor is not None:
            os.close(descriptor)
        if temporary is not None and temporary.exists():
            temporary.unlink()
        raise
