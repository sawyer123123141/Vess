"""Voice Lab corpus manifest and deterministic WAV loading."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import wave

import numpy as np


@dataclass(frozen=True)
class CorpusItem:
    id: str
    audio_path: Path
    transcript: str
    expected_utterances: int = 1
    source: str = "local"
    tags: tuple[str, ...] = ()
    expression: str = "neutral"
    intensity: float = 0.0
    audio_name: str = ""


@dataclass(frozen=True)
class BaselineTrial:
    trial_id: str
    audio_id: str
    category: str
    interrupt_audio_id: str | None = None
    interrupt_after_ms: float | None = None


@dataclass(frozen=True)
class BaselineSchedule:
    protocol_version: int
    cold: tuple[BaselineTrial, ...]
    warm: tuple[BaselineTrial, ...]


@dataclass(frozen=True)
class CorpusManifest:
    path: Path
    items: tuple[CorpusItem, ...]
    baseline: BaselineSchedule | None


_WARM_CATEGORY_COUNTS = {
    "direct": 10,
    "ordinary": 10,
    "multi_clause": 5,
    "interrupt": 5,
}


def load_corpus_manifest(
    path: Path,
    *,
    require_baseline: bool = False,
    wake_variants: tuple[str, ...] = (),
) -> CorpusManifest:
    """Load a corpus and its optional, fixed baseline schedule."""
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("voice corpus manifest must be an object")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("voice corpus manifest requires an items list")

    seen: set[str] = set()
    items: list[CorpusItem] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            raise ValueError("voice corpus items must be objects")
        item_id = str(raw.get("id", "")).strip()
        if not item_id:
            raise ValueError("voice corpus item requires id")
        if item_id in seen:
            raise ValueError(f"duplicate corpus id: {item_id}")
        seen.add(item_id)

        audio_value = str(raw.get("audio", "")).strip()
        if not audio_value:
            raise ValueError(f"corpus item {item_id} requires audio")
        audio_name = Path(audio_value)
        if audio_name.is_absolute():
            raise ValueError(f"corpus item {item_id} audio must be relative to the manifest")
        transcript = str(raw.get("transcript", ""))
        expected = int(raw.get("expected_utterances", 1))
        if expected < 1:
            raise ValueError(f"corpus item {item_id} expected_utterances must be >= 1")
        intensity = float(raw.get("intensity", 0.0))
        if not 0.0 <= intensity <= 1.0:
            raise ValueError(f"corpus item {item_id} intensity must be between 0 and 1")
        tags_value = raw.get("tags", [])
        if not isinstance(tags_value, list):
            raise ValueError(f"corpus item {item_id} tags must be a list")

        items.append(
            CorpusItem(
                id=item_id,
                audio_path=(manifest_path.parent / audio_name).resolve(),
                transcript=transcript,
                expected_utterances=expected,
                source=str(raw.get("source", "local")).strip() or "local",
                tags=tuple(str(tag) for tag in tags_value),
                expression=str(raw.get("expression", "neutral")).strip() or "neutral",
                intensity=intensity,
                audio_name=audio_name.as_posix(),
            )
        )
    baseline = _load_baseline(
        payload.get("baseline"),
        items={item.id: item for item in items},
        wake_variants=wake_variants,
    )
    if require_baseline and baseline is None:
        raise ValueError("voice corpus manifest requires a baseline schedule")
    return CorpusManifest(
        path=manifest_path.resolve(),
        items=tuple(items),
        baseline=baseline,
    )


def load_manifest(path: Path) -> list[CorpusItem]:
    """Load one corpus manifest with audio paths resolved beside the manifest."""
    return list(load_corpus_manifest(path).items)


def _load_baseline(
    raw_baseline: object,
    *,
    items: dict[str, CorpusItem],
    wake_variants: tuple[str, ...],
) -> BaselineSchedule | None:
    if raw_baseline is None:
        return None
    if not isinstance(raw_baseline, dict):
        raise ValueError("baseline schedule must be an object")
    protocol_version = raw_baseline.get("protocol_version")
    if not isinstance(protocol_version, int) or isinstance(protocol_version, bool) or protocol_version != 1:
        raise ValueError("baseline protocol_version must be 1")
    cold = _load_trials(raw_baseline.get("cold"), "cold", items)
    warm = _load_trials(raw_baseline.get("warm"), "warm", items)
    if len(cold) != 5:
        raise ValueError("baseline schedule requires exactly 5 cold trials")
    if len(warm) != 30:
        raise ValueError("baseline schedule requires exactly 30 warm trials")
    counts = {category: sum(trial.category == category for trial in warm) for category in _WARM_CATEGORY_COUNTS}
    if counts != _WARM_CATEGORY_COUNTS:
        raise ValueError("warm baseline category counts must be 10 direct, 10 ordinary, 5 multi_clause, and 5 interrupt")
    if any(trial.category not in _WARM_CATEGORY_COUNTS for trial in (*cold, *warm)):
        raise ValueError("baseline trial category is not supported")
    all_trials = (*cold, *warm)
    trial_ids = [trial.trial_id for trial in all_trials]
    if len(set(trial_ids)) != len(trial_ids):
        raise ValueError("duplicate baseline trial id")
    _validate_wake_prefixes(all_trials, items, wake_variants)
    return BaselineSchedule(protocol_version=1, cold=cold, warm=warm)


def _load_trials(
    raw_trials: object,
    phase: str,
    items: dict[str, CorpusItem],
) -> tuple[BaselineTrial, ...]:
    if not isinstance(raw_trials, list):
        raise ValueError(f"baseline {phase} trials must be a list")
    return tuple(_load_trial(raw_trial, items) for raw_trial in raw_trials)


def _load_trial(raw_trial: object, items: dict[str, CorpusItem]) -> BaselineTrial:
    if not isinstance(raw_trial, dict):
        raise ValueError("baseline trials must be objects")
    trial_id = str(raw_trial.get("trial_id", "")).strip()
    if not trial_id:
        raise ValueError("baseline trial requires trial_id")
    audio_id = str(raw_trial.get("audio_id", "")).strip()
    if audio_id not in items:
        raise ValueError(f"unknown corpus audio id: {audio_id or '<empty>'}")
    category = str(raw_trial.get("category", "")).strip()
    if category == "interrupt":
        interrupt_audio_id = str(raw_trial.get("interrupt_audio_id", "")).strip()
        if interrupt_audio_id not in items:
            raise ValueError(f"unknown corpus audio id: {interrupt_audio_id or '<empty>'}")
        raw_offset = raw_trial.get("interrupt_after_ms")
        if isinstance(raw_offset, bool):
            raise ValueError("interrupt_after_ms must be positive")
        try:
            interrupt_after_ms = float(raw_offset)
        except (TypeError, ValueError) as error:
            raise ValueError("interrupt_after_ms must be positive") from error
        if not math.isfinite(interrupt_after_ms) or interrupt_after_ms <= 0:
            raise ValueError("interrupt_after_ms must be positive")
        return BaselineTrial(
            trial_id=trial_id,
            audio_id=audio_id,
            category=category,
            interrupt_audio_id=interrupt_audio_id,
            interrupt_after_ms=interrupt_after_ms,
        )
    if "interrupt_audio_id" in raw_trial or "interrupt_after_ms" in raw_trial:
        raise ValueError("interruption fields are only allowed for interrupt trials")
    return BaselineTrial(trial_id=trial_id, audio_id=audio_id, category=category)


def _validate_wake_prefixes(
    trials: tuple[BaselineTrial, ...],
    items: dict[str, CorpusItem],
    wake_variants: tuple[str, ...],
) -> None:
    normalized_variants = tuple(_normalize_wake_text(variant) for variant in wake_variants)
    normalized_variants = tuple(variant for variant in normalized_variants if variant)
    if not normalized_variants:
        return
    for trial in trials:
        transcript = _normalize_wake_text(items[trial.audio_id].transcript)
        if not any(transcript == variant or transcript.startswith(f"{variant} ") for variant in normalized_variants):
            raise ValueError(f"baseline trial {trial.trial_id} primary transcript lacks a configured wake prefix")


def _normalize_wake_text(value: str) -> str:
    characters = (character.lower() if character.isalnum() else " " for character in value)
    return " ".join("".join(characters).split())


def canonical_schedule_hash(schedule: BaselineSchedule) -> str:
    """Hash a schedule in its registered order using canonical JSON."""
    return _canonical_hash(
        {
            "protocol_version": schedule.protocol_version,
            "cold": [_canonical_trial(trial) for trial in schedule.cold],
            "warm": [_canonical_trial(trial) for trial in schedule.warm],
        }
    )


def canonical_manifest_hash(manifest: CorpusManifest) -> str:
    """Hash manifest protocol data without encoding a machine-specific path."""
    return _canonical_hash(
        {
            "items": [
                {
                    "id": item.id,
                    "audio": item.audio_name,
                    "transcript": item.transcript,
                    "expected_utterances": item.expected_utterances,
                    "source": item.source,
                    "tags": list(item.tags),
                    "expression": item.expression,
                    "intensity": item.intensity,
                }
                for item in manifest.items
            ],
            "baseline": None if manifest.baseline is None else {
                "protocol_version": manifest.baseline.protocol_version,
                "cold": [_canonical_trial(trial) for trial in manifest.baseline.cold],
                "warm": [_canonical_trial(trial) for trial in manifest.baseline.warm],
            },
        }
    )


def _canonical_trial(trial: BaselineTrial) -> dict[str, object]:
    return {
        "trial_id": trial.trial_id,
        "audio_id": trial.audio_id,
        "category": trial.category,
        "interrupt_audio_id": trial.interrupt_audio_id,
        "interrupt_after_ms": trial.interrupt_after_ms,
    }


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def input_identity(config: dict[str, object], manifest: CorpusManifest) -> dict[str, object]:
    """Bind portable manifest metadata to the actual owner recordings."""
    audio_hashes = {
        item.id: hashlib.sha256(item.audio_path.read_bytes()).hexdigest()
        for item in manifest.items
    }
    manifest_hash = canonical_manifest_hash(manifest)
    return {
        "identity_version": 1,
        "config_hash": _canonical_hash(config),
        "manifest_hash": manifest_hash,
        "audio_hashes": audio_hashes,
        "corpus_hash": _canonical_hash({"manifest_hash": manifest_hash, "audio_hashes": audio_hashes}),
        "schedule_hash": None if manifest.baseline is None else canonical_schedule_hash(manifest.baseline),
    }


def read_wav(
    item: CorpusItem,
    sample_rate: int = 16_000,
    *,
    expected_sha256: str | None = None,
) -> np.ndarray:
    """Decode strict mono PCM16 WAV into the float32 format used by Vess."""
    try:
        raw = item.audio_path.read_bytes()
        if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError(f"corpus audio identity changed: {item.id}")
        with wave.open(io.BytesIO(raw), "rb") as source:
            channels = source.getnchannels()
            width = source.getsampwidth()
            rate = source.getframerate()
            frames = source.readframes(source.getnframes())
    except FileNotFoundError as error:
        raise ValueError(f"corpus audio not found: {item.audio_path}") from error
    except wave.Error as error:
        raise ValueError(f"invalid WAV file {item.audio_path}: {error}") from error

    if channels != 1:
        raise ValueError(f"voice corpus WAV must be mono, got {channels} channels")
    if rate != sample_rate:
        raise ValueError(f"voice corpus WAV must be {sample_rate} Hz, got {rate} Hz")
    if width != 2:
        raise ValueError(f"voice corpus WAV must be 16-bit PCM, got {width * 8}-bit")

    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    return np.ascontiguousarray(samples / 32768.0, dtype=np.float32)
