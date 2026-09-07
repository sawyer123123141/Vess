"""Blind, reproducible expressive-voice audition artifacts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any
import uuid

from brain.llm import OllamaClient, build_prompt, split_clauses
from output.tts.base import SynthesisResult, TTSEngine
from performance import PerformanceCue
from state import State
from voice_style import NEUTRAL_VOCAL_STYLE, VocalStyle, VoiceStyleResolver


AUDITION_TEXTS: tuple[tuple[str, str], ...] = (
    ("greeting", "Good morning. I was wondering when you'd show up."),
    ("support", "That sounds rough. You don't have to pretend it didn't hurt."),
    ("surprise", "Wait, you actually built the whole thing?"),
    ("pushback", "No, that doesn't make sense yet. Walk me through it."),
)

DIALOGUE_PROMPTS: tuple[tuple[str, str, str], ...] = (
    ("casual", "neutral", "How are you?"),
    ("support", "sad", "I had a rough day."),
    ("explain", "curious", "Why does the sky change color?"),
    ("playful", "happy", "Tell me something funny about my messy desk."),
    ("disagree", "annoyed", "I think every problem can be fixed by restarting the computer."),
)


@dataclass(frozen=True)
class AuditionProfile:
    name: str
    mood: str
    performance: PerformanceCue


AUDITION_PROFILES: tuple[AuditionProfile, ...] = (
    AuditionProfile("neutral-mood", "neutral", PerformanceCue()),
    AuditionProfile("happy-mood", "happy", PerformanceCue()),
    AuditionProfile("sad-mood", "sad", PerformanceCue()),
    AuditionProfile("annoyed-mood", "annoyed", PerformanceCue()),
    AuditionProfile("curious-mood", "curious", PerformanceCue()),
    AuditionProfile("curious-performance", "neutral", PerformanceCue("curious", 0.55)),
    AuditionProfile("amused", "neutral", PerformanceCue("amused", 0.5)),
    AuditionProfile("amused-chuckle", "neutral", PerformanceCue("amused", 0.5, "chuckle")),
    AuditionProfile("playful", "neutral", PerformanceCue("playful", 0.65)),
    AuditionProfile("emphatic", "neutral", PerformanceCue("emphatic", 0.7)),
    AuditionProfile("thoughtful", "neutral", PerformanceCue("thoughtful", 0.55)),
    AuditionProfile("sympathetic", "neutral", PerformanceCue("sympathetic", 0.5)),
    AuditionProfile("sympathetic-sigh", "neutral", PerformanceCue("sympathetic", 0.5, "sigh")),
    AuditionProfile("uncertain", "neutral", PerformanceCue("uncertain", 0.5)),
)


@dataclass(frozen=True)
class AuditionSample:
    sample_id: str
    text_id: str
    text: str
    take: int
    seed: int
    order: int
    profile: AuditionProfile
    style: VocalStyle


@dataclass(frozen=True)
class CodeIdentity:
    head_sha: str
    dirty: bool
    diff_sha256: str | None


@dataclass(frozen=True)
class AuditionDependencies:
    now_utc: Callable[[], datetime]
    new_run_id: Callable[[], str]
    code_identity: Callable[[Path], CodeIdentity]
    perf_counter: Callable[[], float]
    set_seed: Callable[[int], None]
    write_wave_exclusive: Callable[[Path, SynthesisResult], None]


def build_audition_schedule(
    profiles: Sequence[AuditionProfile],
    texts: Sequence[tuple[str, str]],
    takes: int,
    schedule_seed: int,
    resolver: VoiceStyleResolver,
) -> tuple[AuditionSample, ...]:
    """Build matched-seed samples with a balanced deterministic run order."""
    if takes < 1:
        raise ValueError("takes must be at least 1")
    if not profiles:
        raise ValueError("at least one audition profile is required")
    initial = list(profiles)
    random.Random(schedule_seed).shuffle(initial)
    samples: list[AuditionSample] = []
    order = 0
    for text_index, (text_id, text) in enumerate(texts):
        for take_index in range(takes):
            group_index = text_index * takes + take_index
            offset = group_index % len(initial)
            group = initial[offset:] + initial[:offset]
            seed = schedule_seed + take_index + text_index * takes
            for profile in group:
                order += 1
                samples.append(AuditionSample(
                    sample_id=f"sample-{order:03d}",
                    text_id=text_id,
                    text=text,
                    take=take_index + 1,
                    seed=seed,
                    order=order,
                    profile=profile,
                    style=resolver.resolve(profile.mood, profile.performance),
                ))
    return tuple(samples)


def run_audition(
    root: Path,
    engine: TTSEngine,
    resolver: VoiceStyleResolver,
    *,
    takes: int,
    schedule_seed: int,
    client: OllamaClient | None = None,
    skip_dialogue: bool = False,
    config: dict[str, Any] | None = None,
    config_source: Path | None = None,
    dependencies: AuditionDependencies | None = None,
) -> tuple[int, Path]:
    """Generate one append-safe audition directory and return its status."""
    deps = dependencies or default_dependencies()
    root = Path(root)
    schedule = build_audition_schedule(
        AUDITION_PROFILES,
        AUDITION_TEXTS,
        takes,
        schedule_seed,
        resolver,
    )
    timestamp = deps.now_utc().astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    artifact = root / "artifacts" / "voice-lab" / "auditions" / f"{timestamp}-{deps.new_run_id()}"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.mkdir()
    (artifact / "samples").mkdir()

    identity = deps.code_identity(root)
    runtime_config = config if config is not None else (
        _read_json(root / "config.json") if (root / "config.json").exists() else {}
    )
    manifest = {
        "kind": "subjective_expressive_voice_audition",
        "created_utc": deps.now_utc().astimezone(UTC).isoformat(),
        "schedule_seed": schedule_seed,
        "takes": takes,
        "sample_count": len(schedule),
        "code_sha": identity.head_sha,
        "code_dirty": identity.dirty,
        "code_diff_sha256": identity.diff_sha256,
        "moods_sha256": _file_sha256(root / "moods.json"),
        "performance_sha256": _file_sha256(root / "performance.json"),
        "config_source": str(config_source.resolve()) if config_source is not None else None,
        "config_sha256": _json_sha256(runtime_config),
        "text_schedule_sha256": _json_sha256(AUDITION_TEXTS),
        "quality_claim": None,
        "speed_claim": None,
        "warmup": None,
    }
    _write_json_atomic(artifact / "manifest.json", manifest)
    _write_json_atomic(
        artifact / "answer-key.json",
        {
            "samples": [
                {
                    "sample_id": sample.sample_id,
                    "profile": sample.profile.name,
                    "mood": sample.profile.mood,
                    "performance": asdict(sample.profile.performance),
                    "style": asdict(sample.style),
                }
                for sample in schedule
            ]
        },
    )

    active_sample: str | None = "warmup"
    try:
        started = deps.perf_counter()
        try:
            engine.synthesize(
                "Ready.",
                PerformanceCue(),
                style=NEUTRAL_VOCAL_STYLE,
            )
            manifest["warmup"] = {
                "success": True,
                "synthesis_ms": round((deps.perf_counter() - started) * 1000.0, 3),
                "error": None,
            }
        except Exception as error:
            manifest["warmup"] = {
                "success": False,
                "synthesis_ms": round((deps.perf_counter() - started) * 1000.0, 3),
                "error": f"{type(error).__name__}: {error}",
            }
            _write_json_atomic(artifact / "manifest.json", manifest)
            _write_json_atomic(artifact / "failure.json", {
                "stage": "warmup",
                "error": manifest["warmup"]["error"],
            })
            return 1, artifact
        _write_json_atomic(artifact / "manifest.json", manifest)

        for sample in schedule:
            active_sample = sample.sample_id
            deps.set_seed(sample.seed)
            row = _sample_row(sample)
            started = deps.perf_counter()
            try:
                result = engine.synthesize(
                    sample.text,
                    sample.profile.performance,
                    style=sample.style,
                )
                elapsed = deps.perf_counter() - started
                deps.write_wave_exclusive(
                    artifact / "samples" / f"{sample.sample_id}.wav",
                    result,
                )
                duration = result.audio.size / result.sample_rate
                row.update({
                    "synthesis_ms": round(elapsed * 1000.0, 3),
                    "sample_rate": result.sample_rate,
                    "sample_count": int(result.audio.size),
                    "audio_duration_ms": round(duration * 1000.0, 3),
                    "realtime_factor": round(elapsed / duration, 6) if duration else None,
                    "success": True,
                    "error": None,
                })
            except Exception as error:
                row.update({
                    "synthesis_ms": round((deps.perf_counter() - started) * 1000.0, 3),
                    "sample_rate": None,
                    "sample_count": None,
                    "audio_duration_ms": None,
                    "realtime_factor": None,
                    "success": False,
                    "error": f"{type(error).__name__}: {error}",
                })
                _append_jsonl(artifact / "results.jsonl", row)
                _write_json_atomic(artifact / "failure.json", {
                    "stage": "sample",
                    "sample_id": sample.sample_id,
                    "error": row["error"],
                })
                return 1, artifact
            _append_jsonl(artifact / "results.jsonl", row)

        active_sample = "dialogue"
        if not skip_dialogue:
            dialogue_failed = _run_dialogue_review(
                root,
                artifact,
                client or OllamaClient(),
                deps,
                runtime_config,
            )
            if dialogue_failed:
                _write_json_atomic(artifact / "failure.json", {
                    "stage": "dialogue",
                    "error": "one or more dialogue prompts failed",
                })
                return 1, artifact
        active_sample = None
        return 0, artifact
    except KeyboardInterrupt:
        _write_json_atomic(artifact / "interrupted.json", {
            "stage": "audition",
            "active_sample": active_sample,
        })
        raise


def default_dependencies() -> AuditionDependencies:
    from tools.benchmark_tts import write_wave

    return AuditionDependencies(
        now_utc=lambda: datetime.now(UTC),
        new_run_id=lambda: uuid.uuid4().hex,
        code_identity=_code_identity,
        perf_counter=time.perf_counter,
        set_seed=_set_generation_seed,
        write_wave_exclusive=lambda path, result: write_wave(path, result, exclusive=True),
    )


def _sample_row(sample: AuditionSample) -> dict[str, object]:
    return {
        "sample_id": sample.sample_id,
        "text_id": sample.text_id,
        "text": sample.text,
        "take": sample.take,
        "seed": sample.seed,
        "order": sample.order,
        "style": asdict(sample.style),
    }


def _run_dialogue_review(
    root: Path,
    artifact: Path,
    client: OllamaClient,
    deps: AuditionDependencies,
    config: dict[str, Any],
) -> bool:
    moods = _read_json(root / "moods.json")
    performances = _read_json(root / "performance.json")
    from performance import load_performance_definitions

    cleaned = load_performance_definitions(performances)
    failed = False
    for prompt_id, mood, user_input in DIALOGUE_PROMPTS:
        state = State(mood=mood)
        prompt = build_prompt(config, moods, state, user_input, performances=cleaned)
        started = deps.perf_counter()
        row: dict[str, object] = {
            "prompt_id": prompt_id,
            "model": config.get("llm", {}).get("model"),
            "mood": mood,
            "input": user_input,
        }
        try:
            raw = "".join(client.stream(prompt, config))
            clauses = list(split_clauses((raw,), cleaned))
            row.update({
                "raw_response": raw,
                "cleaned_clauses": [
                    {
                        "text": clause.text,
                        "expression": clause.performance.expression,
                        "intensity": clause.performance.intensity,
                        "event": clause.performance.event,
                    }
                    for clause in clauses
                ],
                "elapsed_ms": round((deps.perf_counter() - started) * 1000.0, 3),
                "success": True,
                "error": None,
            })
        except Exception as error:
            failed = True
            row.update({
                "raw_response": None,
                "cleaned_clauses": [],
                "elapsed_ms": round((deps.perf_counter() - started) * 1000.0, 3),
                "success": False,
                "error": f"{type(error).__name__}: {error}",
            })
        _append_jsonl(artifact / "dialogue-results.jsonl", row)
    return failed


def _set_generation_seed(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    import torch

    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _code_identity(root: Path) -> CodeIdentity:
    head = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ("git", "status", "--porcelain=v1", "-z", "--untracked-files=all"),
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout
    diff = subprocess.run(
        ("git", "diff", "--binary", "HEAD"),
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout
    untracked = subprocess.run(
        ("git", "ls-files", "--others", "--exclude-standard", "-z"),
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout.split(b"\0")
    evidence = hashlib.sha256()
    evidence.update(status)
    evidence.update(b"\0")
    evidence.update(diff)
    for raw_path in sorted(path for path in untracked if path):
        relative = os.fsdecode(raw_path)
        evidence.update(b"\0untracked\0")
        evidence.update(raw_path)
        evidence.update(b"\0")
        candidate = root / relative
        if candidate.is_file():
            evidence.update(candidate.read_bytes())
    digest = evidence.hexdigest() if status else None
    return CodeIdentity(head, bool(status), digest)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _json_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: object) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
