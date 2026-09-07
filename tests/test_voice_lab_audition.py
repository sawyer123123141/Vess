"""Reproducible blind expressive-voice audition evidence."""

from datetime import UTC, datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from output.tts.base import SynthesisResult
from performance import PerformanceCue
from voice_lab.audition import (
    AuditionDependencies,
    AuditionProfile,
    CodeIdentity,
    build_audition_schedule,
    run_audition,
)
from voice_style import VoiceStyleResolver


PROFILES = (
    AuditionProfile("neutral", "neutral", PerformanceCue()),
    AuditionProfile("sad", "sad", PerformanceCue()),
    AuditionProfile("playful", "neutral", PerformanceCue("playful", 0.65)),
)
RESOLVER = VoiceStyleResolver(
    {
        "neutral": {"voice": {}},
        "sad": {"voice": {"temperature": 0.6}},
    },
    {
        "neutral": {"voice": {}},
        "playful": {"voice": {"temperature_delta": 0.1}},
    },
)


class FakeEngine:
    def __init__(self, fail_scored_call: int | None = None) -> None:
        self.scored_calls = 0
        self.fail_scored_call = fail_scored_call

    def synthesize(self, text, performance, *, style=None):
        if text != "Ready.":
            self.scored_calls += 1
            if self.scored_calls == self.fail_scored_call:
                raise RuntimeError("sample failed")
        return SynthesisResult(np.ones(24, dtype=np.float32), 24_000)


class InterruptingEngine(FakeEngine):
    def synthesize(self, text, performance, *, style=None):
        if text != "Ready.":
            raise KeyboardInterrupt
        return super().synthesize(text, performance, style=style)


class FakeClient:
    def stream(self, prompt, config):
        return iter(("[[vess:thought", "ful]] Direct answer."))


def dependencies() -> AuditionDependencies:
    def write_exclusive(path: Path, result: SynthesisResult) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(b"RIFF-test")

    return AuditionDependencies(
        now_utc=lambda: datetime(2026, 9, 6, 12, 0, tzinfo=UTC),
        new_run_id=lambda: "abc",
        code_identity=lambda root: CodeIdentity("abc123", False, None),
        perf_counter=lambda: 1.0,
        set_seed=lambda seed: None,
        write_wave_exclusive=write_exclusive,
    )


class AuditionScheduleTests(unittest.TestCase):
    def test_each_phrase_take_uses_same_seed_for_every_profile(self) -> None:
        schedule = build_audition_schedule(
            PROFILES,
            (("greeting", "Good morning."),),
            2,
            17,
            RESOLVER,
        )
        grouped = {}
        for sample in schedule:
            grouped.setdefault((sample.text_id, sample.take), set()).add(sample.seed)
        self.assertEqual(grouped, {("greeting", 1): {17}, ("greeting", 2): {18}})

    def test_order_rotates_deterministically_and_ids_stay_opaque(self) -> None:
        texts = tuple((f"text-{index}", "Same words.") for index in range(3))
        first = build_audition_schedule(PROFILES, texts, 1, 17, RESOLVER)
        repeated = build_audition_schedule(PROFILES, texts, 1, 17, RESOLVER)
        self.assertEqual(first, repeated)
        groups = [first[index:index + 3] for index in range(0, len(first), 3)]
        initial = [sample.profile.name for sample in groups[0]]
        self.assertEqual(
            [[sample.profile.name for sample in group] for group in groups],
            [initial, initial[1:] + initial[:1], initial[2:] + initial[:2]],
        )
        self.assertEqual(
            [sample.sample_id for sample in first],
            [f"sample-{index:03d}" for index in range(1, 10)],
        )
        self.assertTrue(all(sample.profile.name not in sample.sample_id for sample in first))


class AuditionArtifactTests(unittest.TestCase):
    def test_writes_identity_rows_and_separate_answer_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "voice_lab.audition.AUDITION_PROFILES", PROFILES[:2]
        ), patch(
            "voice_lab.audition.AUDITION_TEXTS", (("greeting", "Good morning."),)
        ):
            code, artifact = run_audition(
                Path(directory),
                FakeEngine(),
                RESOLVER,
                takes=1,
                schedule_seed=17,
                skip_dialogue=True,
                dependencies=dependencies(),
            )
            manifest = json.loads((artifact / "manifest.json").read_text())
            rows = (artifact / "results.jsonl").read_text().splitlines()
            answer_key_exists = (artifact / "answer-key.json").exists()

        self.assertEqual(code, 0)
        self.assertEqual(manifest["schedule_seed"], 17)
        self.assertEqual(manifest["code_sha"], "abc123")
        self.assertEqual(len(rows), 2)
        self.assertTrue(answer_key_exists)

    def test_failed_sample_keeps_prior_rows_and_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "voice_lab.audition.AUDITION_PROFILES", PROFILES[:2]
        ), patch(
            "voice_lab.audition.AUDITION_TEXTS", (("greeting", "Good morning."),)
        ):
            code, artifact = run_audition(
                Path(directory),
                FakeEngine(fail_scored_call=2),
                RESOLVER,
                takes=1,
                schedule_seed=17,
                skip_dialogue=True,
                dependencies=dependencies(),
            )
            rows = (artifact / "results.jsonl").read_text().splitlines()
            failure_exists = (artifact / "failure.json").exists()

        self.assertEqual(code, 1)
        self.assertEqual(len(rows), 2)
        self.assertTrue(failure_exists)

    def test_interruption_preserves_answer_key_and_writes_marker(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "voice_lab.audition.AUDITION_PROFILES", PROFILES[:1]
        ), patch(
            "voice_lab.audition.AUDITION_TEXTS", (("greeting", "Good morning."),)
        ):
            with self.assertRaises(KeyboardInterrupt):
                _, artifact = run_audition(
                    Path(directory),
                    InterruptingEngine(),
                    RESOLVER,
                    takes=1,
                    schedule_seed=17,
                    skip_dialogue=True,
                    dependencies=dependencies(),
                )
            auditions = list(
                (Path(directory) / "artifacts" / "voice-lab" / "auditions").iterdir()
            )
            artifact = auditions[0]
            self.assertTrue((artifact / "answer-key.json").exists())
            self.assertTrue((artifact / "interrupted.json").exists())

    def test_dialogue_review_retains_raw_and_cleaned_responses(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "voice_lab.audition.AUDITION_PROFILES", PROFILES[:1]
        ), patch(
            "voice_lab.audition.AUDITION_TEXTS", (("greeting", "Good morning."),)
        ):
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"llm": {"model": "test"}, "personas": {}}),
                encoding="utf-8",
            )
            (root / "moods.json").write_text(
                json.dumps({name: {"prompt": ""} for name in (
                    "neutral", "sad", "curious", "happy", "annoyed"
                )}),
                encoding="utf-8",
            )
            (root / "performance.json").write_text(
                json.dumps({
                    "neutral": {},
                    "thoughtful": {"intensity": 0.55},
                }),
                encoding="utf-8",
            )
            code, artifact = run_audition(
                root,
                FakeEngine(),
                RESOLVER,
                takes=1,
                schedule_seed=17,
                client=FakeClient(),
                dependencies=dependencies(),
            )
            rows = [
                json.loads(line)
                for line in (artifact / "dialogue-results.jsonl").read_text().splitlines()
            ]

        self.assertEqual(code, 0)
        self.assertEqual(len(rows), 5)
        self.assertTrue(all("[[vess:thoughtful]]" in row["raw_response"] for row in rows))
        self.assertTrue(all(row["cleaned_clauses"][0]["text"] == "Direct answer." for row in rows))


if __name__ == "__main__":
    unittest.main()
