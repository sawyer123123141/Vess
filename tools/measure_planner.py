"""Measure the blocking turn planner without microphones, TTS, or playback.

The planner runs before response generation, so its duration is added to time
to first clause. This reports wall time and output token count per request so
a contract change can be compared against a recorded baseline.

The prompt is not reproduced here. Requests go through the real
`OllamaClient.plan_turn`, with a capturing opener used to read the token counts
that `plan_turn` itself discards, so this cannot drift from production.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import time
import urllib.request as url_request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.commands import CommandRegistry
from brain.llm import OllamaClient
from state import State

STANDARD_REQUESTS: tuple[tuple[str, str], ...] = (
    ("conversational", "what are you looking at"),
    ("conversational_long", "how has your day been"),
    ("tool", "turn your eyes orange"),
    # The planner is told to leave mood out unless it should change, so a
    # clearly emotional turn is the one that proves it still can change it.
    ("mood_change", "that was really frustrating and I am sick of it"),
)


class _CapturingOpener:
    """Pass requests through while keeping the last decoded response body."""

    def __init__(self) -> None:
        self.last_body: dict[str, Any] = {}

    def __call__(self, request: Any, timeout: float | None = None) -> Any:
        response = url_request.urlopen(request, timeout=timeout)
        try:
            data = response.read()
        finally:
            response.close()
        try:
            self.last_body = json.loads(data)
        except json.JSONDecodeError:
            self.last_body = {}
        return io.BytesIO(data)


def _load_config() -> dict[str, Any]:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def _load_moods() -> dict[str, Any]:
    return json.loads((ROOT / "moods.json").read_text(encoding="utf-8"))


def measure_one(
    client: OllamaClient,
    opener: _CapturingOpener,
    transcript: str,
    mood_names: set[str],
    catalog: dict[str, object],
    config: dict[str, Any],
    current_mood: str,
) -> dict[str, object]:
    """Run one planner call and return its timing and token accounting."""
    started_at = time.perf_counter()
    plan = client.plan_turn(
        transcript,
        [],
        mood_names,
        catalog,
        config,
        current_mood=current_mood,
    )
    wall_ms = (time.perf_counter() - started_at) * 1000.0
    body = opener.last_body
    raw = body.get("response") or ""
    return {
        "transcript": transcript,
        "wall_ms": round(wall_ms, 1),
        "restated_mood": '"mood"' in raw,
        "prompt_tokens": body.get("prompt_eval_count"),
        "prefill_ms": round(body.get("prompt_eval_duration", 0) / 1e6, 1),
        "output_tokens": body.get("eval_count"),
        "generate_ms": round(body.get("eval_duration", 0) / 1e6, 1),
        "raw_response": body.get("response"),
        "decoded": None if plan is None else plan.mood,
        "accepted": plan is not None,
    }


def run_measurement(repeat: int) -> list[dict[str, object]]:
    """Warm the model once, then measure each standard request `repeat` times."""
    config = _load_config()
    moods = _load_moods()
    state = State()
    registry = CommandRegistry(config, state)
    catalog = registry.catalog()
    mood_names = set(moods)
    opener = _CapturingOpener()
    client = OllamaClient(opener=opener)

    # A cold load and the first call on an unseen prompt shape are both an
    # order of magnitude slower than steady state and would swamp the result.
    client.plan_turn(
        "hello", [], mood_names, catalog, config, current_mood=state.mood
    )

    rows: list[dict[str, object]] = []
    for label, transcript in STANDARD_REQUESTS:
        for index in range(repeat):
            row = measure_one(
                client,
                opener,
                transcript,
                mood_names,
                catalog,
                config,
                state.mood,
            )
            row["label"] = label
            row["index"] = index
            rows.append(row)
    return rows


def _print_summary(rows: list[dict[str, object]]) -> None:
    for label, _ in STANDARD_REQUESTS:
        matching = [row for row in rows if row["label"] == label]
        if not matching:
            continue
        walls = [float(row["wall_ms"]) for row in matching]
        tokens = [row["output_tokens"] for row in matching]
        accepted = sum(1 for row in matching if row["accepted"])
        restated = sum(1 for row in matching if row["restated_mood"])
        print(
            f"{label:20} median {statistics.median(walls):7.1f}ms  "
            f"min {min(walls):7.1f}ms  max {max(walls):7.1f}ms  "
            f"output {tokens}  accepted {accepted}/{len(matching)}  "
            f"restated mood {restated}/{len(matching)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    rows = run_measurement(max(args.repeat, 1))
    _print_summary(rows)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2, sort_keys=True)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
