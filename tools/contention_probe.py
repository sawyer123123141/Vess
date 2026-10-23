"""Measure how much concurrent GPU work costs Chatterbox synthesis.

The 2026-10-22 live run showed every stage running about 2x its standalone
cost. Unloading the LLM changed nothing, so resident VRAM is not the cause.
This probe isolates the remaining candidate: another model actively computing
on the GPU at the same time.

Chatterbox synthesis latency is measured three ways - alone, against Whisper
transcribing continuously on CUDA, and against Whisper transcribing
continuously on CPU. If the CPU condition recovers the standalone figure, the
cost is concurrent GPU compute rather than capacity, and Whisper placement is
worth changing.

No microphone. Uses the committed voice corpus WAV as Whisper's input.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from output.tts.factory import create_tts_engine
from performance import PerformanceCue

CORPUS_WAV = ROOT / "voice_corpus" / "owner-wake-01.wav"
TEXTS: tuple[tuple[str, str], ...] = (
    ("short", "Sure."),
    ("medium", "That's actually pretty interesting."),
    ("skeptical", "I don't think that's going to work, though."),
)


class WhisperLoad:
    """Transcribe one WAV in a loop on a background thread until stopped."""

    def __init__(self, device: str, compute_type: str) -> None:
        self._device = device
        self._compute_type = compute_type
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.passes = 0

    def start(self) -> None:
        from faster_whisper import WhisperModel

        model = WhisperModel(
            "small", device=self._device, compute_type=self._compute_type
        )

        def run() -> None:
            while not self._stop.is_set():
                segments, _ = model.transcribe(
                    str(CORPUS_WAV), beam_size=5, language="en", vad_filter=True
                )
                list(segments)
                self.passes += 1

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        # Let the first pass get underway so synthesis is measured against
        # real work rather than against model construction.
        time.sleep(3.0)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30.0)


def measure(engine: Any, runs: int) -> dict[str, float]:
    results: dict[str, float] = {}
    for label, text in TEXTS:
        samples = []
        for _ in range(runs):
            started = time.perf_counter()
            engine.synthesize(text, PerformanceCue())
            samples.append((time.perf_counter() - started) * 1000.0)
        results[label] = round(statistics.median(samples), 1)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if not CORPUS_WAV.exists():
        print(f"missing corpus WAV: {CORPUS_WAV}")
        return 1

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    engine = create_tts_engine(config)
    engine.synthesize("Warming up.", PerformanceCue())

    conditions: dict[str, dict[str, float]] = {}
    conditions["idle"] = measure(engine, args.runs)
    print("idle                ", conditions["idle"])

    for name, device, compute_type in (
        ("whisper_cuda", "cuda", "int8_float16"),
        ("whisper_cpu", "cpu", "int8"),
    ):
        load = WhisperLoad(device, compute_type)
        load.start()
        conditions[name] = measure(engine, args.runs)
        load.stop()
        print(f"{name:20}", conditions[name], f"({load.passes} whisper passes)")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(conditions, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
