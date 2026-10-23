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
import subprocess
import sys
import threading
import time
import urllib.request as url_request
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


class StallExceeded(RuntimeError):
    """One synthesis ran past the stall budget, so the run is abandoned."""

    def __init__(self, label: str, elapsed_ms: float) -> None:
        super().__init__(f"{label} synthesis took {elapsed_ms:.1f}ms")
        self.label = label
        self.elapsed_ms = elapsed_ms


def _synth_ms(engine: Any, text: str, budget_ms: float, label: str) -> float:
    """Synthesize once and refuse to keep going if it stalled.

    A CUDA call cannot be interrupted from Python, so this cannot cap the
    synthesis itself. It stops the run after the first stall instead, which
    bounds a probe at roughly one stall rather than one per cell. On
    2026-10-22 a single `Sure.` took 3449546.2ms and the probe absorbed all
    of it.
    """
    started = time.perf_counter()
    engine.synthesize(text, PerformanceCue())
    elapsed = (time.perf_counter() - started) * 1000.0
    if elapsed > budget_ms:
        raise StallExceeded(label, elapsed)
    return elapsed


def _vram_used_mib() -> int | None:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def _one_llm_request(model: str) -> None:
    body = json.dumps(
        {
            "model": model,
            "prompt": "Describe a bytecode interpreter in detail.",
            "stream": False,
            "options": {"num_predict": 200, "num_ctx": 4096},
        }
    ).encode("utf-8")
    request = url_request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    url_request.urlopen(request, timeout=300).read()


def measure_llm_interleaved(
    engine: Any, model: str, rounds: int, budget_ms: float
) -> dict[str, dict[str, Any]]:
    """Alternate idle and LLM-busy synthesis so drift cannot look like an effect.

    The 2026-10-22 pass produced two contradictory readings of the same
    condition because it measured them in separate blocks minutes apart.
    """
    idle: dict[str, list[float]] = {label: [] for label, _ in TEXTS}
    busy: dict[str, list[float]] = {label: [] for label, _ in TEXTS}
    vram: list[int] = []

    stall: dict[str, Any] | None = None
    try:
        for _ in range(rounds):
            for label, text in TEXTS:
                idle[label].append(_synth_ms(engine, text, budget_ms, f"idle/{label}"))

                worker = threading.Thread(
                    target=_one_llm_request, args=(model,), daemon=True
                )
                worker.start()
                # Let generation actually begin before timing synthesis against it.
                time.sleep(1.5)
                busy[label].append(
                    _synth_ms(engine, text, budget_ms, f"llm_generating/{label}")
                )
                worker.join(timeout=300.0)

            sample = _vram_used_mib()
            if sample is not None:
                vram.append(sample)
    except StallExceeded as exceeded:
        # A stall is a result, not a failure to hide in a median.
        stall = {"cell": exceeded.label, "elapsed_ms": round(exceeded.elapsed_ms, 1)}
        print(f"ABANDONED: {exceeded}")

    def summarize(samples: dict[str, list[float]]) -> dict[str, Any]:
        return {
            label: {
                "median": round(statistics.median(values), 1),
                "min": round(min(values), 1),
                "max": round(max(values), 1),
                "n": len(values),
            }
            for label, values in samples.items()
            if values
        }

    return {
        "idle": summarize(idle),
        "llm_generating": summarize(busy),
        "vram_used_mib": vram,
        "stall": stall,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--llm",
        action="store_true",
        help="measure synthesis against concurrent LLM generation instead of Whisper",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="override the LLM to generate against (default: config.json)",
    )
    parser.add_argument(
        "--max-synthesis-ms",
        type=float,
        default=20000.0,
        help="abandon the run if one synthesis exceeds this (default 20000)",
    )
    args = parser.parse_args()

    if args.llm:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        engine = create_tts_engine(config)
        engine.synthesize("Warming up.", PerformanceCue())
        model = args.model or str(config.get("llm", {}).get("model", "qwen2.5:7b"))
        print(f"generating against {model}")
        result = measure_llm_interleaved(
            engine, model, args.runs, args.max_synthesis_ms
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(
                json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
            )
            print(f"wrote {args.json}")
        return 0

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
