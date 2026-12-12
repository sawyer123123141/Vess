# Status

Where Vess is right now. Rewrite this block at the end of every session and keep
it short. The full dated history, with every measurement, is in
`docs/status-log.md`.

## Now (as of 2026-12-12; last working session 2026-10-22)

**Built:** `PLAN.md` steps 1-7 (blinking/tracking face, config UI, voice loop,
memory, closed command registry, unprompted triggers). Beyond the plan:
Chatterbox Turbo voice, barge-in, durable memory controls, Wikipedia lookup,
expressive delivery, Voice Lab benchmarks.

**Not started:** step 8, `display.py` LED panel target.

**Current focus:** voice latency and model placement. Live
`speech_end_to_playback_ms` is **5237.0ms** against a 2-3s target. VRAM
capacity (8GB) is the confirmed constraint. Details:
`docs/roadmaps/2026-10-22-model-placement-planning-pass.md`.

**Latest finding:** `qwen2.5:3b` frees about 1.8GB VRAM and removes synthesis
stalls in standalone probes. It is *not* yet measured live, and persona and tone
quality on 3B is untested. No default has changed.

**Local, uncommitted on purpose:** `config.json` holds the hardware-experiment
settings (3B, CUDA Whisper `int8_float16`, `chatterbox_turbo`, barge-in on, mic
device 1). Main keeps the conservative config until results justify a default.

**Next (owner picks one):**
1. Roadmap candidate 4: stop barge-in transcription from overlapping synthesis.
   No model change; the roadmap's recommended first move.
2. Measure one live turn on 3B under the controlled-experiment rules in the
   roadmap, then judge 3B reply quality.
3. Step 8: LED panel.

**Open owner decisions:** final model-placement policy; 7B vs 3B quality
trade-off; how to split `brain/llm.py` (2231 lines, over the ~300-line rule)
into modules.

**Known issues:** Whisper cold load 25-71s on first boot; Chatterbox
occasionally appends a stray `sh` phoneme at clause ends.

**In flight:** no active work. Merged branches were deleted locally and on
GitHub on 2026-12-12. One remote branch remains unmerged:
`origin/fix/audio-detection`, 22 latency-tuning commits from 2026-08-31 that main
never took. It is probably superseded by later work, but that is unconfirmed.
Owner decides whether to review or delete it.
