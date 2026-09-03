# Voice Lab Design

## Goal

Build a small, repeatable local benchmark harness for Vess voice work so
microphone, endpointing, Whisper, the integrated model pipeline, TTS, and
cancellation changes can be compared against identical inputs instead of
relying on hand-timed live conversations. The same harness must capture a
pre-change baseline and later comparisons without becoming a second
application.

## Scope

Voice Lab is a developer tool. It does not change live Vess behavior, `State`,
rendering, conversation policy, or repository config defaults.

Voice Lab v1 supports four experiment types:

1. **Endpoint replay** — feed recorded or synthetic 16 kHz mono WAV speech through the production `UtteranceAssembler` with a sweep of `silence_seconds` values and report over/under segmentation.
2. **Whisper replay** — transcribe the exact same corpus through the production faster-whisper construction path and report latency, realtime factor, transcript, and word error rate.
3. **TTS benchmark** — reuse the existing TTS measurement path for fixed/corpus text and preserve generated WAV artifacts for listening comparisons.
4. **Cancellation benchmark** — run a real cancellable TTS engine, invalidate it at deterministic offsets, and measure how long the synthesis worker remains occupied after cancellation.

The automated-baseline extension adds two tightly scoped workflows:

5. **Owner-corpus recording** — prompt the owner once and save validated WAVs
   using the configured input device.
6. **Automated baseline** — run fixed cold and warm model-pipeline trials,
   collect host resources and latency evidence, and write an append-only report
   without requiring the owner to operate several terminals.

The automated baseline is headless. It uses real local models and production
workers, but deterministic WAV input and a silent real-time playback adapter
replace the physical microphone and speaker. A separate live smoke check
remains mandatory before promoting a configuration.

## Corpus

A corpus is a JSON manifest plus local WAV files. WAV files may come from the owner microphone, synthetic generators, or externally sourced public datasets; the benchmark runner does not download network data.

Manifest entries contain:

- `id`: unique stable identifier
- `audio`: path relative to the manifest
- `transcript`: reference text
- `expected_utterances`: expected segmentation count, default 1
- `source`: descriptive provenance such as `owner`, `common_voice`, `librispeech`, or `synthetic`
- `tags`: optional labels such as `hesitation`, `quiet`, `fast`, `wake`, `short`
- `expression`: optional performance label for later expressive-TTS comparisons, default `neutral`
- `intensity`: optional 0..1 performance intensity, default 0

V1 deliberately accepts only mono 16 kHz PCM WAV input. It fails clearly on unsupported channels, rate, or sample widths rather than hiding resampling/conversion inside the benchmark. Public clips can be converted once before entering the corpus.

The manifest may also contain one `baseline` schedule. Every row has a unique
`trial_id`, an `audio_id` referring to a corpus item, and a category. Corpus
items may be reused by multiple rows. An interruption row also names an
`interrupt_audio_id` and a positive `interrupt_after_ms` measured from silent
playback onset. For example:

```json
{
  "baseline": {
    "protocol_version": 1,
    "cold": [
      {"trial_id": "cold-01", "audio_id": "owner-day-01", "category": "ordinary"}
    ],
    "warm": [
      {"trial_id": "warm-01", "audio_id": "owner-math-01", "category": "direct"},
      {
        "trial_id": "warm-26",
        "audio_id": "owner-long-01",
        "category": "interrupt",
        "interrupt_audio_id": "owner-stop-01",
        "interrupt_after_ms": 250
      }
    ]
  }
}
```

The registered schedule contains exactly five cold trials and thirty warm
trials. Warm coverage is ten direct, ten ordinary, five multi-clause, and five
interruption trials. Ordering and interruption offsets are committed before
results are collected. The runner rejects missing corpus IDs, wrong category
counts, duplicate `trial_id` values, and invalid interruption fields.
Every primary scheduled transcript begins with one configured wake phrase so
the recorded WAV crosses the same production wake gate as live speech.

## Architecture

`voice_lab/` contains reusable benchmark logic. `tools/voice_lab.py` is the CLI and owns argument parsing plus artifact locations. Production classes/functions are reused directly wherever possible.

- `voice_lab/corpus.py` — manifest model/validation and deterministic WAV loading
- `voice_lab/endpointing.py` — offline replay through `UtteranceAssembler`
- `voice_lab/whisper.py` — WER and timed transcription measurements
- `voice_lab/tts.py` — cancellable-engine timing helpers
- `voice_lab/runtime.py` — stdlib-only Windows CPU, RAM, dedicated/shared GPU,
  and process resource samples plus the idle gate
- `voice_lab/evidence.py` — append-only attempt artifacts, deterministic
  summaries, completeness checks, and comparison compatibility
- `voice_lab/adapters.py` — silent real-time playback and render-timing probes
- `voice_lab/session.py` — one model-process pipeline session and trial execution
- `voice_lab/supervisor.py` — preflight, lock ownership, resource sampling,
  cold/warm child-process lifecycle, timeouts, and cleanup
- `voice_lab/recording.py` — one-time owner-corpus capture and WAV validation
- `tools/voice_lab.py` — subcommands and JSON/console output

The existing `tools/benchmark_tts.py` remains the low-level TTS measurement implementation; Voice Lab calls/reuses it rather than creating a second synthesis measurement format.

## CLI

Examples:

```powershell
python tools/voice_lab.py endpoint --manifest voice_corpus/manifest.json --silence 0.30 0.35 0.40 0.45
python tools/voice_lab.py whisper --manifest voice_corpus/manifest.json --beam-size 1 3 5
python tools/voice_lab.py tts --engine chatterbox_turbo --runs 3
python tools/voice_lab.py cancel --engine chatterbox_turbo --text "This is a deliberately longer synthesis request." --after-ms 50 100 250 500
python tools/voice_lab.py record --manifest voice_corpus/manifest.json
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json --smoke
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json --dry-run
```

Every command writes machine-readable JSON under `artifacts/voice-lab/<experiment>/` and prints a compact summary.

`record` never overwrites an existing WAV unless `--replace` is explicit.
`baseline --dry-run` performs every preflight and schedule validation that does
not require loading a model. The ordinary `baseline` command owns the complete
run and defaults to a 900-second idle timeout; it does not expose flags for
changing trial counts after a comparison series begins. `baseline --smoke`
runs the first cold row plus the first registered direct, multi-clause, and
interruption warm rows. It labels the attempt `hardware_smoke`, is never a
comparison baseline, and exists only as the acceptance gate before the full
five-cold/thirty-warm run.

## Owner-corpus recording

`record` reads the requested text and output paths from the manifest. For each
missing owner WAV, it displays one prompt, waits for speech, uses the production
endpoint assembler to stop after trailing silence, and writes mono 16 kHz
PCM16. It immediately decodes the result through `read_wav` and rejects empty,
clipped, or malformed captures. The owner may retry or skip a failed item.

Recording is the only interactive part of the repeatable benchmark. The
manifest and WAV hashes freeze the input for later unattended comparisons.

## Automated baseline lifecycle

The public `baseline` command is a parent supervisor. It performs these steps
in a fixed order:

1. Validate the config, manifest, baseline schedule, WAVs, required executables,
   locally installed models, artifact destination, and absence of a conflicting
   benchmark process. A tracked dirty path other than `config.json` fails
   preflight. It never downloads a model or dependency.
2. Record Git SHA and status, canonical config and hash, corpus and schedule
   hashes, Python/package/Ollama/driver versions, hardware identity, command
   arguments, and idle thresholds.
3. Sample the host for a continuous 60-second idle window. It may wait up to
   900 seconds. It never closes applications or changes Windows settings.
4. Start the resource sampler, then run each cold trial in a fresh Python child
   after stopping only the configured Ollama language model and confirming it
   is absent. Whisper and TTS lifetime ends with that child.
5. Run all warm trials in one fresh child so models remain resident. The exact
   schedule order is preserved.
6. Validate evidence completeness, calculate the registered summaries, stop
   only owned processes, and exit zero. Any invalid, incomplete, timed-out, or
   contaminated run exits non-zero and remains on disk.

If Ollama is unavailable, the supervisor may start `ollama serve`; it stops it
only when it owns that process. It never stops unrelated Ollama models except
the configured Vess language model at an explicit cold boundary.

Model children set the supported Hugging Face/Transformers offline environment
flags. A missing local weight or tokenizer cache therefore fails instead of
silently turning a baseline into a network-download benchmark.

Windows cannot reliably release CUDA model state in-process. Fresh-process
cold trials are therefore a correctness requirement, not an optimization.

## Measured pipeline boundary

The benchmark child constructs the production transcriber, `State`,
`OllamaClient`, conversation worker, `VoiceOutput`, and `AudioLoop`. Recorded
samples enter through the explicit utterance-processing boundary without
opening `sounddevice.InputStream`.

Cold latency starts immediately before child-process creation and ends at that
child's first silent-player call, so Python startup and real model construction
remain visible. Warm turn latency starts at recorded-utterance submission and
ends at the matching generation's first silent-player call. An interruption
row submits its registered second WAV at the registered offset and records
pause, decision, cancellation, replacement, and stale-worker-release events.

The real TTS engine synthesizes production PCM. A silent benchmark player uses
the generated sample rate and frame count to preserve real-time playback
pacing, one-ahead backpressure, delivery receipts, and interruption timing
without making sound. It records the first player-call boundary; reports must
label this `silent_player_call`, never physical DAC onset.

A render probe ticks the production `FaceAnimator` against the same `State` at
30 fps and records tick duration and missed deadlines. It does not start the
web preview, image encoding, camera, detector, physical microphone, or physical
speaker. Those remain part of the final live smoke check.

Endpoint replay remains a separate production-assembler measurement. The
summary may present endpoint, transcription, LLM, TTS, playback-call, and
overall model-pipeline values together, but it must not add separately measured
durations and claim they are a sample-accurate physical end-to-end result.

## Resource gate and samples

The initial registered clean-host gate requires one continuous 60-second
window with CPU p95 at or below 20%, GPU-utilization p95 at or below 10%, at
least 6144 MiB available system RAM, and at most 2048 MiB dedicated VRAM used
before model loading. Samples and thresholds are written before the first
trial. If the gate cannot pass within 900 seconds, the attempt is stored as
`contaminated_environment` and no model trial runs.

Runtime sampling uses only the Python standard library and `nvidia-smi` already
provided by the NVIDIA driver. The default interval is 100 ms. Each row
contains monotonic and wall timestamps, CPU utilization, total and available
RAM, dedicated GPU utilization and memory, Windows shared-GPU memory when
available, and the child PID/run phase. Missing optional GPU fields are `null`
with a recorded reason; missing required NVIDIA data fails preflight on this
target machine.

Thresholds may be revised only before a comparison series begins. The report
hashes them. Runs with different threshold sets are not directly comparable
and must be labeled cross-protocol in any human summary.

## Evidence and anti-bias rules

Each attempt gets a new UTC timestamp plus random run ID beneath
`artifacts/voice-lab/baseline/`. Nothing overwrites an earlier attempt.

- `environment.json` records revision, dirty paths, config/corpus/schedule
  hashes, versions, hardware, thresholds, and evidence labels.
- `resources.csv` contains every host sample, including preflight and cleanup.
- `trials.jsonl` appends the schedule row before execution and completion or
  failure data afterward, preserving partial evidence after a crash.
- `summary.json` contains registered aggregates and validity decisions.
- `failure.json` is added when the supervisor exits non-zero.

All scheduled trials, timeouts, failures, and statistical outliers remain in
the raw evidence and denominator. The summary reports count, failures, median,
p95, and maximum for cold startup, transcription, LLM first clause, TTS worker
wait, first synthesis, first silent-player call, and total model-pipeline
latency. It also reports transcript/WER, response characters and words,
synthesized audio duration/RTF, VRAM peak/headroom, RAM minimum, CPU/GPU p95,
render p95, and missed render deadlines.

The tool does not choose a winner. A comparison is directly valid only when
`protocol_version`, corpus, schedule, thresholds, and every non-experimental
config field match. The intended variable is recorded before either run.
Cross-protocol output is descriptive and cannot promote a default. Generated
response length is retained so shorter answers cannot masquerade as a model or
placement speedup.

Percentiles use the deterministic nearest-rank definition over every completed
trial. Failed trials remain in the failure denominator and are never converted
to an invented duration.

Listening comparisons randomize human-facing labels and store the identity key
separately. Naturalness is never inferred from latency or RTF.

## Failure handling and cleanup

Every model and turn boundary has a finite timeout. `Ctrl+C`, timeout, child
crash, missing telemetry, resource-sampler failure, an unaccepted recorded
utterance, or cleanup failure writes the current evidence and exits non-zero.
The supervisor
first requests graceful shutdown, waits a bounded grace period, and may then
terminate only a child PID it created. It never searches for and kills generic
Python, browser, editor, or user application processes.

The configured Ollama model is stopped only at registered cold-run boundaries
and final cleanup. A pre-existing Ollama server remains running. Artifact
validation rejects the run if trial counts, phase transitions, hashes, sample
coverage, or required metrics are incomplete.

## Endpoint semantics

Replay feeds fixed-size blocks through the same `UtteranceAssembler` used by live Vess and appends enough final silence to flush the final utterance. For each corpus item and silence setting it reports:

- emitted utterance count
- expected utterance count
- `premature_split` when emitted > expected
- `missed_split` when emitted < expected
- configured endpoint wait in milliseconds

The primary endpointing decision metric is segmentation correctness. The configured silence threshold itself is not presented as a magically measured acoustic latency.

## Whisper semantics

A Whisper variant loads once, then processes every corpus item. Reports include:

- transcript
- synthesis-independent transcription latency
- utterance duration
- realtime factor
- word error rate against the manifest reference

Corpus summaries keep owner speech and public speech distinguishable by `source`; they must not be collapsed into one score when making Vess-specific decisions.

## TTS and expression readiness

TTS rows preserve the performance cue (`expression`, `intensity`) alongside text. V1 does not alter Chatterbox expression behavior. This metadata exists so the next expressive-voice pass can render A/B variants from the exact same prompts without changing the corpus format.

## Cancellation semantics

Cancellation benchmarking targets engines exposing `synthesize_cancellable`. It starts one synthesis, requests cancellation after a deterministic delay, then reports `release_ms_after_cancel`: elapsed time from cancellation request until the synthesis call returns/raises and the worker is available again.

This is the hardware quantity corresponding to stale TTS head-of-line blocking. It does not claim CUDA kernels can be interrupted mid-kernel.

## Testing

Unit tests use synthetic numpy audio plus fake clocks, subprocesses,
transcribers, Ollama clients, TTS engines, players, resource readers, and
renderers. CI does not load Whisper, Ollama, Chatterbox, sounddevice, or NVIDIA
libraries. Tests prove corpus/schedule validation, endpoint segmentation,
recording overwrite rules, resource parsing and summaries, idle-window logic,
fresh cold-child isolation, one warm-child lifecycle, append-before-run
evidence, timeout/interrupt cleanup, comparison compatibility, and CLI exit
codes.

`baseline --dry-run` is the integration seam for CI. On the target RTX 3070
machine, acceptance proceeds in three explicit levels: dry-run, one cold plus
three warm hardware smoke trials, then the registered five-cold/thirty-warm
baseline. The full baseline does not begin until the smoke artifacts validate.

The pre-existing Windows SQLite temporary-file cleanup defect is repaired in a
separate prerequisite commit so the repository-default unit suite is green
before benchmark behavior is added. A locally modified `config.json` may still
fail the test that asserts conservative repository defaults; CI and a clean
worktree remain the authority for that assertion.

## Non-goals

- no web dashboard
- no automatic downloading of Common Voice/LibriSpeech
- no hidden resampling or format conversion
- no subjective "naturalness score"
- no automatic tuning that edits `config.json`
- no second GPU model or parallel Chatterbox instances
- no separate benchmark application, dashboard, database, or service
- no Windows scheduler or persistence across reboot
- no automatic reboot, power-plan change, driver change, or application closure
- no virtual audio driver or claim that silent playback measures physical DAC onset
- no automatic model/dependency download

Human listening remains authoritative for prosody and naturalness; the lab narrows candidates and produces identical WAVs for comparison.
