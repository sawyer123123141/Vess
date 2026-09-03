# Automated Voice Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (\`- [ ]\`) syntax for tracking.

**Goal:** Extend the existing Voice Lab with one-time owner-corpus recording and an unattended, evidence-preserving cold/warm benchmark of Vess's real local voice pipeline.

**Architecture:** Keep the public surface in tools/voice_lab.py and split reusable logic by responsibility: manifest protocol, host telemetry, evidence, recording, headless adapters, one-process trial execution, and parent supervision. The parent validates and records the environment, waits for a registered idle window, and owns fresh cold children plus one warm child; each child constructs the production transcriber, conversation, TTS, audio-loop, and face animator but replaces physical input/output with committed WAVs and silent real-time playback.

**Tech Stack:** Python 3.11, unittest, standard-library argparse/ctypes/csv/hashlib/json/subprocess/threading/time/uuid/wave, NumPy, nvidia-smi, existing Vess production modules.

**Spec:** docs/superpowers/specs/2026-09-02-voice-lab-design.md

## Global Constraints

- Do not modify live Vess behavior, State semantics, conversation policy, or repository config defaults.
- Do not add a dashboard, service, scheduler, database, virtual-audio driver, runtime dependency, or model download.
- Accept benchmark input only as mono 16 kHz 16-bit PCM WAV.
- The registered full schedule is exactly 5 cold trials and 30 warm trials: 10 direct, 10 ordinary, 5 multi-clause, and 5 interruption.
- Every primary scheduled transcript begins with one configured wake phrase; interruption audio enters through handle_barge_in_utterance.
- A full or smoke attempt must use real local Whisper, Ollama, and configured TTS construction paths; unit tests and dry-run must not load them.
- Default idle sampling is 100 ms; acceptance requires a continuous 60-second window with CPU p95 <= 20%, GPU utilization p95 <= 10%, available RAM >= 6144 MiB, and idle dedicated VRAM <= 2048 MiB, with a 900-second maximum wait.
- The runner may stop only the configured Ollama model at registered cold boundaries and may terminate only child/server PIDs it created.
- Model children set HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, and HF_DATASETS_OFFLINE=1.
- Cold latency is measured immediately before CreateProcess/Popen through the child's first silent-player call; warm latency is submission through the matching first silent-player call.
- The physical-output boundary must be labeled silent_player_call, never DAC onset.
- Every attempt writes a new append-only directory and retains failures, outliers, partial trials, and cleanup evidence.
- Direct comparison requires identical protocol, corpus, schedule, thresholds, and non-experimental config; the tool never chooses a winner.
- Preserve the owner's modified config.json without staging, overwriting, or normalizing it.

## File Map

- brain/facts.py — explicitly close short-lived SQLite read/schema connections on Windows.
- tests/test_durable_memory.py — regression proving the temporary database directory releases immediately.
- voice_lab/corpus.py — corpus plus baseline schedule dataclasses, validation, canonical hashes, and WAV loading.
- tests/test_voice_lab_corpus.py — protocol counts, references, wake-gate, interruption, and hash tests.
- voice_corpus/manifest.example.json — committed example containing a structurally valid 5/30 schedule.
- voice_lab/runtime.py — Windows CPU/RAM/GPU readers, resource rows, background sampling, and continuous idle gate.
- tests/test_voice_lab_runtime.py — parser, percentile, missing optional field, reset, timeout, and sampler tests.
- voice_lab/evidence.py — exclusive attempt creation, atomic JSON, flushed CSV/JSONL appends, summaries, validation, and comparison checks.
- tests/test_voice_lab_evidence.py — crash survivability, nearest-rank, denominators, completeness, and compatibility tests.
- voice_lab/recording.py — interactive missing-owner-WAV capture through the production endpoint assembler.
- tests/test_voice_lab_recording.py — overwrite, retry, skip, clipping, empty capture, and lazy sounddevice tests.
- voice_lab/adapters.py — silent real-time AudioPlayer implementation, telemetry sink, and 30 fps render probe.
- tests/test_voice_lab_adapters.py — pacing, receipts, pause/resume/discard, first-call event, and render deadlines.
- voice_lab/session.py — child JSON protocol, production graph construction, one trial, warm sequence, and bounded shutdown.
- tests/test_voice_lab_session.py — injected fake graph tests for ordinary, multi-clause, interruption, timeout, and metric attribution.
- voice_lab/supervisor.py — preflight, lock, environment fingerprint, idle gate, Ollama ownership, cold/warm children, and cleanup.
- tests/test_voice_lab_supervisor.py — fake process/resource/Ollama tests for lifecycle and failure safety.
- tools/voice_lab.py — record/baseline parser and command dispatch.
- tests/test_voice_lab_cli.py — parser, dry-run, smoke selection, exit codes, and artifact-path tests.
- voice_corpus/README.md, PLAN.md, STATUS.md — operator procedure, roadmap placement, and verified state.

---

### Task 1: Close SQLite connections before Windows temporary cleanup

**Files:**
- Modify: brain/facts.py:9,104-156
- Modify: tests/test_durable_memory.py

**Interfaces:**
- Consumes: sqlite3.connect(path, timeout=1.0)
- Produces: unchanged FactMemory public API; every known_keys, relevant_facts, and _ensure_schema connection is closed before returning.

- [ ] **Step 1: Add a Windows-release regression test**

~~~python
def test_read_connections_release_database_before_directory_cleanup(self) -> None:
    directory = tempfile.TemporaryDirectory()
    root = Path(directory.name)
    path = root / "memory.sqlite3"
    memory = FactMemory(path, lambda _text, _known: [])
    self.assertEqual(memory.known_keys(), ())
    self.assertEqual(memory.relevant_facts("anything"), [])
    memory.close()

    directory.cleanup()

    self.assertFalse(root.exists())
~~~

- [ ] **Step 2: Run the durable-memory module and confirm the current Windows failure**

Run: python -m unittest tests.test_durable_memory -v

Expected before the fix: at least one PermissionError from TemporaryDirectory cleanup because memory.sqlite3 remains open.

- [ ] **Step 3: Explicitly close every short-lived connection**

~~~python
from contextlib import closing

with closing(sqlite3.connect(self._path, timeout=1.0)) as connection:
    rows = connection.execute("SELECT key FROM facts ORDER BY key").fetchall()
~~~

Use the same closing wrapper in relevant_facts and _ensure_schema. Keep the existing _run try/finally connection.close unchanged.

- [ ] **Step 4: Run focused and repository-default tests**

Run: python -m unittest tests.test_durable_memory -v

Expected: 5 tests pass and no cleanup warning/error.

Run: python -m unittest discover -s tests

Expected on a clean config: all tests pass. With the owner's local config, only the known repository-default config assertion may fail; no durable-memory cleanup errors may remain.

- [ ] **Step 5: Commit only the prerequisite**

~~~powershell
git add brain/facts.py tests/test_durable_memory.py
git commit -m "fix: close durable memory read connections"
~~~

Expected: config.json remains unstaged.

---

### Task 2: Register and hash the fixed corpus schedule

**Files:**
- Modify: voice_lab/corpus.py
- Modify: tests/test_voice_lab_corpus.py
- Modify: voice_corpus/manifest.example.json

**Interfaces:**
- Produces: BaselineTrial(trial_id: str, audio_id: str, category: str, interrupt_audio_id: str | None, interrupt_after_ms: float | None).
- Produces: BaselineSchedule(protocol_version: int, cold: tuple[BaselineTrial, ...], warm: tuple[BaselineTrial, ...]).
- Produces: CorpusManifest(path: Path, items: tuple[CorpusItem, ...], baseline: BaselineSchedule | None).
- Produces: load_corpus_manifest(path: Path, *, require_baseline: bool = False, wake_variants: tuple[str, ...] = ()) -> CorpusManifest.
- Preserves: load_manifest(path: Path) -> list[CorpusItem] as a compatibility wrapper.
- Produces: canonical_manifest_hash(manifest: CorpusManifest) -> str and canonical_schedule_hash(schedule: BaselineSchedule) -> str using UTF-8 JSON with sort_keys=True and separators=(",", ":").

- [ ] **Step 1: Add schedule validation tests**

~~~python
def _valid_baseline() -> dict[str, object]:
    warm = [
        {"trial_id": f"direct-{index:02}", "audio_id": "wake", "category": "direct"}
        for index in range(1, 11)
    ]
    warm += [
        {"trial_id": f"ordinary-{index:02}", "audio_id": "wake", "category": "ordinary"}
        for index in range(1, 11)
    ]
    warm += [
        {"trial_id": f"multi-{index:02}", "audio_id": "wake", "category": "multi_clause"}
        for index in range(1, 6)
    ]
    warm += [
        {
            "trial_id": f"interrupt-{index:02}",
            "audio_id": "wake",
            "category": "interrupt",
            "interrupt_audio_id": "stop",
            "interrupt_after_ms": 250,
        }
        for index in range(1, 6)
    ]
    return {
        "protocol_version": 1,
        "cold": [
            {"trial_id": f"cold-{index:02}", "audio_id": "wake", "category": "ordinary"}
            for index in range(1, 6)
        ],
        "warm": warm,
    }

def test_registered_schedule_has_fixed_counts_and_references(self) -> None:
    payload = {
        "items": [
            {"id": "wake", "audio": "wake.wav", "transcript": "Hey Vess, explain rain."},
            {"id": "stop", "audio": "stop.wav", "transcript": "Stop."},
        ],
        "baseline": _valid_baseline(),
    }
    manifest = self._write_manifest(payload)
    loaded = load_corpus_manifest(
        manifest,
        require_baseline=True,
        wake_variants=("hey vess",),
    )
    self.assertEqual(len(loaded.baseline.cold), 5)
    self.assertEqual(len(loaded.baseline.warm), 30)
~~~

Add separate assertions for duplicate trial IDs, missing audio IDs, wrong category counts, non-positive interruption offsets, interruption fields on non-interruption rows, protocol_version other than 1, and primary reference text without a configured wake phrase.

- [ ] **Step 2: Run corpus tests and verify RED**

Run: python -m unittest tests.test_voice_lab_corpus -v

Expected: ImportError for load_corpus_manifest or missing BaselineSchedule.

- [ ] **Step 3: Implement immutable protocol parsing and canonical hashing**

~~~python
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

def load_manifest(path: Path) -> list[CorpusItem]:
    return list(load_corpus_manifest(path).items)
~~~

Parse the item map first, then the schedule. Require version 1, five cold rows, thirty warm rows, exact warm category counts, globally unique non-empty trial IDs, existing audio references, positive interrupt_after_ms only for interruption rows, and a normalized wake prefix on every primary scheduled transcript. Hash canonical relative audio names and protocol fields rather than absolute machine paths.

- [ ] **Step 4: Commit a valid example and run tests**

The example uses two owner items, repeats stable audio IDs across rows, includes all 35 unique trial IDs, and contains exactly the category counts above.

Run: python -m unittest tests.test_voice_lab_corpus -v

Expected: all corpus tests pass.

Run: python -m compileall -q voice_lab

Expected: no output and exit code 0.

- [ ] **Step 5: Commit the registered protocol**

~~~powershell
git add voice_lab/corpus.py tests/test_voice_lab_corpus.py voice_corpus/manifest.example.json
git commit -m "voice-lab: register baseline schedule"
~~~

---

### Task 3: Sample Windows resources and enforce a continuous idle window

**Files:**
- Create: voice_lab/runtime.py
- Create: tests/test_voice_lab_runtime.py

**Interfaces:**
- Produces: IdleThresholds(sample_interval_seconds: float = 0.1, window_seconds: float = 60.0, timeout_seconds: float = 900.0, cpu_p95_max: float = 20.0, gpu_p95_max: float = 10.0, available_ram_mib_min: float = 6144.0, dedicated_vram_mib_max: float = 2048.0).
- Produces: ResourceSample(monotonic_ns: int, wall_time_utc: str, cpu_percent: float, ram_total_mib: float, ram_available_mib: float, gpu_percent: float, dedicated_vram_mib: float, shared_gpu_mib: float | None, shared_gpu_unavailable_reason: str | None, child_pid: int | None, phase: str).
- Produces: WindowsResourceReader.sample(child_pid: int | None, phase: str) -> ResourceSample.
- Produces: ResourceSampler(reader, interval_seconds, on_sample) with start(), set_context(child_pid, phase), stop().
- Produces: wait_for_idle(reader, thresholds, on_sample, *, monotonic=time.monotonic, sleep=time.sleep) -> tuple[ResourceSample, ...].

- [ ] **Step 1: Write deterministic reader and idle-window tests**

~~~python
def test_idle_window_resets_after_one_busy_sample(self) -> None:
    thresholds = IdleThresholds(
        sample_interval_seconds=1.0,
        window_seconds=3.0,
        timeout_seconds=8.0,
    )
    samples = [
        sample(cpu=5, gpu=2, ram=8000, vram=1000),
        sample(cpu=5, gpu=2, ram=8000, vram=1000),
        sample(cpu=90, gpu=2, ram=8000, vram=1000),
        sample(cpu=5, gpu=2, ram=8000, vram=1000),
        sample(cpu=5, gpu=2, ram=8000, vram=1000),
        sample(cpu=5, gpu=2, ram=8000, vram=1000),
    ]
    accepted = wait_for_idle(
        FakeReader(samples),
        thresholds,
        list.append,
        monotonic=StepClock(),
        sleep=lambda _seconds: None,
    )
    self.assertEqual(len(accepted), 3)
    self.assertTrue(all(row.cpu_percent == 5 for row in accepted))
~~~

Also test nvidia-smi CSV parsing, Windows FILETIME CPU deltas, GlobalMemoryStatusEx values, optional shared-GPU null reason, nearest-rank p95 gate behavior, sampler context labels, reader failure, and timeout.

- [ ] **Step 2: Run runtime tests and verify RED**

Run: python -m unittest tests.test_voice_lab_runtime -v

Expected: ModuleNotFoundError for voice_lab.runtime.

- [ ] **Step 3: Implement the stdlib readers and gate**

Use ctypes.windll.kernel32.GetSystemTimes for total CPU deltas and GlobalMemoryStatusEx for RAM. Run exactly:

~~~text
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,name,driver_version --format=csv,noheader,nounits
~~~

Reject missing, multi-row, non-numeric, or non-zero NVIDIA output on the target machine. Read the Windows GPU Adapter Memory Shared Usage counter from one owned long-running PowerShell Get-Counter process; cache its latest value between 100 ms samples. If that optional counter is absent, store null and the captured reason while keeping dedicated NVIDIA data mandatory.

The gate retains only the current contiguous candidate window. A candidate row must satisfy RAM and dedicated-VRAM limits; once the window spans 60 seconds, compute nearest-rank CPU/GPU p95 across the retained rows and accept only when both p95 limits pass. On failure, discard the candidate window and continue until timeout.

- [ ] **Step 4: Run deterministic tests**

Run: python -m unittest tests.test_voice_lab_runtime -v

Expected: all tests pass without requiring an NVIDIA GPU because command and ctypes readers are injected.

- [ ] **Step 5: Commit host telemetry**

~~~powershell
git add voice_lab/runtime.py tests/test_voice_lab_runtime.py
git commit -m "voice-lab: gate baseline on idle resources"
~~~

---

### Task 4: Preserve append-only evidence and compute registered summaries

**Files:**
- Create: voice_lab/evidence.py
- Create: tests/test_voice_lab_evidence.py

**Interfaces:**
- Produces: AttemptStore.create(root: Path, now_utc: datetime, run_id: str) -> AttemptStore using an exclusive directory.
- Produces: write_environment(payload: dict[str, object]), append_resource(sample: ResourceSample), append_trial(payload: dict[str, object]), write_summary(payload: dict[str, object]), write_failure(kind: str, message: str, phase: str).
- Produces: nearest_rank(values: Sequence[float], percentile: float) -> float.
- Produces: summarize_trials(rows: Sequence[dict[str, object]]) -> dict[str, object].
- Produces: validate_attempt(schedule: BaselineSchedule, trial_events: Sequence[dict[str, object]], mode: str) -> list[str].
- Produces: comparison_compatibility(left: dict[str, object], right: dict[str, object], intended_variable: str) -> tuple[bool, tuple[str, ...]].

- [ ] **Step 1: Write evidence and anti-bias tests**

~~~python
def test_trial_is_durable_before_execution_and_failure_is_appended(self) -> None:
    store = AttemptStore.create(self.root, self.now, "abc123")
    store.append_trial({"event": "scheduled", "trial_id": "cold-01"})
    store.append_trial(
        {"event": "failed", "trial_id": "cold-01", "failure": "turn_timeout"}
    )
    lines = [
        json.loads(line)
        for line in (store.path / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    self.assertEqual([row["event"] for row in lines], ["scheduled", "failed"])

def test_nearest_rank_keeps_outliers(self) -> None:
    self.assertEqual(nearest_rank([10, 20, 30, 400], 95), 400)
~~~

Add tests that failures remain in denominators, incomplete phase transitions invalidate an attempt, smoke expects 1 cold/3 warm but full expects 5/30, protocol/hash/threshold/config mismatches reject direct comparison, the named intended config field may differ, and response-length/audio-duration metrics remain in summaries.

- [ ] **Step 2: Run evidence tests and verify RED**

Run: python -m unittest tests.test_voice_lab_evidence -v

Expected: ModuleNotFoundError for voice_lab.evidence.

- [ ] **Step 3: Implement exclusive, flushed artifact writes**

~~~python
def append_trial(self, payload: dict[str, object]) -> None:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    with self._trials_path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(encoded + "\n")
        output.flush()
        os.fsync(output.fileno())

def nearest_rank(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("nearest_rank requires at least one value")
    rank = max(1, math.ceil((percentile / 100.0) * len(ordered)))
    return ordered[rank - 1]
~~~

Write environment.json, summary.json, and failure.json by creating a sibling .tmp file, flushing/fsyncing it, and os.replace into the attempt directory. Create resources.csv with a fixed header before sampling and append/flush every row. Never rewrite trials.jsonl.

- [ ] **Step 4: Run evidence tests**

Run: python -m unittest tests.test_voice_lab_evidence -v

Expected: all tests pass, including reopening files immediately after a simulated crash.

- [ ] **Step 5: Commit evidence handling**

~~~powershell
git add voice_lab/evidence.py tests/test_voice_lab_evidence.py
git commit -m "voice-lab: preserve baseline evidence"
~~~

---

### Task 5: Record and validate the owner corpus

**Files:**
- Create: voice_lab/recording.py
- Create: tests/test_voice_lab_recording.py

**Interfaces:**
- Produces: CaptureResult(samples: np.ndarray, clipped_fraction: float, peak: float).
- Produces: capture_utterance(audio_settings: dict[str, object]) -> CaptureResult; sounddevice is imported only inside this function.
- Produces: record_owner_corpus(manifest: CorpusManifest, audio_settings: dict[str, object], *, replace: bool, capture: Callable = capture_utterance, input_fn: Callable[[str], str] = input, output: Callable[[str], None] = print) -> dict[str, int].
- Produces WAV files atomically as mono 16 kHz PCM16.

- [ ] **Step 1: Write fake-capture interaction tests**

~~~python
def test_existing_audio_is_not_overwritten_without_replace(self) -> None:
    existing = self.root / "wake.wav"
    existing.write_bytes(b"keep")
    manifest = corpus_manifest(existing)
    calls = []
    result = record_owner_corpus(
        manifest,
        {"sample_rate": 16000},
        replace=False,
        capture=lambda _settings: calls.append(True),
        input_fn=lambda _prompt: "",
        output=lambda _message: None,
    )
    self.assertEqual(existing.read_bytes(), b"keep")
    self.assertEqual(calls, [])
    self.assertEqual(result["skipped_existing"], 1)
~~~

Add fake captures for accepted PCM, all-silence retry, peak >= 0.999 clipping retry, operator skip, explicit replacement, temp-file cleanup, and immediate read_wav validation. Patch sys.modules so tests prove importing recording.py does not import sounddevice.

- [ ] **Step 2: Run recording tests and verify RED**

Run: python -m unittest tests.test_voice_lab_recording -v

Expected: ModuleNotFoundError for voice_lab.recording.

- [ ] **Step 3: Implement endpoint-driven capture and atomic WAV output**

capture_utterance opens the configured sounddevice.InputStream, feeds copied mono float32 blocks to the production UtteranceAssembler, and stops at its first emitted utterance or max_utterance_seconds. record_owner_corpus shows the manifest transcript, accepts Enter to record, R to retry after validation failure, and S to skip. Reject fewer than 0.10 seconds of audible samples, zero-length output, non-finite values, or clipped_fraction above 0.01.

Write to audio-name.tmp.wav, close it, validate through read_wav with a CorpusItem pointing at the temporary path, then replace the destination only after acceptance. Remove only that owned temporary file on failure.

- [ ] **Step 4: Run recording and corpus tests**

Run: python -m unittest tests.test_voice_lab_recording tests.test_voice_lab_corpus -v

Expected: all tests pass; no physical input device is opened.

- [ ] **Step 5: Commit corpus recording**

~~~powershell
git add voice_lab/recording.py tests/test_voice_lab_recording.py
git commit -m "voice-lab: record owner corpus safely"
~~~

---

### Task 6: Simulate real-time playback and measure render health

**Files:**
- Create: voice_lab/adapters.py
- Create: tests/test_voice_lab_adapters.py

**Interfaces:**
- Produces: TelemetrySink.record(event: str, **payload: object), wait_for(predicate: Callable[[tuple[dict[str, object], ...]], bool], timeout_seconds: float) -> tuple[dict[str, object], ...], snapshot() -> tuple[dict[str, object], ...].
- Produces: SilentRealtimePlayer(telemetry: TelemetrySink, *, chunk_frames: int = 256, clock=time.perf_counter, wait=time.sleep) implementing AudioPlayer.
- Produces: RenderProbe(animator: FaceAnimator, state: State, telemetry: TelemetrySink, *, fps: float = 30.0) with start() and stop().

- [ ] **Step 1: Write player and renderer tests**

~~~python
def test_silent_player_reports_first_call_and_preserves_duration(self) -> None:
    clock = FakeClock()
    telemetry = TelemetrySink(clock=clock)
    player = SilentRealtimePlayer(telemetry, chunk_frames=4, clock=clock, wait=clock.sleep)
    receipt = player.play(np.ones(8, dtype=np.float32), 8, 7)
    self.assertEqual(receipt.status, "completed")
    self.assertEqual(receipt.frames_completed, 8)
    self.assertEqual(clock.elapsed, 1.0)
    first = telemetry.snapshot()[0]
    self.assertEqual(first["event"], "silent_player_call")
    self.assertEqual(first["generation_id"], 7)
~~~

Add concurrent pause/resume/discard tests checking frame counts and exact generation IDs. Add a fake animator whose 40 ms tick at 30 fps produces one missed deadline, while a 2 ms tick produces none.

- [ ] **Step 2: Run adapter tests and verify RED**

Run: python -m unittest tests.test_voice_lab_adapters -v

Expected: ModuleNotFoundError for voice_lab.adapters.

- [ ] **Step 3: Implement production-compatible adapters**

SilentRealtimePlayer copies one-dimensional float32 samples, records silent_player_call before its first wait, advances in chunk_frames/sample_rate intervals, and returns PlaybackReceipt with started/completed/total frames. pause_for_interruption sets an event, waits at most one second for play to publish a paused receipt, and retains the exact remainder; resume continues from frames_completed; discard_paused clears only the retained waveform.

RenderProbe owns one thread. Each 1/30-second loop calls animator.tick(state, dt), records render_tick_ms, and increments render_missed_deadline when tick duration exceeds the frame budget. It never encodes, displays, or stores the returned frame.

- [ ] **Step 4: Run adapter and existing voice interruption tests**

Run: python -m unittest tests.test_voice_lab_adapters tests.test_voice_interruption tests.test_tts_pipeline -v

Expected: all tests pass.

- [ ] **Step 5: Commit headless adapters**

~~~powershell
git add voice_lab/adapters.py tests/test_voice_lab_adapters.py
git commit -m "voice-lab: add headless runtime adapters"
~~~

---

### Task 7: Execute trials through the real production voice graph

**Files:**
- Create: voice_lab/session.py
- Create: tests/test_voice_lab_session.py

**Interfaces:**
- Produces: TrialResult(trial_id: str, status: str, metrics: dict[str, object], events: tuple[dict[str, object], ...], error: str | None).
- Produces: SessionDependencies for injected config/mood/performance loaders, transcriber factory, Ollama client factory, voice runtime builder, animator factory, and clocks.
- Produces: BenchmarkSession(config, manifest, telemetry, dependencies=SessionDependencies.production()) with start(), run_trial(trial: BaselineTrial, timeout_seconds: float) -> TrialResult, close().
- Produces child command: python -m voice_lab.session --worker --manifest PATH --phase cold|warm.
- Child stdin accepts one JSON object per line: {"command":"trial","trial_id":"..."} or {"command":"close"}.
- Child stdout emits one JSON object per line: {"event":"ready"}, {"event":"trial_result","result":{...}}, then {"event":"closed"}.

- [ ] **Step 1: Write fake-graph session tests**

~~~python
def test_ordinary_trial_enters_audio_loop_and_finishes_on_matching_generation(self) -> None:
    graph = FakeVoiceGraph(transcript="Hey Vess explain rain", response="Water cycles.")
    session = BenchmarkSession(
        self.config,
        self.manifest,
        TelemetrySink(),
        dependencies=fake_dependencies(graph),
    )
    session.start()
    result = session.run_trial(self.schedule.warm[0], timeout_seconds=1.0)
    session.close()
    self.assertEqual(graph.audio.utterance_ids, ["wake"])
    self.assertEqual(result.status, "completed")
    self.assertEqual(result.metrics["response_text"], "Water cycles.")
    self.assertEqual(result.metrics["playback_boundary"], "silent_player_call")
~~~

Add tests that multi-clause completion waits for generation_playback_drained, interruption begins relative to silent_player_call and uses handle_barge_in_utterance, stale-generation playback never satisfies the replacement trial, every wait has a timeout, session.close order is render probe then VoiceRuntime.close, and child stdout contains only protocol JSON.

- [ ] **Step 2: Run session tests and verify RED**

Run: python -m unittest tests.test_voice_lab_session -v

Expected: ModuleNotFoundError for voice_lab.session.

- [ ] **Step 3: Construct the production graph without physical I/O**

SessionDependencies.production loads config.json, moods.json, and performance.json; constructs one _make_transcriber(config); supplies an audio_factory that creates AudioLoop with transcribe=that callable; supplies player_factory returning SilentRealtimePlayer; and calls main._build_voice_runtime with OllamaClient and no durable memory, command registry, camera, detector, display, web server, or triggers.

BenchmarkSession.start starts VoiceOutput, conversation, and RenderProbe but never AudioLoop.start and never prepare_acknowledgement. run_trial reads the committed WAV, calls AudioLoop.handle_utterance with authoritative perf_counter timestamps, waits for the matching generation's silent_player_call and generation_playback_drained, and derives transcription/LLM/TTS metrics from State debug telemetry plus player/delivery events.

- [ ] **Step 4: Implement interruption and result attribution**

For category interrupt, start a timer only after the primary generation's silent_player_call; after interrupt_after_ms, decode the registered interrupt WAV and call AudioLoop.handle_barge_in_utterance. Require clause_paused, barge_in decision, generation_cancelled, replacement silent_player_call, and a stale-worker release/cancellation event before success. Store primary and replacement generation IDs in TrialResult.

For every result store transcript, WER, response text/characters/words, synthesized frames/sample rate/audio seconds/RTF, transcription_ms, llm_first_clause_ms, tts_worker_wait_ms, tts_first_synthesis_ms, first_silent_player_ms, total_model_pipeline_ms, render p95/missed deadlines, and all lifecycle events. Missing required metrics changes status to failed rather than inventing zero.

- [ ] **Step 5: Run tests and commit**

Run: python -m unittest tests.test_voice_lab_session tests.test_main tests.test_audio tests.test_barge_in_flow -v

Expected: all tests pass with fake model components.

~~~powershell
git add voice_lab/session.py tests/test_voice_lab_session.py
git commit -m "voice-lab: execute headless pipeline trials"
~~~

---

### Task 8: Supervise cold/warm children, Ollama, locks, and cleanup

**Files:**
- Create: voice_lab/supervisor.py
- Create: tests/test_voice_lab_supervisor.py

**Interfaces:**
- Produces: BaselineMode values dry_run, hardware_smoke, full.
- Produces: SupervisorDependencies for Git, executable checks, resource reader/sampler, Popen, Ollama HTTP/process actions, clocks, and UUID.
- Produces: preflight(root: Path, config: dict[str, object], manifest: CorpusManifest, mode: str, dependencies) -> dict[str, object].
- Produces: run_baseline(root: Path, manifest_path: Path, mode: str, *, intended_variable: str | None = None, dependencies=SupervisorDependencies.production()) -> tuple[int, Path].

- [ ] **Step 1: Write lifecycle and safety tests**

~~~python
def test_full_run_uses_five_cold_children_and_one_warm_child(self) -> None:
    processes = FakeProcessFactory()
    code, attempt = run_baseline(
        self.root,
        self.manifest_path,
        "full",
        dependencies=fake_supervisor_dependencies(processes),
    )
    self.assertEqual(code, 0)
    self.assertEqual(processes.phases, ["cold"] * 5 + ["warm"])
    self.assertTrue((attempt / "summary.json").exists())
~~~

Add tests that dry_run starts no child/model, smoke selects first cold plus first direct/multi_clause/interrupt rows, a dirty tracked path other than config.json fails, a pre-existing Ollama server is never stopped, only the configured model is stopped, owned serve/child PIDs receive graceful close then targeted terminate after timeout, lock conflict fails, idle timeout writes contaminated_environment, offline env flags reach children, and every failure writes failure.json plus partial trial rows.

- [ ] **Step 2: Run supervisor tests and verify RED**

Run: python -m unittest tests.test_voice_lab_supervisor -v

Expected: ModuleNotFoundError for voice_lab.supervisor.

- [ ] **Step 3: Implement preflight and immutable environment capture**

Preflight performs, in order: exclusive lock creation; manifest/schedule/WAV validation; Python/ollama/nvidia-smi executable checks; git rev-parse HEAD and git status --porcelain; dirty-path rejection except config.json; artifact directory creation; canonical config/corpus/schedule/threshold hashes; package/Python/Ollama/driver/hardware capture; local Ollama model-list membership; writable artifact probe; and child import probe with offline flags.

The offline child probe resolves the configured faster-whisper cache through
its production model-name mapping and resolves the installed Chatterbox Turbo
repository through the package's from_pretrained metadata with
local_files_only=True. It imports constructors but performs no inference and
does not move weights to CUDA. A missing cache is a preflight failure rather
than a download attempt.

Write environment.json before the idle gate. Include mode, command arguments, intended_variable, Git SHA/status, dirty paths, config snapshot/hash, corpus/schedule/protocol hashes, thresholds, versions, hardware, optional telemetry reasons, playback_boundary="silent_player_call", and started_utc.

- [ ] **Step 4: Implement owned process lifecycle**

Wait for the idle window while appending samples. Start the continuous sampler. Before each cold row call Ollama's local API or ollama stop with exactly config["llm"]["model"], confirm it is absent, append the scheduled event, then create one cold child. Append its completed/failed event and close that child before the next row. Create one warm child and send every selected warm row in order.

Record launch_wall_ns immediately before each cold Popen call. The child
includes first_silent_player_wall_ns in its result; cold_start_to_first_audio_ms
is (first_silent_player_wall_ns - launch_wall_ns) / 1_000_000. Warm trials use
the child's perf_counter_ns submission and matching player-call values. Reject
negative or missing clock pairs instead of substituting parent pipe-arrival
time.

For a child timeout or Ctrl+C, send {"command":"close"}, wait five seconds, then call terminate only on that Popen object; wait another five seconds and call kill only on the same still-running PID. Stop ollama serve only when the supervisor's own Popen started it. In finally, stop the sampler, append cleanup state, validate evidence, write summary/failure, release the exact owned lock, and return non-zero on any missing metric or cleanup failure.

- [ ] **Step 5: Run tests and commit**

Run: python -m unittest tests.test_voice_lab_supervisor tests.test_voice_lab_evidence tests.test_voice_lab_runtime -v

Expected: all tests pass without starting a process, Ollama, or GPU query.

~~~powershell
git add voice_lab/supervisor.py tests/test_voice_lab_supervisor.py
git commit -m "voice-lab: supervise reproducible baseline runs"
~~~

---

### Task 9: Expose record, dry-run, smoke, and full commands

**Files:**
- Modify: tools/voice_lab.py
- Create: tests/test_voice_lab_cli.py

**Interfaces:**
- Adds: record --manifest PATH [--replace].
- Adds: baseline --manifest PATH [--dry-run | --smoke] [--intended-variable CONFIG_PATH].
- Preserves: endpoint, whisper, tts, and cancel behavior.
- Returns: 0 only for a valid completed attempt; non-zero for validation, contamination, trial, evidence, or cleanup failure.

- [ ] **Step 1: Write parser and dispatch tests**

~~~python
def test_baseline_modes_are_mutually_exclusive(self) -> None:
    parser = build_parser()
    with self.assertRaises(SystemExit):
        parser.parse_args(
            ["baseline", "--manifest", "voice_corpus/manifest.json", "--dry-run", "--smoke"]
        )

def test_dry_run_delegates_without_loading_models(self) -> None:
    args = build_parser().parse_args(
        ["baseline", "--manifest", "voice_corpus/manifest.json", "--dry-run"]
    )
    with patch("tools.voice_lab.run_baseline", return_value=(0, Path("attempt"))) as run:
        self.assertEqual(_run_baseline(args), 0)
    run.assert_called_once()
    self.assertEqual(run.call_args.args[2], "dry_run")
~~~

Add record overwrite dispatch, hardware_smoke selection, default full mode, intended-variable forwarding, printed artifact path, and non-zero propagation tests.

- [ ] **Step 2: Run CLI tests and verify RED**

Run: python -m unittest tests.test_voice_lab_cli -v

Expected: parser rejects record/baseline because those commands do not exist.

- [ ] **Step 3: Add lazy imports and concise console output**

Add record and baseline subparsers. Import recording and supervisor functions inside their command handlers so endpoint/whisper/tts/cancel startup stays unchanged. record loads current audio settings and the corpus manifest. baseline maps flags to exactly dry_run, hardware_smoke, or full and prints status plus the absolute attempt directory.

Catch ValueError and RuntimeError in main, print error: MESSAGE to stderr, and return 2. Let KeyboardInterrupt reach supervisor cleanup and return 130.

- [ ] **Step 4: Run CLI and full automated tests**

Run: python -m unittest tests.test_voice_lab_cli tests.test_voice_lab_corpus tests.test_voice_lab_recording tests.test_voice_lab_supervisor -v

Expected: all tests pass.

Run: python tools/voice_lab.py baseline --manifest voice_corpus/manifest.example.json --dry-run

Expected on the target repo: either a valid dry-run artifact with exit 0, or one precise preflight error such as missing WAV; no model loads, downloads, sound, or config edits.

- [ ] **Step 5: Commit the public workflow**

~~~powershell
git add tools/voice_lab.py tests/test_voice_lab_cli.py
git commit -m "voice-lab: automate baseline workflow"
~~~

---

### Task 10: Document, verify, and collect the first accepted baseline

**Files:**
- Modify: voice_corpus/README.md
- Modify: PLAN.md
- Modify: STATUS.md

**Interfaces:**
- Documents one operator path: record once, dry-run, hardware smoke, inspect validity, full baseline, one live mic/speaker check.
- Records exact artifact locations and makes no performance winner claim.

- [ ] **Step 1: Document the owner procedure and expected outputs**

voice_corpus/README.md must show:

~~~powershell
python tools/voice_lab.py record --manifest voice_corpus/manifest.json
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json --dry-run
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json --smoke
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json
~~~

For each command, document exit 0 meaning, common non-zero categories, the new artifact directory, the four evidence files, why silent_player_call is not DAC onset, why all other applications are left alone, and why the final live microphone/speaker smoke remains required.

- [ ] **Step 2: Update project roadmap/status without claiming unrun hardware work**

PLAN.md places automated Voice Lab baseline before voice-performance optimization. STATUS.md separates automated-test verification, target-machine dry-run, target-machine smoke, full 5/30 baseline, and final live smoke with checkboxes and artifact paths.

- [ ] **Step 3: Run clean automated verification**

Run: python -m unittest discover -s tests

Expected on a clean config: all tests pass. If run with the owner's config.json, record the single expected conservative-default assertion separately; zero SQLite cleanup, Voice Lab, or unrelated errors are allowed.

Run: python -m compileall -q brain voice_lab tools perception output

Expected: no output and exit code 0.

Run: git diff --check

Expected: no output and exit code 0.

- [ ] **Step 4: Run target-machine acceptance in order**

First copy manifest.example.json to the untracked/local voice_corpus/manifest.json and record the owner WAVs. Then run dry-run. Only after its artifact validates, run --smoke. Require exactly 1 completed cold and 3 completed warm rows with no missing metrics. Only after smoke validates, run the full command and require exactly 5 completed cold and 30 completed warm rows, summary valid=true, failure.json absent, and cleanup status complete.

Do not rerun selectively to hide a failure. Preserve each failed attempt, fix the cause in a separate commit, and begin a new run ID.

- [ ] **Step 5: Perform the one manual live check and commit docs**

Start ordinary Vess once with the same config. Confirm the configured microphone wakes Vess, speaker playback is audible, one interruption pauses/replaces speech, and the face remains responsive. Record only pass/fail and timestamp in STATUS.md; do not merge this subjective check into benchmark latency.

~~~powershell
git add voice_corpus/README.md PLAN.md STATUS.md
git commit -m "docs: add automated voice baseline procedure"
~~~

Final review commands:

~~~powershell
git status --short
git log --oneline origin/main..HEAD
git diff --stat origin/main...HEAD
git diff --check origin/main...HEAD
~~~

Expected: config.json is the only unrelated local modification; the branch contains the design, prerequisite fix, focused Voice Lab commits, and docs; diff-check is clean.
