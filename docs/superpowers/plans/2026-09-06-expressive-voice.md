# Expressive Voice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Vess's persistent mood and sentence-level performance audibly affect Chatterbox Turbo, reduce canned assistant phrasing, and generate reproducible blind audition evidence before selecting final profiles.

**Architecture:** A new pure `VoiceStyleResolver` validates mood base profiles and performance deltas, then resolves an immutable `VocalStyle` when `VoiceOutput.enqueue` snapshots the current mood. The queued style is passed through the existing TTS and cancellation contracts to Chatterbox Turbo, while the visual `PerformanceCue` continues to activate only during physical playback. The existing Voice Lab CLI gains an audition path that writes matched-seed WAVs, opaque sample IDs, raw dialogue-review output, and complete identity/timing evidence without changing live configuration.

**Tech Stack:** Python 3.11, `unittest`, NumPy, PyTorch, Chatterbox Turbo 0.1.7, existing Vess voice pipeline and Voice Lab JSON/WAV artifacts.

**Spec:** `docs/superpowers/specs/2026-09-06-expressive-voice-design.md`

## Global Constraints

- Preserve `config.json`, `voice_corpus/manifest.json`, both owner WAVs, and both Git stashes byte-for-byte.
- Do not push or alter prior Voice Lab artifacts.
- Keep Chatterbox Turbo as the live engine; do not add a package or DSP stage.
- Turbo generation may use only temperature, top-p, top-k, repetition penalty, and the documented event allowlist.
- Clamp temperature to `0.45..1.15`, top-p to `0.75..1.0`, top-k to `100..1000`, and repetition penalty to `1.05..1.5`.
- Persistent mood supplies the base voice; sentence performance deltas are scaled by cue intensity.
- Resolve and queue an immutable style snapshot so later mood changes cannot restyle queued audio.
- Old `[[vess:expression]]` markers remain valid; malformed or unknown metadata must never be spoken.
- At most one valid paralinguistic event may reach TTS per response.
- Acknowledgements remain neutral and pre-cached.
- Preserve generation cancellation, playback attribution, delivery-ledger truth, and cleanup behavior.
- Treat audition naturalness and emotional fit as owner judgments. Report measured timing and resource data without claiming a quality or speed improvement.
- Do not rerun hardware smoke/full acceptance until the owner selects candidate profiles from the audition pack.

---

### Task 1: Mood-aware vocal style and synthesis contract

**Files:**
- Create: `voice_style.py`
- Create: `tests/test_voice_style.py`
- Modify: `moods.json`
- Modify: `performance.json`
- Modify: `performance.py`
- Modify: `main.py` in `_build_voice_runtime`
- Modify: `output/voice.py` in queue item types, `enqueue`, `_run`, `_speak`, and `_synthesize_text`
- Modify: `output/tts/base.py`
- Modify: `output/tts/chatterbox_turbo.py`
- Modify: `output/tts/kokoro.py`
- Modify: `tests/tts_fakes.py`
- Modify: `tests/test_main.py`
- Modify: `tests/test_voice.py`
- Modify: `tests/test_tts_pipeline.py`
- Modify: `tests/test_tts_chatterbox.py`
- Modify: `tests/test_tts_kokoro.py`
- Modify: `tests/test_stale_tts_preemption.py`

**Interfaces:**
- Produces: `VocalStyle(temperature: float, top_p: float, top_k: int, repetition_penalty: float, event_tag: str | None = None)`.
- Produces: `VoiceStyleResolver(moods: Mapping[str, object], performances: Mapping[str, object])` and `resolve(mood: str, performance: PerformanceCue) -> VocalStyle`.
- Changes: `TTSEngine.synthesize(text, performance, *, style: VocalStyle | None = None) -> SynthesisResult`.
- Changes: optional engine method `synthesize_cancellable(text, performance, should_cancel, *, style: VocalStyle | None = None) -> SynthesisResult`.
- Consumes later: Task 2 sets `PerformanceCue.event`; Task 3 calls the resolver directly for audition samples.

- [ ] **Step 1: Write resolver tests with literal expected profiles**

Create `tests/test_voice_style.py`. The production mutation these tests catch is a wrong base, wrong delta scaling, failure to clamp, or shared mutable style object.

```python
import math
import unittest

from performance import PerformanceCue, load_performance_definitions
from voice_style import NEUTRAL_VOCAL_STYLE, VocalStyle, VoiceStyleResolver


MOODS = {
    "neutral": {"voice": {}},
    "sad": {
        "voice": {
            "temperature": 0.60,
            "top_p": 0.85,
            "top_k": 450,
            "repetition_penalty": 1.25,
        }
    },
}


class VoiceStyleResolverTests(unittest.TestCase):
    def test_neutral_missing_fields_match_turbo_defaults(self):
        resolver = VoiceStyleResolver(MOODS, load_performance_definitions({"neutral": {}}))
        self.assertEqual(resolver.resolve("neutral", PerformanceCue()), NEUTRAL_VOCAL_STYLE)

    def test_performance_deltas_are_scaled_over_mood_base(self):
        performances = load_performance_definitions({
            "neutral": {},
            "sympathetic": {
                "intensity": 0.5,
                "voice": {
                    "temperature_delta": -0.16,
                    "top_p_delta": -0.08,
                    "top_k_delta": -450,
                    "repetition_penalty_delta": 0.04,
                },
            },
        })
        resolver = VoiceStyleResolver(MOODS, performances)
        self.assertEqual(
            resolver.resolve("sad", PerformanceCue("sympathetic", 0.5)),
            VocalStyle(0.52, 0.81, 225, 1.27),
        )

    def test_nonfinite_and_extreme_fields_use_defaults_then_clamp(self):
        moods = {"neutral": {"voice": {
            "temperature": math.nan,
            "top_p": 5,
            "top_k": -20,
            "repetition_penalty": math.inf,
        }}}
        resolver = VoiceStyleResolver(moods, load_performance_definitions({"neutral": {}}))
        self.assertEqual(
            resolver.resolve("neutral", PerformanceCue()),
            VocalStyle(0.8, 1.0, 100, 1.2),
        )

    def test_unknown_mood_uses_neutral_base_but_keeps_valid_performance(self):
        performances = load_performance_definitions({
            "neutral": {},
            "curious": {"intensity": 0.5, "voice": {"temperature_delta": 0.1}},
        })
        resolver = VoiceStyleResolver(MOODS, performances)
        self.assertEqual(
            resolver.resolve("missing", PerformanceCue("curious", 0.5)).temperature,
            0.85,
        )
```

- [ ] **Step 2: Run the new tests and observe the missing-module failure**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_voice_style
```

Expected: FAIL because `voice_style` does not exist.

- [ ] **Step 3: Implement the pure resolver and voice-profile validation**

Create `voice_style.py` with frozen values and private finite-number helpers. Parse definitions once in `VoiceStyleResolver.__init__`; do not reread JSON on each clause.

```python
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Mapping

from performance import PerformanceCue


@dataclass(frozen=True)
class VocalStyle:
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 1000
    repetition_penalty: float = 1.2
    event_tag: str | None = None

    def generate_kwargs(self) -> dict[str, float | int]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
        }


NEUTRAL_VOCAL_STYLE = VocalStyle()


@dataclass(frozen=True)
class _VoiceDelta:
    temperature: float = 0.0
    top_p: float = 0.0
    top_k: int = 0
    repetition_penalty: float = 0.0
    allowed_events: tuple[str, ...] = ()


_ZERO_DELTA = _VoiceDelta()
_TURBO_EVENTS = frozenset({
    "clear throat", "sigh", "shush", "cough", "groan",
    "sniff", "gasp", "chuckle", "laugh",
})


class VoiceStyleResolver:
    def __init__(self, moods: Mapping[str, object], performances: Mapping[str, object]) -> None:
        self._moods = _validated_mood_profiles(moods)
        self._performances = _validated_performance_profiles(performances)

    def resolve(self, mood: str, performance: PerformanceCue) -> VocalStyle:
        base = self._moods.get(mood, self._moods.get("neutral", NEUTRAL_VOCAL_STYLE))
        delta = self._performances.get(performance.expression, _ZERO_DELTA)
        intensity = _clamp(_finite(performance.intensity, 0.0), 0.0, 1.0)
        return VocalStyle(
            temperature=_clamp(base.temperature + delta.temperature * intensity, 0.45, 1.15),
            top_p=_clamp(base.top_p + delta.top_p * intensity, 0.75, 1.0),
            top_k=int(round(_clamp(base.top_k + delta.top_k * intensity, 100, 1000))),
            repetition_penalty=_clamp(
                base.repetition_penalty + delta.repetition_penalty * intensity,
                1.05,
                1.5,
            ),
        )
```

Implement the referenced helpers in the same module rather than leaving parsing in callers:

- `_finite(value, default)` rejects booleans, conversion errors, NaN, and infinities.
- `_clamp(value, low, high)` bounds a finite number.
- `_validated_mood_profiles` reads only the four absolute keys, uses the neutral Turbo default for each missing or invalid field, clamps every resulting field, and guarantees a `neutral` entry even if the raw mapping is malformed.
- `_validated_performance_profiles` reads only the four `*_delta` keys plus `events`; invalid deltas become zero, event names are normalized lowercase strings, deduplicated in source order, and intersected with `_TURBO_EVENTS`.
- Profile objects stored by the resolver are frozen. `resolve` builds a fresh frozen `VocalStyle`, so callers cannot mutate shared configuration.

Add direct tests for boolean/nonfinite rejection, missing-neutral fallback, source-order event deduplication, and immutability. Task 2 will consume `allowed_events`; Task 1 must preserve it even though cues cannot yet request events.

Extend `load_performance_definitions` so its cleaned entry retains a validated `voice` mapping with these keys and a tuple-valued `events`. Unknown keys are dropped.

- [ ] **Step 4: Add deliberately contrasting candidate profiles**

Add these absolute mood bases to `moods.json`:

```json
"neutral": { "voice": { "temperature": 0.80, "top_p": 0.95, "top_k": 1000, "repetition_penalty": 1.20 } },
"happy":   { "voice": { "temperature": 1.00, "top_p": 0.98, "top_k": 1000, "repetition_penalty": 1.15 } },
"sad":     { "voice": { "temperature": 0.60, "top_p": 0.85, "top_k": 450,  "repetition_penalty": 1.25 } },
"annoyed": { "voice": { "temperature": 0.72, "top_p": 0.88, "top_k": 500,  "repetition_penalty": 1.32 } },
"curious": { "voice": { "temperature": 0.92, "top_p": 0.98, "top_k": 1000, "repetition_penalty": 1.15 } }
```

Merge the `voice` member into each existing object; do not replace visual, prompt, decay, or movement members.

Add these performance deltas to `performance.json`, preserving all visual members:

```json
"neutral":     { "voice": { "temperature_delta": 0.00,  "top_p_delta": 0.00,  "top_k_delta": 0,    "repetition_penalty_delta": 0.00, "events": [] } },
"curious":     { "voice": { "temperature_delta": 0.08,  "top_p_delta": 0.02,  "top_k_delta": 0,    "repetition_penalty_delta": -0.04, "events": [] } },
"amused":      { "voice": { "temperature_delta": 0.12,  "top_p_delta": 0.03,  "top_k_delta": 0,    "repetition_penalty_delta": -0.04, "events": ["chuckle", "laugh"] } },
"playful":     { "voice": { "temperature_delta": 0.18,  "top_p_delta": 0.04,  "top_k_delta": 0,    "repetition_penalty_delta": -0.05, "events": ["chuckle", "laugh"] } },
"emphatic":    { "voice": { "temperature_delta": -0.08, "top_p_delta": -0.04, "top_k_delta": -250, "repetition_penalty_delta": 0.10, "events": [] } },
"thoughtful":  { "voice": { "temperature_delta": -0.12, "top_p_delta": -0.06, "top_k_delta": -350, "repetition_penalty_delta": 0.04, "events": [] } },
"sympathetic": { "voice": { "temperature_delta": -0.16, "top_p_delta": -0.08, "top_k_delta": -450, "repetition_penalty_delta": 0.04, "events": ["sigh"] } },
"uncertain":   { "voice": { "temperature_delta": 0.10,  "top_p_delta": 0.02,  "top_k_delta": -100, "repetition_penalty_delta": 0.02, "events": ["sigh", "gasp"] } }
```

- [ ] **Step 5: Run resolver and definition tests**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_voice_style tests.test_performance tests.test_main
```

Expected: PASS.

- [ ] **Step 6: Write failing queue-snapshot and engine-contract tests**

Add a real pipeline test that queues under `sad`, changes state to `happy` before synthesis is released, and asserts the engine received the sad style:

```python
def test_enqueue_snapshots_mood_style_before_worker_synthesis(self):
    gate = threading.Event()
    engine = BlockingStyleEngine(gate)
    state = State(mood="sad")
    voice = VoiceOutput(
        {}, state, RecordingLog(), engine=engine,
        style_resolver=VoiceStyleResolver(MOODS, PERFORMANCES),
        player=RecordingPlayer(),
    )
    voice.enqueue("I hear you.", generation_id=1, performance=PerformanceCue("sympathetic", 0.5))
    state.mood = "happy"
    gate.set()
    voice.close()
    self.assertEqual(engine.calls[0].style, VocalStyle(0.52, 0.81, 225, 1.27))
```

Update Chatterbox structural tests to require the exact keyword mapping on both synthesis paths:

```python
style = VocalStyle(1.0, 0.98, 900, 1.1)
engine.synthesize("hello", PerformanceCue(), style=style)
self.assertEqual(
    FakeTurboTTS.model.calls[-1],
    ("hello", {"temperature": 1.0, "top_p": 0.98, "top_k": 900, "repetition_penalty": 1.1}),
)
```

Mutation caught: resolving mood inside the worker after it changed, dropping a style in one TTS path, or passing unsupported Turbo arguments.

- [ ] **Step 7: Run the new contract tests and observe the signature failures**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_voice tests.test_tts_pipeline tests.test_tts_chatterbox tests.test_tts_kokoro tests.test_stale_tts_preemption
```

Expected: FAIL because `VoiceOutput` and engines do not accept or forward `style`.

- [ ] **Step 8: Thread immutable style through the runtime**

Update `TTSEngine` and concrete engine signatures with the optional keyword-only style. In `ChatterboxTurboEngine`, use `style or NEUTRAL_VOCAL_STYLE`, and call:

```python
model.generate(prepared, **resolved.generate_kwargs())
```

Use the exact same kwargs in `synthesize_cancellable`. Kokoro accepts and ignores the style. Update fake engines so tests record `(text, performance, style)` rather than silently accepting arbitrary arguments.

Construct one resolver in `main._build_voice_runtime` and pass it into `VoiceOutput` through a new keyword-only `style_resolver` argument. Preserve `VoiceOutput`'s lazy engine creation. In `VoiceOutput.enqueue`, hold `state.locked()` only long enough to copy `state.mood`, resolve the style after releasing the state lock, and put it beside the cue in the synthesis queue. Pass that exact queued object through `_run`, `_speak`, and `_synthesize_text`; never resolve again in a worker. Prepared acknowledgements use `NEUTRAL_VOCAL_STYLE`; acknowledgement and finish queue items carry that value only to keep the tagged union uniform. Add resolved values to `tts_started` and `tts_error` debug payloads so failed audio remains attributable. Leave the ready/playback queue and `_PlaybackContext` unchanged because facial activation still uses the original cue during physical playback.

- [ ] **Step 9: Run the complete focused style and pipeline set**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_voice_style tests.test_performance tests.test_main tests.test_voice tests.test_tts_pipeline tests.test_tts_chatterbox tests.test_tts_kokoro tests.test_stale_tts_preemption tests.test_voice_interruption tests.test_performance_flow
```

Expected: PASS with no hardware or model load.

- [ ] **Step 10: Review and commit Task 1**

Run:

```powershell
git diff --check
git diff --stat
git status --short
```

Confirm only Task 1 paths changed and `config.json` plus the owner corpus remain untouched. Commit:

```powershell
git add voice_style.py moods.json performance.json performance.py main.py output/voice.py output/tts/base.py output/tts/chatterbox_turbo.py output/tts/kokoro.py tests/test_voice_style.py tests/tts_fakes.py tests/test_main.py tests/test_voice.py tests/test_tts_pipeline.py tests/test_tts_chatterbox.py tests/test_tts_kokoro.py tests/test_stale_tts_preemption.py tests/test_voice_interruption.py tests/test_performance_flow.py
git commit -m "feat(voice): apply mood-aware Turbo styles"
```

---

### Task 2: Explicit speech events and less assistant-like wording

**Files:**
- Modify: `performance.py`
- Modify: `brain/llm.py` in `_IDENTITY_PROMPT`, `build_prompt`, `split_clauses`, `_consume_performance_prefix`, and `_finish_performance_prefix`
- Modify: `output/tts/chatterbox_turbo.py` in `_prepare_text`
- Modify: `voice_style.py`
- Modify: `tests/test_performance.py`
- Modify: `tests/test_llm.py`
- Modify: `tests/test_expressive_tts.py`
- Modify: `tests/test_proactive_conversation.py`

**Interfaces:**
- Changes: `PerformanceCue(expression: str = "neutral", intensity: float = 0.0, event: str | None = None)`.
- Changes: `cue_for_label(label, definitions, event: str | None = None) -> PerformanceCue`.
- Extends marker grammar: `[[vess:expression|event]]`; the existing `[[vess:expression]]` remains unchanged.
- Consumes: Task 1's validated `voice.events` and `VocalStyle.event_tag`.
- Produces: `split_clauses` emits at most one cue with a non-`None` event per invocation.

- [ ] **Step 1: Write failing parser tests for valid, invalid, fragmented, and repeated events**

Add table-driven cases to `tests/test_llm.py` with hand-derived expected clauses:

```python
def test_optional_performance_event_is_validated_and_limited_per_response(self):
    clauses = list(split_clauses([
        "[[vess:amused|chuckle]] That's good. "
        "[[vess:playful|laugh]] Very good."
    ], PERFORMANCES))
    self.assertEqual(clauses, [
        SpeechClause("That's good.", PerformanceCue("amused", 0.5, "chuckle")),
        SpeechClause("Very good.", PerformanceCue("playful", 0.65)),
    ])

def test_disallowed_event_keeps_valid_visual_expression(self):
    self.assertEqual(
        list(split_clauses(["[[vess:thoughtful|laugh]] Maybe."], PERFORMANCES)),
        [SpeechClause("Maybe.", PerformanceCue("thoughtful", 0.55))],
    )

def test_fragmented_event_marker_never_leaks_metadata(self):
    clauses = list(split_clauses(
        ["[[vess:amu", "sed|chuckle]] That's good."],
        PERFORMANCES,
    ))
    self.assertEqual(
        clauses,
        [SpeechClause("That's good.", PerformanceCue("amused", 0.5, "chuckle"))],
    )

def test_event_is_not_repeated_when_one_sentence_splits_at_a_comma(self):
    clauses = list(split_clauses(
        ["[[vess:amused|chuckle]] This opening is deliberately long enough, and it keeps going."],
        PERFORMANCES,
    ))
    self.assertEqual(clauses[0].performance.event, "chuckle")
    self.assertTrue(all(clause.performance.event is None for clause in clauses[1:]))
```

Add malformed, unknown expression, unknown event, and an end-of-stream marker case. Each expected string must contain no `[[vess:` text.

- [ ] **Step 2: Run parser tests and observe failures against the old marker grammar**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_llm tests.test_performance
```

Expected: FAIL because `PerformanceCue` has no event and the parser treats `expression|event` as an unknown label.

- [ ] **Step 3: Implement explicit event parsing and one-event enforcement**

Add the optional `event` field to the frozen cue. In `cue_for_label`, normalize the event to lowercase words, check membership in the selected expression's validated `voice.events`, and retain the expression when the event is rejected.

Parse a marker body with `partition("|")`; never split arbitrary spoken text. Track `event_used = False` locally inside each `split_clauses` invocation. Consume the budget only when a nonempty clause carrying a valid event is yielded. Immediately replace `current_cue` with a new cue whose event is `None` after that yield, including when the clause boundary is a comma and the visual expression continues. Replace all later marker events with `None`. Apply the same parsing in `_finish_performance_prefix`.

In `VoiceStyleResolver.resolve`, set `event_tag=f"[{performance.event}]"` only when the normalized event is in the selected expression's frozen `allowed_events`. Task 1's missing-event behavior remains neutral. Add a direct resolver test proving a hand-built cue with an invalid event produces `event_tag=None`; the parser is not the sole trust boundary.

- [ ] **Step 4: Write a failing Chatterbox event test and remove mechanical chuckles**

Replace the current “default playful cue adds one trailing chuckle” expectation with explicit behavior:

```python
def test_only_explicit_valid_event_changes_tts_text(self):
    engine, model = self.make_engine()
    engine.synthesize("Playful alone.", PerformanceCue("playful", 0.65))
    engine.synthesize(
        "Actually funny.",
        PerformanceCue("amused", 0.5, "chuckle"),
        style=VocalStyle(event_tag="[chuckle]"),
    )
    self.assertEqual(model.calls[0][0], "Playful alone.")
    self.assertEqual(model.calls[1][0], "Actually funny. [chuckle]")
```

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_expressive_tts
```

Expected: FAIL because playful still receives an automatic chuckle and explicit events do not exist.

- [ ] **Step 5: Make `_prepare_text` consume only resolved explicit events**

Delete `_PLAYFUL_CHUCKLE_MIN_INTENSITY`. Change `_prepare_text` to receive the resolved style and append its normalized `event_tag` once:

```python
@staticmethod
def _prepare_text(text: str, style: VocalStyle) -> str:
    if text and is_turbo_event_tag(style.event_tag):
        return f"{text} {style.event_tag}"
    return text
```

Expose one shared `is_turbo_event_tag` helper from `voice_style.py` rather than importing a private constant into the engine. Normal and cancellable paths call the same helper with the same style. Add an engine test proving an arbitrary hand-built `VocalStyle(event_tag="[not-real]")` cannot inject text into synthesis.

- [ ] **Step 6: Write prompt-output tests before changing wording**

Add tests against the produced prompt, which is the actual boundary consumed by Ollama:

```python
def test_prompt_requests_direct_conversational_wording_and_optional_events(self):
    prompt = build_prompt(CONFIG, MOODS, State(mood="sad"), "I had a rough day", performances=PERFORMANCES)
    self.assertIn("Use contractions and direct, specific phrasing", prompt)
    self.assertIn("Do not add empty enthusiasm", prompt)
    self.assertIn("at most one optional event", prompt)
    self.assertIn("[[vess:amused|chuckle]]", prompt)
    self.assertIn("Mood: sad", prompt)
```

Mutation caught: removing the natural-language constraint or failing to expose the validated event grammar to the LLM.

- [ ] **Step 7: Run the prompt test and observe the missing instructions**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_llm
```

Expected: FAIL on the new prompt assertions.

- [ ] **Step 8: Tighten the identity and response-format instructions**

Add these behaviors to `_IDENTITY_PROMPT` in connected prose:

```text
Use contractions and direct, specific phrasing. Do not add empty enthusiasm,
canned acknowledgements, repeated restatements, or an automatic closing
question. Avoid stock lines such as “Absolutely!”, “Ready for more fun!”, and
“How can I help?” unless those exact words genuinely fit the exchange. Let the
current mood affect word choice without announcing or explaining the mood.
```

Build the response-format section from validated performance definitions. Show ordinary markers for every expression and only the permitted event examples, including `[[vess:amused|chuckle]]`. State that an event is optional, must fit the sentence, and may appear once in the response. Do not instruct the model to emit raw bracketed TTS tags.

- [ ] **Step 9: Run all parser, prompt, proactive, and expressive-TTS tests**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_performance tests.test_llm tests.test_proactive_conversation tests.test_expressive_tts tests.test_performance_flow tests.test_tts_pipeline tests.test_stale_tts_preemption
```

Expected: PASS. Confirm existing no-performance mode still yields clean neutral clauses.

- [ ] **Step 10: Review and commit Task 2**

Run:

```powershell
git diff --check
git status --short
```

Inspect the complete prompt and parser diff for metadata leakage and ensure there is no second classifier. Commit:

```powershell
git add performance.py brain/llm.py voice_style.py output/tts/chatterbox_turbo.py tests/test_performance.py tests/test_llm.py tests/test_expressive_tts.py tests/test_proactive_conversation.py
git commit -m "feat(voice): make sentence delivery explicitly expressive"
```

---

### Task 3: Reproducible blind voice and dialogue audition

**Files:**
- Create: `voice_lab/audition.py`
- Create: `tests/test_voice_lab_audition.py`
- Modify: `tools/voice_lab.py`
- Modify: `tools/benchmark_tts.py`
- Modify: `tests/test_voice_lab_cli.py`
- Modify: `tests/test_tts_benchmark.py`
- Modify: `STATUS.md`

**Interfaces:**
- Produces: `AuditionProfile(name: str, mood: str, performance: PerformanceCue)`.
- Produces: `AuditionSample(sample_id: str, text_id: str, text: str, take: int, seed: int, order: int, profile: AuditionProfile, style: VocalStyle)`.
- Produces: `build_audition_schedule(profiles, texts, takes, schedule_seed, resolver) -> tuple[AuditionSample, ...]`; the resolver is required because every frozen sample records its resolved style.
- Produces: `CodeIdentity(head_sha: str, dirty: bool, diff_sha256: str | None)`.
- Produces: `AuditionDependencies(now_utc, new_run_id, code_identity, perf_counter, set_seed, write_wave_exclusive)` so unit tests control time, identity, randomness, timing, and I/O boundaries. These are callables with signatures `() -> datetime`, `() -> str`, `(Path) -> CodeIdentity`, `() -> float`, `(int) -> None`, and `(Path, SynthesisResult) -> None`.
- Produces: `run_audition(root, engine, resolver, *, takes, schedule_seed, client=None, skip_dialogue=False, config=None, config_source=None, dependencies=None) -> tuple[int, Path]`.
- Produces CLI: `python tools/voice_lab.py audition --takes 1 --schedule-seed 20260906`.
- Produces new immutable artifact directories under `artifacts/voice-lab/auditions/`.
- Consumes: Tasks 1–2 resolver, cue/event contract, Chatterbox engine contract, prompt builder, and existing `write_wave` measurement utilities.

- [ ] **Step 1: Write failing pure schedule tests**

Create `tests/test_voice_lab_audition.py` with literal schedules for a small fixture:

```python
def test_each_phrase_take_uses_the_same_seed_for_every_profile(self):
    schedule = build_audition_schedule(
        profiles=(NEUTRAL, SAD, PLAYFUL),
        texts=(("greeting", "Good morning."),),
        takes=2,
        schedule_seed=17,
    )
    grouped = {}
    for sample in schedule:
        grouped.setdefault((sample.text_id, sample.take), set()).add(sample.seed)
    self.assertEqual(grouped, {("greeting", 1): {17}, ("greeting", 2): {18}})

def test_sample_ids_and_filenames_do_not_reveal_profiles(self):
    schedule = build_audition_schedule(
        profiles=(NEUTRAL, SAD),
        texts=(("greeting", "Good morning."),),
        takes=1,
        schedule_seed=17,
    )
    self.assertEqual([sample.sample_id for sample in schedule], ["sample-001", "sample-002"])
    self.assertTrue(all(sample.profile.name not in sample.sample_id for sample in schedule))
```

Also assert the exact profile order for two complete rotations, repeatability for the same schedule seed, and a different initial order for a different schedule seed. Across any prefix of groups, the count of appearances in each ordinal position must differ by at most one.

- [ ] **Step 2: Run schedule tests and observe the missing module**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_voice_lab_audition
```

Expected: FAIL because `voice_lab.audition` does not exist.

- [ ] **Step 3: Implement schedule construction and seed isolation**

Define registered audition texts that exercise different delivery needs without changing meaning:

```python
AUDITION_TEXTS = (
    ("greeting", "Good morning. I was wondering when you'd show up."),
    ("support", "That sounds rough. You don't have to pretend it didn't hurt."),
    ("surprise", "Wait, you actually built the whole thing?"),
    ("pushback", "No, that doesn't make sense yet. Walk me through it."),
)
```

Register five mood-only profiles and the seven non-neutral performance profiles over neutral mood. Keep explicit event variants separate from their no-event controls: `amused`, `amused-chuckle`, `sympathetic`, and `sympathetic-sigh`.

Use zero-based `text_index` and `take_index` to derive one generation seed per `(text_id, take)` as `schedule_seed + take_index + text_index * takes`; assign that seed to every profile in the group. Obtain one initial profile order with `random.Random(schedule_seed).shuffle`, then rotate that order left by `group_index % len(profiles)` for each successive group. This preserves deterministic concealment while guaranteeing each profile occupies every ordinal position once per complete rotation; a plain fresh shuffle per group does not provide that guarantee. Assign opaque sequential sample IDs after rotation. `set_generation_seed(seed)` sets Python, NumPy, `torch.manual_seed`, and `torch.cuda.manual_seed_all` only inside the audition process immediately before synthesis.

- [ ] **Step 4: Write failing artifact-integrity and failure-persistence tests**

Use a real temporary directory and fake engine. Assert:

```python
def test_audition_writes_identity_results_and_separate_answer_key(self):
    code, artifact = run_audition(
        ROOT, FakeEngine(), RESOLVER, takes=1, schedule_seed=17,
        skip_dialogue=True, dependencies=FIXED_DEPENDENCIES,
    )
    self.assertEqual(code, 0)
    manifest = json.loads((artifact / "manifest.json").read_text())
    self.assertEqual(manifest["schedule_seed"], 17)
    self.assertEqual(manifest["code_sha"], "abc123")
    self.assertNotIn("profile", (artifact / "samples" / "sample-001.wav").name)
    self.assertTrue((artifact / "answer-key.json").exists())

def test_failed_sample_keeps_prior_rows_and_returns_nonzero(self):
    code, artifact = run_audition(
        ROOT, FailsOnSecondScoredEngine(), RESOLVER, takes=1, schedule_seed=17,
        skip_dialogue=True, dependencies=FIXED_DEPENDENCIES,
    )
    self.assertEqual(code, 1)
    self.assertEqual(len((artifact / "results.jsonl").read_text().splitlines()), 2)
    self.assertTrue((artifact / "failure.json").exists())
```

`FailsOnSecondScoredEngine` accepts the `Ready.` warm-up and raises on its second non-warm-up call. Add separate tests that a warm-up failure writes `failure.json` with zero scored rows, and that `KeyboardInterrupt` writes `interrupted.json`, retains prior rows plus the prewritten answer key, and propagates.

Mutation caught: overwriting evidence, omitting identity or seed, hiding a partial failure or interruption, losing the answer key, or leaking profile names through WAV filenames.

- [ ] **Step 5: Run artifact tests and observe the missing runner**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_voice_lab_audition
```

Expected: FAIL because `run_audition` and artifact writing are absent.

- [ ] **Step 6: Implement append-safe audition evidence**

Create a unique `<UTC timestamp>-<UUID>` directory with exclusive creation. `code_identity(root)` returns the exact `HEAD`, a dirty flag covering tracked and untracked files, and SHA-256 of the binary Git diff plus untracked path/content hashes; tests inject `CodeIdentity("abc123", False, None)`. Store these as `code_sha`, `code_dirty`, and `code_diff_sha256`. Hash `moods.json`, `performance.json`, and the fixed text schedule. Write `manifest.json` atomically before synthesis. Write the complete opaque-ID-to-profile `answer-key.json` atomically before synthesis as a separate file, so an interruption cannot leave completed WAVs impossible to identify. Perform one unscored neutral `Ready.` warm-up and record its timing/error in the manifest without mixing it into scored rows. If warm-up fails, write `failure.json` and return nonzero before scored synthesis.

For every scheduled sample:

1. set the matched generation seed;
2. time `engine.synthesize(text, performance, style=style)`;
3. write `samples/<sample_id>.wav` with exclusive destination semantics by opening the path as `xb` and calling `soundfile.write(handle, ..., format="WAV")`;
4. append and `fsync` a `results.jsonl` row containing sample ID, text ID, text, take, seed, generation order, resolved style, synthesis milliseconds, sample rate, sample count, duration, realtime factor, success, and error;
5. continue only after both the WAV handle and results row have been flushed.

On an ordinary sample failure, append the failed row, write `failure.json`, retain all completed WAVs/rows, and return nonzero. On `KeyboardInterrupt`, atomically write `interrupted.json` with the active sample ID, preserve prior evidence, and re-raise so `tools/voice_lab.py` returns 130. Never rewrite an existing artifact directory. A synchronous Turbo call has no safe in-process cancellation boundary, so the command must not claim a per-sample TTS timeout; the later owner run remains supervised manually and can be interrupted with preserved evidence.

- [ ] **Step 7: Add raw dialogue review using the real prompt boundary**

Add these fixed prompts:

```python
DIALOGUE_PROMPTS = (
    ("casual", "How are you?"),
    ("support", "I had a rough day."),
    ("explain", "Why does the sky change color?"),
    ("playful", "Tell me something funny about my messy desk."),
    ("disagree", "I think every problem can be fixed by restarting the computer."),
)
```

For each prompt, build the production prompt for a fresh controlled `State`, call the configured `OllamaClient`, preserve the raw streamed response, parse it through `split_clauses`, and append `dialogue-results.jsonl` with model, mood, input, raw response, cleaned clauses, expression/event cues, elapsed time, success, and error. Do not synthesize these variable outputs as part of the matched voice comparison. Dialogue failures make the command nonzero but do not delete TTS evidence.

Unit tests inject a fake client through `client`; collect `"".join(client.stream(prompt, config))`. Assert raw and cleaned values are both retained, stock response metadata is stripped from cleaned speech, and an error row survives. Use the production client's existing 60-second HTTP open timeout and record timeout failures like any other dialogue error; do not add a thread that cannot safely stop the underlying request.

- [ ] **Step 8: Add the Voice Lab CLI command**

Extend `build_parser`:

```python
audition = subparsers.add_parser("audition", help="generate blind expressive voice evidence")
audition.add_argument("--takes", type=int, default=1)
audition.add_argument("--schedule-seed", type=int, default=20260906)
audition.add_argument("--skip-dialogue", action="store_true")
audition.add_argument("--config", type=Path, default=ROOT / "config.json")
```

Validate `takes >= 1`. Add the dispatch branch in `main`. `_run_audition` reads the selected config without modifying it, loads repository mood/performance definitions, creates the configured engine and resolver, creates an `OllamaClient` unless `--skip-dialogue` is present, calls the exact `run_audition` interface above, and prints only the artifact path and completion/failure counts. The manifest records the selected config path and canonical content hash. This allows branch code to use the owner's protected local CUDA/Chatterbox config without copying or changing it.

Extend `tools.benchmark_tts.write_wave` with a keyword-only `exclusive: bool = False`. Preserve its current behavior by default; the audition dependency binds `exclusive=True`. Add one benchmark helper test that an existing path raises `FileExistsError` and retains its original bytes.

- [ ] **Step 9: Run focused Voice Lab tests**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_voice_lab_audition tests.test_voice_lab_cli tests.test_tts_benchmark tests.test_voice_lab_expressive tests.test_tts_benchmark_performance
```

Expected: PASS without loading hardware models.

- [ ] **Step 10: Run the complete hardware-free feature verification**

Run:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m unittest tests.test_voice_style tests.test_performance tests.test_llm tests.test_proactive_conversation tests.test_main tests.test_voice tests.test_tts_pipeline tests.test_tts_chatterbox tests.test_tts_kokoro tests.test_expressive_tts tests.test_stale_tts_preemption tests.test_voice_interruption tests.test_performance_flow tests.test_voice_lab_audition tests.test_voice_lab_cli tests.test_tts_benchmark tests.test_voice_lab_expressive tests.test_tts_benchmark_performance tests.test_voice_lab_session tests.test_voice_lab_supervisor tests.test_voice_lab_child
git diff --check
```

Expected: all selected tests PASS and `git diff --check` exits zero. Do not substitute the full test suite or a hardware run.

- [ ] **Step 11: Record implementation status and commit Task 3**

Add a newest-first `STATUS.md` entry containing:

- the three expressive-voice commit IDs;
- the exact focused test count and command;
- that candidate profiles are intentionally theatrical and await owner listening;
- that no hardware audition, acceptance rerun, quality win, or latency win is claimed;
- confirmation that protected file hashes and both stash IDs are unchanged.

Commit:

```powershell
git add voice_lab/audition.py tools/voice_lab.py tools/benchmark_tts.py tests/test_voice_lab_audition.py tests/test_voice_lab_cli.py tests/test_tts_benchmark.py STATUS.md
git commit -m "feat(voice-lab): add blind expressive audition"
```

- [ ] **Step 12: Stop for owner hardware audition**

Verify branch cleanliness and protected assets, then give the owner this PowerShell command to run with Codex, Vess, and other GPU-heavy applications closed:

```powershell
cd C:\Users\sawye\OneDrive\Documents\ChatGPT\vess\benchmark-hardening
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" tools\voice_lab.py audition --takes 1 --schedule-seed 20260906 --config C:\Users\sawye\Vess\config.json
```

Run the branch command from the isolated worktree because local `main` does not contain the audition command yet. Do not merge candidate profiles into local `main` before listening. Review the artifact for complete rows and failure markers, then ask the owner to listen to opaque WAV IDs before opening `answer-key.json`. Tune only profiles marked “too weak” or “too theatrical.” Once the owner selects profiles, rerun focused tests, integrate to local `main`, and use the existing standalone acceptance launcher for a new smoke/full comparison.
