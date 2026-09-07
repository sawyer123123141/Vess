# Expressive Voice Design

## Purpose

Vess already carries two kinds of expression through the speech pipeline:

- a persistent mood (`neutral`, `happy`, `sad`, `annoyed`, or `curious`), and
- a sentence-level performance cue (`neutral`, `curious`, `amused`, `playful`,
  `emphatic`, `thoughtful`, `sympathetic`, or `uncertain`).

Those cues currently animate the face, but Chatterbox Turbo synthesizes almost
every cue with identical settings. The only audible exception is a trailing
`[chuckle]` added to every sufficiently strong playful sentence. Live use also
showed assistant-like filler such as “Ready for more fun!” The result is a face
that performs more than the voice or wording does.

The first expressive-voice pass will make mood audible, preserve short-lived
sentence expression, and provide an A/B listening loop. Its initial profiles
will be deliberately noticeable, then softened per profile after owner review.

## Goals

- Let persistent mood color the whole response while sentence performance adds
  a temporary accent.
- Use only controls supported by the installed Chatterbox Turbo model.
- Keep expression data bounded, validated, deterministic at the queue boundary,
  and configurable without editing `config.json`.
- Keep old performance markers valid and prevent reserved metadata from being
  spoken.
- Reduce generic assistant wording without weakening factual correctness or the
  existing two-sentence response limit.
- Produce comparable WAVs and synthesis measurements for owner A/B listening.
- Preserve cancellation, playback attribution, cleanup, and benchmark evidence.

## Non-goals

- A final claim that any profile sounds natural before owner listening.
- DSP pitch shifting or time stretching in the first pass.
- Switching to the larger non-Turbo model or maintaining several conditioned
  voice models in GPU memory.
- Emotion-specific reference recordings in the first pass.
- Camera-driven squinting. That belongs to a later perception feature once the
  camera provides a trustworthy uncertainty signal.
- Replacing the existing mood classifier or adding a second classifier for TTS.

## Options considered

### 1. Native Turbo controls and event tags — selected

Chatterbox Turbo accepts temperature, top-p, top-k, and repetition penalty, and
supports native paralinguistic event tags. This keeps one model and adds no DSP
stage. The controls can change variation and delivery, but they do not guarantee
a particular emotional contour, so the result requires listening rather than a
naturalness claim.

### 2. Waveform pitch/rate processing — deferred fallback

Post-processing would make differences obvious and predictable. It would also
risk metallic or cartoonish artifacts, complicate cancellation timing, and make
an already synthetic voice sound less natural. It should be considered only if
native profiles remain indistinguishable after listening.

### 3. Larger model or several reference recordings — deferred experiment

The non-Turbo Chatterbox model exposes direct exaggeration controls, and several
reference recordings could provide stronger natural expression. Both options
increase operational cost: more GPU pressure or owner recording work, model
conditioning, and a larger acceptance matrix. The accepted baseline already
peaks near the RTX 3070's reported VRAM capacity, so neither becomes a default
without a separate measured experiment.

## Data model

Add an immutable `VocalStyle` value with these Chatterbox-facing fields:

- `temperature`
- `top_p`
- `top_k`
- `repetition_penalty`
- optional `event_tag`

The neutral defaults match the installed Turbo defaults: temperature `0.8`,
top-p `0.95`, top-k `1000`, and repetition penalty `1.2`. Validation clamps
values to a deliberately bounded experimental range:

- temperature: `0.45..1.15`
- top-p: `0.75..1.0`
- top-k: `100..1000`
- repetition penalty: `1.05..1.5`

These bounds prevent malformed hand-edited definitions from creating extreme
sampling behavior. They are implementation safety limits, not claims about the
best-sounding values.

Each entry in `moods.json` may add an optional `voice` block containing absolute
base values. Each entry in `performance.json` may add an optional `voice` block
containing deltas from that base and an `events` list drawn from the global
allowlist. Performance deltas are multiplied by the existing
`PerformanceCue.intensity`, then the combined values are clamped. Missing blocks
preserve neutral Turbo behavior.

This keeps persistent character state with the existing mood definition and
transient delivery with the existing performance definition. `config.json`
remains untouched.

## Event-tag contract

Turbo's documented event vocabulary is limited to this allowlist:

`clear throat`, `sigh`, `shush`, `cough`, `groan`, `sniff`, `gasp`, `chuckle`,
and `laugh`.

The response marker gains a backward-compatible optional event:

```text
[[vess:playful]] That was clever.
[[vess:amused|chuckle]] That was clever.
```

The prompt tells the LLM that an event is optional, must fit the actual line,
and may appear at most once per response. The streaming parser independently
enforces the contract:

- unknown expressions degrade to neutral delivery;
- unknown or disallowed events are discarded while a valid expression remains;
- malformed markers are removed rather than spoken;
- only an event permitted by that expression's definition survives;
- after the first accepted event, later events in the same response are
  discarded;
- the engine receives a normalized bracketed tag and never raw model metadata.

This replaces the current behavior that mechanically adds a chuckle to every
strong playful clause.

## Runtime flow

```mermaid
flowchart LR
    U[User utterance] --> L[Ollama response stream]
    M[Persistent State mood] --> R[VocalStyle resolver]
    L --> P[Sentence marker parser]
    P --> C[PerformanceCue + optional event]
    C --> R
    R --> Q[Queue text + immutable VocalStyle]
    Q --> T[Chatterbox Turbo synthesis]
    Q --> F[Face performance during playback]
    T --> A[Audio player]
    A --> E[Delivery and cancellation evidence]
```

`VoiceOutput.enqueue` snapshots the current mood and resolves `VocalStyle`
before placing the clause on the synthesis queue. Later mood changes therefore
cannot restyle already queued audio. Immediate reaction to the current utterance
comes from its sentence performance cue; the persistent mood classifier still
runs after the response and colors later replies without adding latency before
the first clause.

The queue retains the visual `PerformanceCue` and the resolved vocal style as
separate values. Playback activates the face cue exactly as it does now. The TTS
engine receives the vocal style through an explicit engine contract. Kokoro and
legacy adapters accept the style but keep their current output until a measured,
engine-specific implementation exists.

Both ordinary and cancellable Chatterbox paths pass identical style arguments to
`model.generate`. A stale generation still checks cancellation at the existing
safe boundaries. Acknowledgements remain neutral and pre-cached.

## Initial profile intent

The first candidate pack will emphasize contrast while staying inside the
bounds:

- **happy / playful / amused:** brighter, more varied delivery; chuckle or laugh
  only when explicitly requested by a valid sentence marker.
- **sad / sympathetic:** steadier, less variable delivery; an occasional sigh
  only when explicitly requested.
- **annoyed / emphatic:** tighter sampling with firmer repetition control.
- **curious / uncertain / thoughtful:** more variation than neutral, without an
  automatic nonverbal sound.
- **neutral:** exact current Turbo defaults and the comparison control.

Exact candidate numbers belong in the implementation plan and audition
artifacts. They are not accepted defaults until the owner hears the same lines
across profiles.

## Wording changes

The stable identity prompt will tell Vess to use contractions and direct,
specific phrasing; avoid empty enthusiasm, canned acknowledgements, repeated
restatement, and automatic closing questions; and let mood affect phrasing
without announcing the mood. The rules will give concrete unwanted patterns
such as “Absolutely!”, “Ready for more fun!”, and “How can I help?” while
allowing those words when they genuinely answer the conversation.

Prompt changes will be evaluated through fixed conversational prompts saved with
their raw outputs for owner review. Unit tests will cover prompt assembly and
metadata safety, but will not pretend to measure naturalness.

## Audition workflow and evidence

Extend the existing `tools/voice_lab.py` CLI with an audition mode backed by the
same TTS engine and waveform helpers rather than introduce an unrelated
benchmark entry point. The audition mode will:

1. load the current mood and performance definitions without mutating them;
   accept a read-only config path so isolated branch code can use the owner's
   current local engine/device settings;
2. synthesize the same small registered phrase set in neutral and each selected
   mood/performance profile;
3. write one WAV per phrase/profile plus a JSON manifest containing code SHA,
   definition hashes, text, resolved style, event tag, synthesis time, sample
   count, duration, realtime factor, generation seed, and generation order;
4. use a new artifact directory and never overwrite prior evidence;
5. label output as subjective audition evidence, separate from the accepted
   hardware baseline.

The audition performs one unscored neutral warm-up before comparison audio. For
each registered phrase and take, every profile uses the same recorded random
seed. Profile order starts from a recorded deterministic shuffle and rotates
between phrase/take groups, so each profile occupies every ordinal position
once per complete rotation and one style is not consistently favored by warmer
caches or run position. Runtime conversation remains naturally stochastic;
seed control exists only in the developer audition path.

WAV filenames use opaque sample IDs. A separate answer-key JSON maps sample IDs
to resolved styles after listening, so the owner can compare clips without the
filename revealing the intended emotion. The machine-readable results retain
the same sample ID and complete parameters.

The owner will compare the pack blind where practical and mark each profile
“too weak,” “usable,” or “too theatrical.” Profiles are adjusted individually.
Only the selected set becomes the candidate default.

After selection, run focused automated tests, one hardware smoke, and the full
baseline only if the smoke is valid. Compare latency, cancellation, error rate,
and resource distributions to the accepted baseline. Naturalness and emotional
fit remain owner listening judgments.

## Failure behavior

- Missing or malformed individual voice fields use their neutral value before
  any valid mood or performance values are combined.
- Non-finite and out-of-range values are replaced or clamped before queueing.
- An unknown expression degrades to neutral face and voice delivery. An unknown
  or disallowed event is discarded without erasing an otherwise valid facial
  expression.
- Unsupported engines ignore the style explicitly and retain existing audio.
- A synthesis error records the resolved style and existing generation identity
  without changing cleanup behavior.
- Audition generation stops with a nonzero exit code when any requested WAV or
  manifest row fails; completed rows remain as evidence.

## Verification

Automated coverage will include:

- literal profile combinations and every clamp boundary;
- mood snapshots remaining stable while queued;
- old markers, optional-event markers, fragmented streaming markers, malformed
  markers, disallowed events, and the one-event-per-response limit;
- identical Chatterbox arguments on ordinary and cancellable paths;
- neutral acknowledgements and unchanged Kokoro behavior;
- stale-generation cancellation and performance cleanup;
- audition artifact identity, no-overwrite behavior, and failure persistence;
- prompt assembly without reserved metadata leaking into spoken text.

The existing focused LLM, performance, animator, TTS, cancellation, Voice Lab,
and supervisor suites run before any hardware audition. No latency or quality
improvement is claimed until the corresponding evidence exists.
