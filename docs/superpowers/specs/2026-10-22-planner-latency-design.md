# Planner Latency Design

## Goal

Cut roughly 260-390ms from every ordinary conversational turn by shrinking what
the blocking pre-response planner call has to emit, without moving mood off
that call.

Mood stays where it is: decided before the reply, so it still reaches both the
response prompt and the TTS style for the turn that caused it. Nothing about
Vess's character, voice, model, hardware, or mood timing changes. The planner
simply stops spending 25 tokens to say that nothing happened.

## Why now

The owner's reason for stopping work on Vess was that responses felt slow and
unnatural, and that validating each change required talking to Vess in person.
This batch addresses the first half with a change that is fully verifiable by
automated test plus a scripted model measurement, with no microphone involved.

## Measured evidence

All figures below were measured on 2026-10-22 on the target machine
(Ryzen 5800X, RTX 3070 8GB) against the installed `qwen2.5:7b` through the
local Ollama HTTP API, using the planner prompt built from the real
`CommandRegistry.catalog()` and `moods.json`.

Warm planner calls, current contract:

| request | wall | prefill | output |
|---|---|---|---|
| `what are you looking at` | 729.5ms | 371 tok / 48.0ms | 25 tok / 616.2ms |
| `how has your day been` | 626.2ms | 371 tok / 40.2ms | 25 tok / 538.7ms |
| `turn your eyes orange` | 1014.1ms | 368 tok / 47.9ms | 35 tok / 929.3ms |

The same three requests through the committed `tools/measure_planner.py`, which
drives the real `OllamaClient.plan_turn` with an empty history, two runs each:

| label | median | min | max | output |
|---|---|---|---|---|
| conversational | 611.8ms | 603.0ms | 620.5ms | 20 tok |
| conversational_long | 624.7ms | 622.1ms | 627.2ms | 20 tok |
| tool | 1202.2ms | 1148.2ms | 1256.2ms | 35 tok |

The non-tool output is 20 tokens there against 25 in the hand-built prompt
above, because the script passes no conversation history. This is the
reproducible baseline; the hand-built figures are the live-shaped one.

Warm response generation for comparison, same session:

| | wall | prefill | output |
|---|---|---|---|
| response 1 | 2210.7ms | 386 tok / 237.2ms | 44 tok / 1175.2ms |
| response 2 | 1420.6ms | 386 tok / 47.4ms | 45 tok / 1294.2ms |
| response 3 | 742.2ms | 386 tok / 42.6ms | 23 tok / 657.7ms |

Supporting measurements:

- Sustained generation pegs the GPU: utilization median 95%, mean 89.6%,
  max 96%. The chip is not idle during a turn.
- VRAM with the desktop and `qwen2.5:7b` resident and nothing else: 7507MiB of
  8192MiB. This matches the previously recorded 7854MiB figure once CUDA
  Whisper and Chatterbox are added. VRAM remains the binding hardware
  constraint.
- Prefill is not a problem. 370-386 token prompts prefill in roughly 40ms, and
  alternating planner and response prompt shapes does not degrade it. A
  hypothesis that the two prompt shapes were thrashing the KV cache was tested
  and is false.
- Cold behavior is unrepresentative and excluded: one cold load measured
  53822.5ms, and the first call on a new prompt shape measured 4098.4ms.

Three conclusions follow.

1. Essentially all planner cost is output-token generation, not prefill, not
   model size, not GPU saturation. Generation runs at roughly 35-40 tok/s at
   realistic prompt length.
2. The planner spends 25 tokens on the common case. Its entire non-tool output
   is `{"mood": "neutral", "tool_intent": false, "tool_call": null}`.
3. The planner is on the critical path before response generation begins, so
   its full cost is added to time-to-first-clause. The existing
   `turn_plan_ms` debug value already measures this on live runs.

## Why mood stays pre-reply

An earlier draft of this document proposed moving mood classification after the
exchange, on the grounds that `PLAN.md` says:

> Mood is set automatically: after each exchange, one cheap LLM call classifies
> tone and returns a mood name from the list.

That would have been a regression, and the reason is worth recording so it is
not proposed again.

Mood does not only add a line to the response prompt. `output/voice.py:169`
reads `state.mood` at enqueue time and resolves the TTS style from the
per-mood `voice` block, which every entry in `moods.json` carries. Moving mood
after the exchange would synthesize each turn in the previous turn's voice.

`brain/llm.py:1016` also gates the barge-in sigh on `state.mood == "annoyed"`
for the current turn. Post-turn mood cannot satisfy that gate, so the sigh when
the owner talks over Vess would silently stop happening.

Two currently-passing tests encode this ordering as intended:
`tests/test_llm.py:1145`
(`test_current_utterance_mood_reaches_prompt_and_voice_before_reply`) and
`tests/test_llm.py:1190`
(`test_annoyed_barge_in_adds_one_sigh_to_the_first_clause`). `STATUS.md:997`
records the owner observing the current-turn ordering working, with sad, happy,
and annoyed classifications committed before their corresponding replies.

So the pre-reply ordering is not drift. It is a later, deliberate, observed fix
and `PLAN.md` is the older document. `PLAN.md` should be amended to describe
current behavior; that edit is the owner's and is not part of this batch.

## Chosen approach

Keep mood in the planner. Let the planner omit it when it should not change.

Mood changes rarely between consecutive turns, and the current contract pays
full price for that fact on every turn by restating the unchanged value plus
two nulls. The reduced contract makes both the mood key and the tool call
optional, so the common case is a very short object and a genuine mood change
still arrives before the reply, exactly as it does today.

Changes:

- the planner prompt instructs the model to include `mood` only when the
  turn's emotional meaning should change the current mood, and to omit it
  otherwise
- the prompt states the current mood so the model can judge "change" against
  something
- `_decode_turn_plan` accepts an absent `mood` key, and accepts an absent
  `tool_call` when `tool_intent` is false
- an absent `mood` resolves to the mood already in `State`, which
  `_apply_planned_mood` already treats as a no-op through its existing
  equal-mood early return
- the planner's `num_predict` is capped well below the response budget, since
  its longest legitimate output is a tool call

Expected non-tool output drops from 20-25 tokens to roughly 10. At the measured
35-40 tok/s that is a saving of about 260-390ms on every ordinary
conversational turn, with the pre-reply planner cost falling from roughly
610-730ms to roughly 350ms. The range is the spread between an empty history
and a populated one; `tools/measure_planner.py` measures the empty-history end,
so the live saving should land at or above its figure.

**Builder's call, made here:** the fallback at `brain/llm.py:957` currently
constructs `TurnPlan("neutral", False, None)`. It must fall back to the mood
already in `State`, not to `"neutral"`, or a planner timeout silently resets
mood. This is a latent bug in current behavior and is fixed as part of this
batch.

## Scope

In scope:

- the planner prompt gaining the current mood and the omit-unless-changed
  instruction
- `_decode_turn_plan` accepting the reduced contract
- absent mood resolving to current mood, including at the fallback site
- a `num_predict` cap for the planner
- committing the measurement script used above under `tools/` so the
  before-and-after comparison is reproducible without a microphone
- focused tests

Explicitly not in scope:

- moving mood off the pre-response call
- any post-turn mood classification
- changing the LLM, Whisper, or TTS model or any model setting
- TTS clause pipelining
- pre-rendered reflex audio
- the Voice Lab corpus, or any voice benchmark work
- starting the response before the planner returns (speculative start)
- a deterministic gate that skips the planner entirely
- any change to the command registry, its catalog, or its validation
- promoting the owner's local `config.json` experiment to a default
- amending `PLAN.md`

Speculative start and a planner-skipping gate were considered and cut.
Speculative start existed to break a mood coupling this batch deliberately
keeps, and it carried the worst failure mode available here: speaking a
conversational clause in answer to a command. A gate buys little once the
planner costs roughly 350ms, and the planner is what performs phonetic repair
of command arguments.

## Anti-goals

This batch fails, even if it is faster, if any of these become true:

- mood stops changing in response to conversation, or changes less readily
  than it does today
- a turn is spoken in a mood other than the one that turn established
- the barge-in sigh stops firing
- a command request is answered conversationally because the planner misread it
- a planner failure produces a free-form reply that claims an action occurred
- a planner failure or rejection changes mood
- a stale generation's mood is applied to a newer turn

## Contract

Planner output, no tool, mood unchanged - the common case:

```json
{"tool_intent": false}
```

Planner output, mood changing:

```json
{"mood": "sad", "tool_intent": false}
```

Planner output, tool proposed:

```json
{"tool_intent": true, "tool_call": {"name": "set_color_hex", "arguments": {"hex": "#40E0D0"}}}
```

`mood`, when present, must be one configured mood; an unrecognized value is
rejected rather than ignored, because the planner result is also what carries
tool intent and a malformed object should not be half-trusted.
`tool_intent=true` requires a non-null `tool_call`; `tool_intent=false`
requires `tool_call` absent or null. Any other combination is rejected as
`turn_plan_rejected`, as today.

Python remains the authority. `CommandRegistry.validate()` independently
accepts or refuses every proposed call, and a valid JSON shape is still not
permission to execute.

## Failure behavior

Unchanged from the conversational tool loop design, with one correction:

- planner timeout or transport failure records `turn_plan_error`, **leaves mood
  unchanged**, and produces the short deterministic retry response
- malformed or internally inconsistent output records `turn_plan_rejected` and
  leaves mood unchanged
- `tool_intent=true` with a missing or registry-rejected call produces the
  short honest failure response and does not invoke ordinary chat
- a stale plan records the existing stale-generation event and stops without
  side effects

## Telemetry

- existing `turn_plan_ms` at `brain/llm.py:1133` is the before-and-after
  measurement and needs no change
- existing `turn_plan_started`, `turn_plan_rejected`, `turn_plan_error`, and
  `mood_changed` events are preserved
- a planner result that omitted mood should be distinguishable in debug from
  one that restated it, so under-emission is observable in a live run rather
  than only in tests

## Verification

Automated, no microphone:

- `{"tool_intent": false}` decodes to a valid no-tool plan carrying the mood
  already in `State`
- `{"mood": "sad", "tool_intent": false}` decodes and changes mood before the
  reply, and that mood reaches both the response prompt and the TTS style -
  the existing test at `tests/test_llm.py:1145` must still pass unmodified
- the barge-in sigh still fires for an annoyed turn - the existing test at
  `tests/test_llm.py:1190` must still pass unmodified
- a restated unchanged mood is a no-op and emits no `mood_changed` event
- an unrecognized mood value is rejected as `turn_plan_rejected`
- `tool_intent=false` with a non-null `tool_call`, and `tool_intent=true` with
  an absent one, are both rejected
- a tool turn still resolves, validates, and executes exactly once
- the `I said turquoise` correction sequence still resolves and executes once
- an explicit local command still bypasses the planner
- a planner timeout and a planner rejection both leave mood unchanged, covering
  the `brain/llm.py:957` fallback
- a newer generation arriving during planning cannot apply the stale mood

Measured, scripted, no microphone, via the committed `tools/` script: warm wall
time and output token count for the same three requests above, under both the
old and new contract in one run rather than against the recorded numbers.
Expected non-tool output around 10 tokens and warm wall time around 300-350ms.

The measurement must also report `turn_plan_ms` from a live run, not only the
standalone script, because Ollama serializes requests per model and a saving
that reappears as queue delay is not a saving.

Suite baseline: the full suite is 545 tests. One currently fails because it
asserts config defaults against the owner's uncommitted local `config.json`.
That failure is pre-existing and unrelated; no new failures may appear.

Owner acceptance, once, at the end: one ordinary spoken exchange plus one
deliberate interruption, confirming mood still changes visibly and audibly on
the turn that caused it, the sigh still fires, and replies begin sooner. No
latency or naturalness improvement is claimed before that run.

## Expected benefit and risk

Expected benefit: roughly 260-390ms off time-to-first-clause on every ordinary
conversational turn, with no change to model, hardware, voice, or mood timing.

Risk is low-medium. No behavior is intentionally changed, so every anti-goal
above is a regression test rather than an accepted trade.

The one genuine risk is model compliance. A 7B told to omit a key when nothing
changed may either restate it redundantly, which is a harmless no-op, or
under-emit and leave mood static when it should have moved. Under-emission is
the failure that matters, because a face that never changes mood reads as
broken. It is why the telemetry above must make omission visible in a live run
and why the owner acceptance run includes an emotional turn.

Second risk, smaller: the decoder becomes newly permissive about absent keys,
and the planner is the execution boundary for every command. The invariant that
must not loosen is that an inconsistent plan is rejected outright and the
registry independently validates every call.

## Left to the builder

- the exact wording of the omit-unless-changed instruction, which is the
  compliance-critical sentence in the batch
- whether the current mood is stated in the planner prompt as a bare name or
  with its description
- the planner `num_predict` value
- how an omitted versus restated mood is represented in debug
- test file organization for the new cases
