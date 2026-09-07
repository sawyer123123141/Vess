# Conversational Tool Loop Design

## Goal

Make Vess execute allowed tools from ordinary multi-turn conversation instead
of recognizing only self-contained imperative phrases. A correction such as
“I said turquoise” must be understood in the context of the preceding eye-color
request, validated, executed, and acknowledged only after the state changes.

This establishes the execution boundary needed for later read-only tools such
as web search without adding web access in this batch.

## Observed failure

The live transcript was first misrecognized as “I want your iCloud to be torque
always.” The next turn, “I said turquoise,” lacked a command verb, so the
current candidate gate sent it to ordinary chat. Vess then said it would change
its eyes even though no command-selection or command-execution event occurred
and the debug color remained pink.

The underlying issue is structural. The command selector sees only the current
utterance and runs only after a Python heuristic marks that utterance as a
candidate. The conversational model sees recent history but can produce only
text. It cannot request an action or observe an execution result.

A read-only local Ollama probe confirmed that the installed `qwen2.5:7b` can
use recent messages to turn “I said turquoise” into a structured
`set_color_hex` call with `#40E0D0`. Its 1.625-second duration is feasibility
evidence from one warm probe, not a latency benchmark.

## Chosen approach

Replace the current mood-only classification call with one structured turn
planner. The planner receives the bounded recent delivered conversation, the
current transcript, configured mood names, and the executable command catalog.
It returns one mood and at most one proposed command.

This is preferred over two alternatives:

- Expanding phrase heuristics would be fast but would continue to fail on
  corrections, pronouns, and new tools.
- Adding a universal command-selection call before the existing mood call would
  preserve current interfaces but add another model pass to ordinary turns.

The planner reuses a model call already present in the critical path. Clear
appearance commands retain the deterministic local fast path and do not require
planning.

## Scope

The first batch contains three changes:

1. Add a validated `TurnPlan` contract and an Ollama planner that includes
   recent delivered conversation.
2. Route a planned appearance command through the existing `CommandRegistry`
   while preserving its deterministic fast path and delivery lifecycle.
3. Add execution-integrity telemetry and focused tests for context,
   interruption, failure, and timeout behavior.

The batch does not add web search, shell execution, filesystem access, app
control, multiple tool calls in one turn, background tool execution, new model
providers, or new configuration. Appearance changes remain automatic because
they are bounded and reversible. Later read-only information tools may also run
automatically; future consequential actions will require a separate permission
design before they are exposed.

## Turn plan contract

The model-facing result has this logical shape:

```json
{
  "mood": "neutral",
  "tool_intent": true,
  "tool_call": {
    "name": "set_color_hex",
    "arguments": {"hex": "#40E0D0"}
  }
}
```

`mood` must be one configured mood. `tool_intent` distinguishes an attempted
action from ordinary conversation. `tool_call` is either `null` or an object
with exactly `name` and `arguments`. The planner may propose only entries in
the catalog supplied for that request. A no-tool plan requires
`tool_intent=false` and `tool_call=null`; a tool plan requires
`tool_intent=true` and a non-null call. Any inconsistent combination is
rejected.

Python remains the authority. A valid JSON shape is not permission to execute:
`CommandRegistry.validate()` must independently accept the command name,
argument names, types, and values. The planner cannot supply code, paths, shell
text, or an unregistered action.

The planner input contains only the bounded short-term turns already eligible
for `build_prompt()`. Interrupted history retains its existing status marker so
the planner does not assume unheard text was delivered. Durable facts are not
needed for tool resolution in this batch.

## Conversation flow

```text
transcript
  -> deterministic appearance match?
       yes -> freshness check -> validate -> execute -> confirmed reply
       no  -> plan(current transcript + recent delivered turns)
                -> update mood if fresh
                -> planned tool?
                     yes -> freshness check -> validate -> execute -> confirmed reply
                     no  -> stream ordinary conversational response
```

A successful appearance tool continues to use its short deterministic response
(`Hex 40E0D0.`, `Brighter.`, and so on). This avoids a second generative pass and
ensures the acknowledgement describes the committed result. The result goes
through `DeliveryLedger` exactly like current commands, so it enters short-term
history only after playback receipts confirm what was heard.

The ordinary response prompt gains one explicit capability rule: Vess must not
claim that it changed state or used a tool unless the current turn includes a
verified execution result. This rule protects failure paths and prepares the
prompt contract for later informational tools.

## Interruption and atomicity

Planning is a blocking local-model operation on the conversation worker, as
mood classification is today. A newer request may supersede it. The worker
checks the generation immediately after planning and again under the existing
request lock before execution. A stale plan cannot mutate state, enqueue speech,
or record a successful execution.

Execution remains at most once for a generation. The durable
`command_executed` event is appended only after the registry has committed the
state mutation. If acknowledgement playback is interrupted, the state change
and execution event remain true while delivered conversation memory records
only audio confirmed by the delivery ledger.

## Failure and timeout behavior

- Planner timeout or transport failure records `turn_plan_error`, leaves mood
  unchanged, and produces a short deterministic retry response. It does not
  make a second free-form request.
- Malformed or internally inconsistent planner output records
  `turn_plan_rejected` and produces the same deterministic retry response.
- `tool_intent=true` with a missing or registry-rejected call produces the short
  honest failure response and does not invoke ordinary chat.
- An execution exception records `command_error`, finishes the generation
  cleanly, and never records `command_executed`.
- A stale plan records the existing stale-generation event and stops without
  side effects.

Only a valid no-tool plan may enter ordinary chat. The planner uses the existing
bounded Ollama request timeout. This batch does not add retries: a retry would
increase latency and could outlive the generation that requested the action.

## Telemetry and evidence integrity

Debug events identify `turn_plan_started`, `turn_plan_completed`,
`turn_plan_rejected`, and `turn_plan_error` with the generation ID. A completed
plan may record its selected command name but must not be labeled executed.
Only `command_executed`, written after the registry mutation succeeds, proves
the tool ran.

Live debug state remains the observable confirmation for appearance tools:
`eye_color`, `brightness`, and `pupil_scale`. Spoken text alone is never accepted
as execution evidence.

## Performance expectations

Normal conversational turns replace mood classification with planning, keeping
the same number of synchronous model calls before response generation. Clear
locally parsed commands remain faster because they bypass planning. Contextual
tool turns add no post-execution model call in this batch.

Planner prompts will be larger than mood-only prompts because they include
bounded history and the catalog. This may increase time to first clause. The
implementation must report planner duration separately so hardware acceptance
can compare it with the former mood-classification path. No speed, GPU-memory,
or responsiveness improvement is claimed until a live hardware run measures it.

## Verification

Focused tests must prove:

- the exact correction sequence resolves turquoise and executes once;
- ordinary conversation plans no tool and still streams a response;
- an explicit local command still bypasses the planner;
- planner mood output replaces the separate mood-classification call;
- unknown commands, extra fields, bad hex, and malformed plans never execute;
- planner failures never fall through to a free-form success claim;
- `tool_intent=true` with an invalid call cannot fall through to a success claim;
- a newer generation during planning cannot execute the stale tool;
- an execution exception and a planner timeout clean up thinking and generation
  state without a false success event;
- delivery memory contains only confirmed spoken acknowledgement text;
- debug and durable events distinguish planned, rejected, failed, and executed
  states.

After focused automated checks, one owner smoke run should use:

1. a misrecognized or ambiguous eye-color request followed by “I said
   turquoise”;
2. a clear direct hex request;
3. an interruption while contextual planning is in progress.

Acceptance requires the rendered state and `command_executed` event to agree,
no spoken promise without execution, no stale side effect after interruption,
and clean shutdown. Full hardware acceptance remains separate and pending.

## Expected benefit and risk

Expected benefit is high: commands become part of conversational context, false
success claims are prevented at the execution boundary, and later tools gain a
single validated routing seam. Implementation risk is medium because planning
replaces mood classification in every ordinary turn and therefore affects mood,
latency, interruption, and response fallback behavior.
