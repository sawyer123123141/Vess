# Conversational Tool Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let Vess plan and execute one validated appearance tool from recent conversational context while preserving its direct-command fast path, mood behavior, interruption safety, and evidence integrity.

**Architecture:** Replace `ConversationWorker`'s mood-only classifier with one zero-temperature structured turn plan containing a mood and optional registry call. Explicit locally parsed commands still execute immediately; every proposed contextual call is independently validated and committed under the existing generation lock before Vess speaks a deterministic success response.

**Tech Stack:** Python 3.11, standard-library `urllib` and `json`, Ollama `qwen2.5:7b`, `unittest`, existing `CommandRegistry`, `State`, `DeliveryLedger`, and SQLite `EventLog`.

**Spec:** `docs/superpowers/specs/2026-09-07-conversational-tool-loop-design.md`

## Global Constraints

- The first batch exposes only the existing appearance registry; do not add web search, shell execution, filesystem access, app control, multiple tool calls, providers, dependencies, or configuration.
- Preserve `config.json`, `voice_corpus/manifest.json`, owner WAVs, and both Git stashes.
- Python validates every plan and `CommandRegistry` validates every proposed tool call; model output is never an authority boundary.
- Check generation freshness after planning and under the request lock immediately before execution.
- Speak success only after state mutation succeeds and append `command_executed` only after that commit.
- Keep delivered-memory accounting on the existing physical playback receipt path.
- Do not claim latency, GPU, or responsiveness improvements without a fresh hardware measurement.
- Full hardware acceptance remains pending.

---

## File structure

- Modify `brain/llm.py`: own the `TurnPlan` contract, Ollama planning request, plan validation, planner telemetry, mood application, contextual command routing, local response delivery, and no-false-tool-claim prompt rule.
- Modify `brain/commands.py`: retain deterministic explicit matching and remove the obsolete conversational candidate heuristic.
- Modify `tests/test_commands.py`: retain explicit parser and registry validation coverage while removing candidate-gate expectations superseded by planning.
- Modify `tests/test_command_selection.py`: replace the selector-only transport contract with strict turn-plan parsing and prompt tests.
- Modify `tests/test_command_flow.py`: prove explicit fast-path behavior, conversational correction handling, normal no-tool conversation, honest rejection, and stale planning behavior.
- Modify `tests/test_command_commit_atomicity.py`: retain atomic execution coverage with a planned command interface.
- Modify `tests/test_command_error_cleanup.py`: retain clean generation shutdown when planned execution fails.
- Modify `tests/test_llm.py`: prove planned mood behavior, deterministic planner failure, prompt capability wording, and update its shared fake client.
- Modify `tests/test_barge_in_flow.py` and `tests/test_voice_freshness.py`: update conversation-client fakes and preserve barge-in and stale-generation guarantees.
- Modify `STATUS.md`: record verified behavior, test evidence, remaining live smoke, and any measured limitations.

### Task 1: Strict turn-plan contract and Ollama request

**Files:**
- Modify: `brain/llm.py:1-380`
- Modify: `tests/test_command_selection.py:1-100`

**Interfaces:**
- Consumes: `ConversationTurn` objects with `user`, `assistant`, `status`, and `interrupted_clause`; registry catalog `dict[str, object]`; configured mood names `set[str]`.
- Produces: `TurnPlan(mood: str, tool_intent: bool, tool_call: dict[str, object] | None)` and `OllamaClient.plan_turn(transcript, turns, mood_names, catalog, config) -> TurnPlan | None`.

- [ ] **Step 1: Write failing plan-contract tests**

Replace selector-specific assertions with tests that cover a valid contextual
tool plan, a valid no-tool plan, and exact consistency rules:

```python
from state import ConversationTurn
from brain.llm import OllamaClient, TurnPlan

CONFIG = {"llm": {"model": "qwen2.5:7b", "keep_alive": -1}}
CATALOG = {
    "set_color_hex": {
        "arguments": {"hex": {"type": "string", "pattern": "^#[0-9A-Fa-f]{6}$"}}
    }
}


def recording_client(response_body):
    requests = []

    def opener(request, *, timeout):
        requests.append((request, timeout))
        return ReadResponse({"response": json.dumps(response_body)})

    return OllamaClient(opener=opener), requests


class CommandSelectionTests(unittest.TestCase):
    def test_planner_includes_delivered_history_and_returns_contextual_tool(self) -> None:
        client, payloads = recording_client({
            "mood": "neutral",
            "tool_intent": True,
            "tool_call": {
                "name": "set_color_hex",
                "arguments": {"hex": "#40E0D0"},
            },
        })
        turns = [ConversationTurn(1.0, "Set your eyes to turquoise", "Which color?")]

        result = client.plan_turn(
            "I said turquoise.", turns, {"neutral", "annoyed"}, CATALOG, CONFIG
        )

        self.assertEqual(result, TurnPlan(
            "neutral",
            True,
            {"name": "set_color_hex", "arguments": {"hex": "#40E0D0"}},
        ))
        payload = json.loads(payloads[0][0].data)
        prompt = payload["prompt"]
        self.assertIn("User: Set your eyes to turquoise", prompt)
        self.assertIn("Vess: Which color?", prompt)
        self.assertIn("Current request:\nI said turquoise.", prompt)
        self.assertEqual(payload["format"], "json")
        self.assertEqual(payload["options"]["temperature"], 0.0)

    def test_planner_accepts_only_consistent_exact_shapes(self) -> None:
        invalid = [
            {"mood": "neutral", "tool_intent": False, "tool_call": {}},
            {"mood": "neutral", "tool_intent": True, "tool_call": None},
            {"mood": "unknown", "tool_intent": False, "tool_call": None},
            {"mood": "neutral", "tool_intent": False, "tool_call": None, "extra": 1},
        ]
        for response in invalid:
            with self.subTest(response=response):
                client, _ = recording_client(response)
                self.assertIsNone(
                    client.plan_turn("hello", [], {"neutral"}, CATALOG, CONFIG)
                )

    def test_planner_accepts_valid_no_tool_plan(self) -> None:
        client, _ = recording_client({
            "mood": "annoyed", "tool_intent": False, "tool_call": None
        })
        self.assertEqual(
            client.plan_turn(
                "That was frustrating", [], {"neutral", "annoyed"}, {}, CONFIG
            ),
            TurnPlan("annoyed", False, None),
        )
```

- [ ] **Step 2: Run the tests and verify the new interface is absent**

Run:

```powershell
C:\Users\sawye\AppData\Local\Programs\Python\Python311\python.exe -m unittest tests.test_command_selection
```

Expected: failure because `TurnPlan` or `plan_turn` does not exist.

- [ ] **Step 3: Add the strict plan type and parser**

Add beside `SpeechClause` in `brain/llm.py`:

```python
@dataclass(frozen=True)
class TurnPlan:
    mood: str
    tool_intent: bool
    tool_call: dict[str, object] | None


def _decode_turn_plan(value: object, mood_names: set[str]) -> TurnPlan | None:
    if not isinstance(value, dict) or set(value) != {
        "mood", "tool_intent", "tool_call"
    }:
        return None
    mood = value.get("mood")
    intent = value.get("tool_intent")
    call = value.get("tool_call")
    if not isinstance(mood, str) or mood not in mood_names or type(intent) is not bool:
        return None
    if not intent and call is not None:
        return None
    if intent and (
        not isinstance(call, dict)
        or set(call) != {"name", "arguments"}
        or not isinstance(call.get("name"), str)
        or not isinstance(call.get("arguments"), dict)
    ):
        return None
    return TurnPlan(mood, intent, call)
```

Do not validate a command's authority here. That remains
`CommandRegistry.validate()`'s responsibility.

- [ ] **Step 4: Implement the zero-temperature planner request**

Add `OllamaClient.plan_turn()` and a private history formatter. Use the existing
`_payload()` and `_open()` path, `stream=False`, `format="json"`, and the
existing request timeout:

```python
def plan_turn(self, transcript, turns, mood_names, catalog, config):
    history = _planner_history(turns)
    prompt = (
        "Plan this Vess turn. Return JSON only, with exactly mood, tool_intent, "
        "and tool_call. Choose mood from " + ", ".join(sorted(mood_names)) + ". "
        "Use tool_intent true only when the user is asking Vess to perform an "
        "available action, including a correction to a recent action request. "
        "When false, tool_call must be null. When true, tool_call must contain "
        "exactly name and arguments. Never invent a command.\n"
        f"Available catalog: {json.dumps(catalog, sort_keys=True)}\n"
        f"Recent delivered conversation:\n{history or '(none)'}\n"
        f"Current request:\n{transcript}"
    )
    payload = self._payload(prompt, config, stream=False)
    payload["format"] = "json"
    payload["options"]["temperature"] = 0.0
    response = self._open(payload)
    try:
        body = json.loads(response.read())
    finally:
        response.close()
    if "error" in body:
        raise RuntimeError(str(body["error"]))
    try:
        decoded = json.loads(str(body.get("response", "")))
    except (json.JSONDecodeError, TypeError):
        return None
    return _decode_turn_plan(decoded, mood_names)
```

`_planner_history()` must mark interrupted assistant output as
`Vess (interrupted): ...` and include the existing warning only when an
interrupted clause was recorded. Keep the same bounded turns already returned
by `recent_conversation_turns()`; do not add a second memory policy.

- [ ] **Step 5: Run the planner tests**

Run the Task 1 command again. Expected: all tests pass.

- [ ] **Step 6: Commit the planner contract**

```powershell
git add -- brain/llm.py tests/test_command_selection.py
git commit -m "feat(tools): add contextual turn planner"
```

### Task 2: Conversation routing and verified local responses

**Files:**
- Modify: `brain/llm.py:15-170,600-940,1080-1130`
- Modify: `brain/commands.py:1-165`
- Modify: `tests/test_commands.py:60-105`
- Modify: `tests/test_command_flow.py:1-240`
- Modify: `tests/test_llm.py:290-380,540-750`

**Interfaces:**
- Consumes: `OllamaClient.plan_turn(...) -> TurnPlan | None` from Task 1 and `CommandRegistry.match_explicit()`, `validate()`, and `execute()`.
- Produces: `ConversationWorker._plan_turn(generation_id: int, user_request: str) -> TurnPlan | None`, `_try_explicit_command(generation_id: int, user_request: str, llm_started_at: float) -> bool`, `_execute_command(generation_id: int, call: CommandCall, llm_started_at: float) -> bool`, `_apply_planned_mood(mood: str, generation_id: int) -> None`, and `_deliver_local_response(generation_id: int, text: str, llm_started_at: float) -> None`.

- [ ] **Step 1: Write failing contextual-flow tests**

Refactor `RecordingClient` to record `plan_turn` calls and return a supplied
`TurnPlan`. Add the exact live correction sequence to a state that already
contains a delivered turn:

```python
def test_contextual_correction_executes_validated_tool_once(self) -> None:
    state = State()
    append_conversation_turn(
        state,
        "I want your iCloud to be torque always.",
        "Could you clarify what color you meant?",
        timestamp=time.time(),
        max_age_seconds=600,
        max_turns=8,
    )
    client = RecordingClient(plan=TurnPlan(
        "neutral",
        True,
        {"name": "set_color_hex", "arguments": {"hex": "#40E0D0"}},
    ))
    voice = DeliveringVoice()
    log = RecordingLog()
    worker = _worker(state, client, voice, log=log)
    voice.delivery_callback = worker.handle_delivery

    worker.start()
    worker.submit("I said turquoise.")
    worker.close()

    with state.locked():
        self.assertEqual(state.color, (64, 224, 208))
    self.assertEqual(client.stream_requests, 0)
    self.assertEqual([text for _, text in voice.clauses], ["Hex 40E0D0."])
    self.assertIn(("command_executed", {
        "name": "set_color_hex", "arguments": {"hex": "#40E0D0"}
    }), log.events)
```

Also change the ordinary-conversation test to expect exactly one planning call
with `TurnPlan("neutral", False, None)`, and preserve the explicit command test's
assertion that no planner or mood call occurs.

- [ ] **Step 2: Write failing mood and planner-failure tests**

In `tests/test_llm.py`, replace the shared fake's mood-client behavior with a
`plan_turn()` method and add these concrete worker tests:

```python
class PromptRecordingClient(FakeClient):
    def __init__(self, plan):
        self.plan = plan
        self.prompt = ""

    def plan_turn(self, transcript, turns, mood_names, catalog, config):
        return self.plan

    def stream(self, prompt, config):
        self.prompt = prompt
        return super().stream(prompt, config)


class MoodRecordingVoice(RecordingVoice):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.moods = []

    def enqueue(self, text, generation_id=None, performance=None):
        with self.state.locked():
            self.moods.append(self.state.mood)
        super().enqueue(text, generation_id, performance)


class PlanningFailureClient(FakeClient):
    def __init__(self, error):
        self.error = error
        self.stream_requests = 0

    def plan_turn(self, transcript, turns, mood_names, catalog, config):
        raise self.error

    def stream(self, prompt, config):
        self.stream_requests += 1
        return super().stream(prompt, config)


def test_planned_mood_reaches_prompt_and_voice_before_reply(self):
    state = State()
    client = PromptRecordingClient(plan=TurnPlan("annoyed", False, None))
    voice = MoodRecordingVoice(state)
    worker = ConversationWorker(
        {"personas": {"friendly": "Warm."}},
        {"neutral": {}, "annoyed": {"decay": 400}},
        state, RecordingLog(), client, voice, performances=PERFORMANCES,
    )
    worker.start()
    worker.submit("That was frustrating")
    worker.close()
    self.assertIn("Mood: annoyed", client.prompt)
    self.assertEqual(voice.moods, ["annoyed"])

def test_planner_failure_uses_deterministic_retry_without_streaming(self):
    state = State()
    client = PlanningFailureClient(TimeoutError("planner timed out"))
    voice = RecordingVoice()
    worker = ConversationWorker(
        {"personas": {"friendly": "Warm."}}, {"neutral": {}},
        state, RecordingLog(), client, voice, performances=PERFORMANCES,
    )
    worker.start()
    worker.submit("Tell me something")
    worker.close()
    self.assertEqual(client.stream_requests, 0)
    self.assertEqual(voice.clauses, [
        ("Sorry, I lost track of that. Try again?", "neutral")
    ])
    with state.locked():
        self.assertFalse(state.thinking)
    names = [event["event"] for event in state.debug_snapshot()["events"]]
    self.assertIn("turn_plan_error", names)
    self.assertNotIn("command_executed", names)
```

Add a prompt assertion for this exact capability rule:

```text
Never claim you changed state or used a tool unless a verified result for that
tool is included in the current request context.
```

- [ ] **Step 3: Run the flow tests and verify old routing fails**

Run:

```powershell
C:\Users\sawye\AppData\Local\Programs\Python\Python311\python.exe -m unittest tests.test_command_flow tests.test_llm
```

Expected: failures because the worker still calls `select_command()` and
`classify_mood()` and has no contextual plan path.

- [ ] **Step 4: Refactor the worker into explicit, planned, and response paths**

In `_respond()`:

```python
if self._try_explicit_command(generation_id, user_request, llm_started_at):
    return
plan = self._plan_turn(generation_id, user_request)
if not self._is_latest(generation_id):
    self._state.record_debug("stale_response_cancelled", generation_id=generation_id)
    return
if plan is None:
    self._deliver_local_response(
        generation_id, _PLAN_FAILURE, llm_started_at,
    )
    return
self._apply_planned_mood(plan.mood, generation_id)
if plan.tool_intent:
    registry = self._command_registry
    call = registry.validate(plan.tool_call) if registry is not None else None
    if call is None:
        self._finish_nonexecuted_command(
            generation_id, user_request, llm_started_at,
            reason="plan_rejected",
        )
        return
    self._execute_command(generation_id, call, llm_started_at)
    return
```

`_plan_turn()` must read bounded history using `_memory_limits()` and
`recent_conversation_turns()`, emit `turn_plan_started`, measure elapsed time
with `time.perf_counter()`, and emit exactly one of `turn_plan_completed`,
`turn_plan_rejected`, or `turn_plan_error`. `turn_plan_completed` records
`generation_id`, `duration_ms`, `mood`, `tool_intent`, and `tool_name` when
present. It also publishes the latest `turn_plan_ms` debug value. It must never
emit `command_executed`.

Extract the existing command mutation block into `_execute_command()`. Retain
the `_request_lock` freshness comparison around `registry.execute(call)`, then
append `command_executed` only after `execute()` returns. Use a shared
`_deliver_local_response()` for command success, command rejection, and planner
failure so each path clears thinking, records the first-clause timestamp,
registers generated text with `DeliveryLedger`, enqueues one neutral
`PerformanceCue`, finishes delivery and voice generation, and records
`llm_complete` exactly once. Its body is the shared lifecycle below:

```python
def _deliver_local_response(self, generation_id, text, llm_started_at):
    with self._state.locked():
        self._state.thinking = False
    self._record_first_clause_ready(
        generation_id, text, "neutral", llm_started_at
    )
    self._delivery.generated(generation_id, text)
    if self._performances is None:
        self._voice.enqueue(text, generation_id=generation_id)
    else:
        self._voice.enqueue(
            text, generation_id=generation_id, performance=PerformanceCue()
        )
    self._delivery.llm_finished(generation_id)
    self._voice.finish_generation(generation_id)
    self._state.record_debug("llm_complete", generation_id=generation_id)
```

Remove `CommandRegistry.is_candidate()` and `_DESCRIPTIVE_COLOR_WORDS` after
the worker no longer calls them. Preserve every `match_explicit()` case for
named colors, exact hex, brightness, pupil size, polite prefixes, and observed
joined Whisper hex. Remove only the candidate-gate test method from
`tests/test_commands.py`; registry validation and explicit matching tests remain.

- [ ] **Step 5: Replace mood mutation with planned mood application**

Implement `_apply_planned_mood()` from the mutation half of `_update_mood()`:

```python
def _apply_planned_mood(self, mood: str, generation_id: int) -> None:
    if mood not in self._moods or not self._is_latest(generation_id):
        return
    with self._state.locked():
        if mood == self._state.mood:
            return
        previous = self._state.mood
        self._state.mood = mood
        self._state.mood_until = time.time() + float(
            self._moods[mood].get("decay", 0.0)
        )
    self._event_log.append("mood_changed", {"from": previous, "to": mood})
    self._state.record_debug("mood_changed", previous_mood=previous, mood=mood)
```

Remove `OllamaClient.select_command()`, `OllamaClient.classify_mood()`, and the
worker's `_update_mood()` after `rg` confirms the new planner is their only
production replacement. Update tests to call `plan_turn()` rather than retaining
compatibility branches for these obsolete interfaces.

- [ ] **Step 6: Add the capability truth rule to normal response prompts**

Append the exact tested sentence to `_IDENTITY_PROMPT`. Do not expose planner
JSON, registry internals, or tool implementation details in spoken output.

- [ ] **Step 7: Run Task 2 tests**

Run the Task 2 command again. Expected: all tests pass.

- [ ] **Step 8: Commit the end-to-end contextual tool path**

```powershell
git add -- brain/commands.py brain/llm.py tests/test_commands.py tests/test_command_flow.py tests/test_llm.py
git commit -m "feat(tools): execute commands from conversation context"
```

### Task 3: Interruption, failure, compatibility, and evidence verification

**Files:**
- Modify: `tests/test_command_commit_atomicity.py:1-115`
- Modify: `tests/test_command_error_cleanup.py:1-100`
- Modify: `tests/test_barge_in_flow.py:60-85`
- Modify: `tests/test_voice_freshness.py:140-340`
- Modify: `tests/test_proactive_conversation.py:150-195`
- Modify: `tests/test_voice_lab_session.py:1010-1030`
- Modify: `STATUS.md:5-35`

**Interfaces:**
- Consumes: `TurnPlan`, `ConversationWorker._execute_command()`, planner telemetry, and the unchanged generation lock and delivery receipts from Task 2.
- Produces: regression coverage for all conversation-client fakes, recorded focused evidence, and a live-smoke checklist.

- [ ] **Step 1: Convert conversation fake clients to plans**

For each fake used by `ConversationWorker`, replace its mood/selector behavior
with the same explicit contract:

```python
def plan_turn(self, transcript, turns, mood_names, catalog, config):
    return TurnPlan("annoyed" if "frustrat" in transcript.lower() else "neutral", False, None)
```

Blocking tests return a `TurnPlan` only after their existing event is released.
In `test_proactive_conversation.py`, replace `command_calls` and `mood_calls`
with `plan_calls`; proactive generations must leave it at zero while an ordinary
submitted user turn increments it once. In `test_voice_lab_session.py`, make
`FakeOllamaClient.plan_turn()` return `TurnPlan("neutral", False, None)` so its
ordinary conversation path retains current behavior.

- [ ] **Step 2: Preserve atomic commit and execution-error assertions**

Update the atomic test's client so the first explicit `turn blue` still bypasses
planning and the fresh ordinary request receives a no-tool plan. Keep these
assertions unchanged in meaning:

```python
assert not superseded_while_committing
assert submit_done.is_set()
assert client.stream_calls == 1
```

Update the error-cleanup client to expose `plan_turn()` but keep the direct
command path. Assert `command_error` exists, `command_executed` does not,
`state.thinking` is false, the voice generation is finished, and the delivery
ledger has no active generation.

- [ ] **Step 3: Add stale contextual-plan coverage**

Use a blocking planner for “I said turquoise,” submit a newer ordinary request
before releasing it, then assert:

```python
assert state.color is None
assert "command_executed" not in [event[0] for event in log.events]
assert "stale_response_cancelled" in debug_event_names(state)
assert voice contains only the newer generation's response
```

Also retain the existing barge-in test proving an annoyed planned mood adds one
sigh only to the first replacement clause.

- [ ] **Step 4: Run the focused behavioral set**

Run:

```powershell
C:\Users\sawye\AppData\Local\Programs\Python\Python311\python.exe -m unittest tests.test_commands tests.test_command_selection tests.test_command_flow tests.test_command_runtime tests.test_command_commit_atomicity tests.test_command_error_cleanup tests.test_llm tests.test_barge_in_flow tests.test_voice_freshness tests.test_short_term_memory tests.test_delivery tests.test_performance_flow tests.test_voice tests.test_web tests.test_proactive_conversation tests.test_voice_lab_session
```

Expected: all tests pass. Do not run the full repository suite for this batch.

- [ ] **Step 5: Run a real local planner probe without changing state**

Call `OllamaClient.plan_turn()` directly with the observed misheard turn and
“I said turquoise.” Record the returned plan and duration. Validate the proposed
call through `CommandRegistry.validate()` against an isolated `State`, but do
not call `execute()` in this probe.

Expected: a valid `set_color_hex` call. If Qwen is inconsistent across three
zero-temperature runs, stop and harden the planner contract before live smoke.
Do not generalize timing from these probes.

- [ ] **Step 6: Update status and verify repository integrity**

Record the exact focused test count, planner probe outputs, and remaining live
checks in `STATUS.md`. Then run:

```powershell
git diff --check
Get-FileHash -Algorithm SHA256 config.json
Get-FileHash -Algorithm SHA256 voice_corpus\manifest.json
git stash list --format="%H %gd %s"
git status --short
```

Expected protected hashes:

```text
config.json: E9B016B0A8E9ACD9F1CCB39BDBA721DDBD371D3F4423D665F8B45C2B96ADB55D
voice_corpus/manifest.json: AFBEBA692F09919C05F7238234DDA96074B685A8B743A432F13E4EC20985E65A
stash 0: fc1f51cd3a76d8d6a9ca31bb07e2d09c21a34a5e
stash 1: 0e58e0eb5bd581a43b563a9b661cdb19d78fb2f3
```

- [ ] **Step 7: Commit verified code and evidence**

Stage only source, tests, plan tracking, and `STATUS.md`; verify
`config.json` and `voice_corpus/manifest.json` remain unstaged.

```powershell
git add -- brain/commands.py brain/llm.py tests/test_commands.py tests/test_command_selection.py tests/test_command_flow.py tests/test_command_commit_atomicity.py tests/test_command_error_cleanup.py tests/test_llm.py tests/test_barge_in_flow.py tests/test_voice_freshness.py tests/test_proactive_conversation.py tests/test_voice_lab_session.py STATUS.md docs/superpowers/plans/2026-09-07-conversational-tool-loop.md
git commit -m "test(tools): verify contextual execution safety"
```

- [ ] **Step 8: Perform the owner live smoke after a clean restart**

Stop the existing preview cleanly, verify no listener remains on port 8080,
then launch the standard local preview from the new commit. Wait for
`whisper_ready` and `tts_prepared` before testing.

Use these three scenarios:

1. Ask for an eye color unclearly, then correct it with “I said turquoise.”
2. Say “Set your eye color to hex FF00AA.”
3. Start a contextual correction and interrupt it with an ordinary question.

Accept only when live `eye_color` matches the executed arguments, every real
change has one `command_executed` event, no unexecuted turn claims success, the
interrupted stale turn has no side effect, and shutdown releases the process and
GPU resources. Record measured timings as observations from this run only.
