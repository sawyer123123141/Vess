# Planner Latency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the blocking turn planner omit the `mood` key unless mood should change, cutting roughly 260-390ms from every ordinary conversational turn without moving mood off the pre-response call.

**Architecture:** `_decode_turn_plan` becomes tolerant of an absent `mood` and an absent `tool_call`, resolving an absent mood to the mood already in `State`. `OllamaClient.plan_turn` gains a keyword-only `current_mood` so the model can judge "unchanged" against something, and its prompt instructs it to omit `mood` unless the mood should change. The fallback and rejection paths stop resetting mood to `"neutral"`.

**Tech Stack:** Python 3.11, standard library only, `unittest` (run via `python -m unittest discover -s tests`), local Ollama with `qwen2.5:7b`.

**Spec:** `docs/superpowers/specs/2026-10-22-planner-latency-design.md`

## Global Constraints

- Python 3.11, type hints on function signatures.
- Standard library only; no new dependency.
- Comments explain *why*, never *what*.
- Mood must still reach both the response prompt and the TTS style on the turn that established it. `tests/test_llm.py:1145` and `tests/test_llm.py:1190` must pass **unmodified** throughout.
- `CommandRegistry.validate()` remains the sole execution authority. A valid JSON shape is never permission to execute.
- An inconsistent plan is rejected outright; the decoder may become permissive about *absent* keys only.
- Suite baseline is 545 tests with one pre-existing failure (`test_performance`-adjacent config-default assertion against the owner's uncommitted local `config.json`). No new failures.
- No change to the LLM, Whisper, TTS, the command registry, its catalog, or `PLAN.md`.

## Review Focus

- A planner object missing `tool_intent` entirely (`{"mood": "neutral"}`) must be rejected, not treated as a no-tool plan — Task 1.
- A planner object carrying an unknown extra key alongside valid ones must be rejected — Task 1.
- The old full-shape object (`{"mood": ..., "tool_intent": false, "tool_call": null}`) must still decode, so a model that ignores the omit instruction degrades to current behavior rather than failing every turn — Task 1.
- A restated unchanged mood must be a no-op that emits no `mood_changed` event — Task 2.
- A mood live in `State` but absent from a hand-edited `moods.json` must not crash the decoder or the fallback — Task 3.

---

### Task 1: Reduced planner contract in the decoder

**Files:**
- Modify: `brain/llm.py:202-227` (`_decode_turn_plan`)
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `_decode_turn_plan(value: object, mood_names: set[str], current_mood: str) -> TurnPlan | None`. An absent `mood` key yields `TurnPlan(current_mood, ...)`. An absent `tool_call` with `tool_intent` false yields `tool_call=None`. `TurnPlan` keeps its three fields unchanged.

- [ ] **Step 1: Write the failing tests**

```python
def test_planner_object_without_mood_keeps_current_mood(self) -> None:
    plan = _decode_turn_plan(
        {"tool_intent": False}, {"neutral", "sad"}, "sad"
    )
    self.assertEqual(plan, TurnPlan("sad", False, None))

def test_planner_object_with_mood_overrides_current_mood(self) -> None:
    plan = _decode_turn_plan(
        {"mood": "sad", "tool_intent": False}, {"neutral", "sad"}, "neutral"
    )
    self.assertEqual(plan, TurnPlan("sad", False, None))

def test_planner_object_in_full_legacy_shape_still_decodes(self) -> None:
    plan = _decode_turn_plan(
        {"mood": "neutral", "tool_intent": False, "tool_call": None},
        {"neutral", "sad"},
        "sad",
    )
    self.assertEqual(plan, TurnPlan("neutral", False, None))

def test_planner_tool_call_without_mood_decodes(self) -> None:
    plan = _decode_turn_plan(
        {
            "tool_intent": True,
            "tool_call": {"name": "set_color_hex", "arguments": {"hex": "#40E0D0"}},
        },
        {"neutral"},
        "neutral",
    )
    self.assertTrue(plan.tool_intent)
    self.assertEqual(plan.tool_call["name"], "set_color_hex")

def test_planner_object_without_tool_intent_is_rejected(self) -> None:
    self.assertIsNone(
        _decode_turn_plan({"mood": "neutral"}, {"neutral"}, "neutral")
    )

def test_planner_object_with_unknown_key_is_rejected(self) -> None:
    self.assertIsNone(
        _decode_turn_plan(
            {"tool_intent": False, "notes": "hello"}, {"neutral"}, "neutral"
        )
    )

def test_planner_unrecognized_mood_is_rejected(self) -> None:
    self.assertIsNone(
        _decode_turn_plan(
            {"mood": "elated", "tool_intent": False}, {"neutral"}, "neutral"
        )
    )

def test_planner_tool_intent_false_with_tool_call_is_rejected(self) -> None:
    self.assertIsNone(
        _decode_turn_plan(
            {
                "tool_intent": False,
                "tool_call": {"name": "set_color_hex", "arguments": {}},
            },
            {"neutral"},
            "neutral",
        )
    )

def test_planner_tool_intent_true_without_tool_call_is_rejected(self) -> None:
    self.assertIsNone(
        _decode_turn_plan({"tool_intent": True}, {"neutral"}, "neutral")
    )
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest tests.test_llm -v`
Expected: FAIL — `_decode_turn_plan()` takes 2 positional arguments but 3 were given.

- [ ] **Step 3: Implement the reduced contract in `_decode_turn_plan`**

Replace the strict `set(value) != {"mood", "tool_intent", "tool_call"}` guard with: reject unless `value` is a dict whose key set is a subset of those three and contains `tool_intent`. Resolve `mood` from `value` when present, else from `current_mood`. Keep every existing consistency check — mood membership in `mood_names`, `type(tool_intent) is not bool`, the `tool_intent`/`tool_call` pairing, and the exact `{"name", "arguments"}` shape — unchanged.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m unittest tests.test_llm -v`
Expected: PASS, 49 existing tests plus the 9 new ones.

- [ ] **Step 5: Commit**

```bash
git add brain/llm.py tests/test_llm.py
git commit -m "feat(conversation): accept reduced planner contract"
```

---

### Task 2: Stop resetting mood on fallback and rejection

**Files:**
- Modify: `brain/llm.py:937-958` (the `_plan_turn` call site and `turn_plan_fallback`)
- Modify: `brain/llm.py:1093-1140` (`ConversationWorker._plan_turn`)
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `_decode_turn_plan(value, mood_names, current_mood)` from Task 1.
- Produces: `ConversationWorker._plan_turn` reads `state.mood` under the lock and passes it to the client and to the decoder. The fallback plan carries the current mood rather than the literal `"neutral"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_planner_timeout_leaves_mood_unchanged(self) -> None:
    # mood starts annoyed; a raising planner must not return it to neutral
    ...
    self.assertEqual(state.mood, "annoyed")
    self.assertEqual(log.event_names.count("mood_changed"), 0)

def test_planner_rejection_leaves_mood_unchanged(self) -> None:
    # planner returns a malformed object; mood must survive
    ...
    self.assertEqual(state.mood, "annoyed")

def test_restated_unchanged_mood_emits_no_mood_changed_event(self) -> None:
    # planner returns {"mood": "annoyed", ...} while mood is already annoyed
    ...
    self.assertEqual(log.event_names.count("mood_changed"), 0)
```

Build each with the existing `FakeClient` / `RecordingVoice` / `RecordingLog` fixtures in `tests/test_llm.py`, setting `state.mood` before `worker.submit(...)`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest tests.test_llm -v`
Expected: FAIL on the first two — mood is `"neutral"` after a planner failure.

- [ ] **Step 3: Implement the current-mood fallback**

In `_plan_turn`, read `state.mood` under `self._state.locked()` before the client call and pass it through. At the `turn_plan_fallback` site, construct `TurnPlan(<current mood>, False, None)` instead of `TurnPlan("neutral", False, None)`. Keep the `turn_plan_fallback` debug event, and keep recording the mood it fell back to.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m unittest tests.test_llm -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add brain/llm.py tests/test_llm.py
git commit -m "fix(conversation): preserve mood when planning fails"
```

---

### Task 3: Planner prompt omits mood unless it changes

**Files:**
- Modify: `brain/llm.py:572-618` (`OllamaClient.plan_turn`)
- Modify: `tests/test_barge_in_flow.py:87`, `tests/test_command_commit_atomicity.py:86`, `tests/test_command_error_cleanup.py:61`, `tests/test_command_flow.py:321`, `tests/test_command_flow.py:340`, and each `plan_turn` fake in `tests/test_llm.py` (lines 691, 734, 767, 820, 848 and any further matches from `grep -n "def plan_turn" tests/`)
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `_decode_turn_plan(value, mood_names, current_mood)` from Task 1; the current mood threaded by Task 2.
- Produces: `OllamaClient.plan_turn(self, transcript: str, turns: Iterable[Any], mood_names: set[str], catalog: dict[str, object], config: dict[str, Any], *, current_mood: str) -> TurnPlan | None`. Keyword-only and no default, so a fake that has not been updated fails loudly rather than silently planning against the wrong mood.

- [ ] **Step 1: Write the failing tests**

```python
def test_planner_prompt_states_the_current_mood(self) -> None:
    # capture the payload prompt via a fake opener; assert the current mood
    # name appears and that the prompt tells the model to omit mood otherwise
    ...
    self.assertIn("annoyed", prompt)

def test_planner_payload_caps_output_tokens(self) -> None:
    # the planner's num_predict must be below the response budget
    ...
    self.assertLess(payload["options"]["num_predict"], 80)

def test_planner_mood_absent_from_response_keeps_current_mood(self) -> None:
    # opener returns {"response": "{\"tool_intent\": false}"}
    plan = client.plan_turn(
        "ordinary question", [], {"neutral", "annoyed"}, {}, config,
        current_mood="annoyed",
    )
    self.assertEqual(plan, TurnPlan("annoyed", False, None))

def test_planner_current_mood_outside_catalog_does_not_crash(self) -> None:
    # state carries a mood a hand-edited moods.json no longer defines
    plan = client.plan_turn(
        "ordinary question", [], {"neutral"}, {}, config,
        current_mood="retired_mood",
    )
    self.assertIsNone(plan)
```

Use the existing `opener` injection on `OllamaClient.__init__` to capture the payload and return a canned body, as `tools/measure_planner.py` does.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest tests.test_llm -v`
Expected: FAIL — `plan_turn()` got an unexpected keyword argument `current_mood`.

- [ ] **Step 3: Implement the prompt and signature change**

Add the keyword-only `current_mood` parameter. In the prompt, state the current mood and instruct the model to include `mood` **only** when the turn's emotional meaning should change it, and to omit the key otherwise; instruct it to omit `tool_call` when `tool_intent` is false. Leave every other sentence of the prompt — the tool_intent rules, the pending-clarification rule, the phonetic-repair rule, `Never invent a command` — byte-identical. Set the planner's `num_predict` to a value below the response budget after building the payload, alongside the existing `temperature` and `seed` overrides. Pass `current_mood` into `_decode_turn_plan`.

The omit instruction is the compliance-critical sentence in this batch: it must make clear that omitting means "keep the current mood", not "no mood".

- [ ] **Step 4: Update every `plan_turn` fake in the test suite**

Add `*, current_mood: str = ""` to each fake's signature and forward it where the fake delegates to `super()`. Find them all with `grep -rn "def plan_turn" tests/`.

- [ ] **Step 5: Run the full suite to verify it passes**

Run: `python -m unittest discover -s tests`
Expected: 545+ tests, only the one pre-existing config-default failure.

- [ ] **Step 6: Commit**

```bash
git add brain/llm.py tests/
git commit -m "perf(conversation): omit unchanged mood from turn plans"
```

---

### Task 4: Make omission observable

**Files:**
- Modify: `brain/llm.py:1093-1140` (`ConversationWorker._plan_turn`)
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: everything from Tasks 1-3.
- Produces: the existing `turn_plan_completed` debug record gains a boolean recording whether the planner restated mood or omitted it. `turn_plan_ms` is unchanged.

- [ ] **Step 1: Write the failing test**

```python
def test_turn_plan_debug_records_whether_mood_was_restated(self) -> None:
    # one planner response omitting mood, one restating it; the debug record
    # must distinguish them
    ...
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m unittest tests.test_llm -v`
Expected: FAIL — no such field in the debug record.

- [ ] **Step 3: Implement the debug field**

The decoder discards the distinction, so `_plan_turn` must observe it where the raw body is still available. Record it on the existing completed-plan debug path rather than adding a new event.

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m unittest tests.test_llm -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add brain/llm.py tests/test_llm.py
git commit -m "feat(telemetry): record whether a turn plan restated mood"
```

---

### Task 5: Measure the change and record it

**Files:**
- Modify: `STATUS.md`
- Test: none; this task is measurement and documentation.

**Interfaces:**
- Consumes: the finished implementation.

- [ ] **Step 1: Measure the new contract**

Run: `python tools/measure_planner.py --repeat 3 --json artifacts/planner-latency/after.json`
Expected: non-tool output near 10 tokens, median wall time near 300-350ms, `accepted 3/3` on every row. The recorded baseline is 611.8ms / 624.7ms / 1202.2ms at 20 / 20 / 35 output tokens.

- [ ] **Step 2: Confirm the suite**

Run: `python -m unittest discover -s tests`
Expected: only the pre-existing config-default failure.

- [ ] **Step 3: Record the result in `STATUS.md`**

Newest at the top. State the before and after figures, the measured token counts, whether the model complied with the omit instruction or restated mood redundantly, and that live `turn_plan_ms` and owner acceptance are still pending. Claim no latency improvement that the numbers do not show.

- [ ] **Step 4: Commit**

```bash
git add STATUS.md artifacts/planner-latency/after.json
git commit -m "docs: record planner latency measurement"
```

---

## Still pending after this plan

- A live-run `turn_plan_ms` comparison, since Ollama serializes per model and a saving that reappears as queue delay is not a saving.
- One owner acceptance run: an ordinary spoken exchange plus one deliberate interruption, confirming mood still changes visibly and audibly on the turn that caused it and that the sigh still fires.
