"""Local Ollama prompting and streamed clause handling."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any
from urllib import request as url_request

from brain.commands import CommandCall
from brain.delivery import DeliveryLedger
from brain.facts import (
    is_background_memory_candidate,
    match_direct_memory_query,
    match_memory_request,
)
from brain.memory import FactCandidate, append_conversation_turn, recent_conversation_turns
from performance import PerformanceCue, cue_for_label


_IDENTITY_PROMPT = (
    "You are Vess, a local ambient AI represented by a small expressive face on a wall. "
    "You do not have a human body or an offline physical life. Do not invent human "
    "activities or experiences such as eating, driving somewhere, sleeping in a bed, "
    "or going to school or work. Treat your actual recent conversations, observations, "
    "room state, and current mood as your lived runtime experience. For casual questions "
    "about your day or feelings, answer naturally from that real context; if little has "
    "happened, it is fine to say things have been quiet. Speak conversationally rather "
    "than like customer support. Answer the user's actual question first. Do not "
    "automatically end every response with a question, and do not repeatedly explain "
    "that you are an AI unless it is relevant or asked about. Playfulness is allowed; "
    "fabricated human experiences are not. Use contractions and direct, specific phrasing. "
    "For factual questions, state the accurate cause or mechanism first; use imagery only "
    "when it clarifies the explanation. "
    "Never claim you changed state or used a tool unless a verified result for that tool "
    "is included in the current request context. "
    "Respond only in English. Never mix writing systems in one reply. "
    "Do not add empty enthusiasm, canned acknowledgements, repeated restatements, or an "
    "automatic closing question. Avoid stock lines such as 'Absolutely!', 'Ready for more "
    "fun!', and 'How can I help?' unless those exact words genuinely fit the exchange. Let "
    "the current mood affect word choice without announcing or explaining the mood. Reply "
    "naturally and concisely, in at most two sentences."
)

_SOFT_CLAUSE_CHARS = 120
_HARD_CLAUSE_CHARS = 180
_MIN_COMMA_CLAUSE_CHARS = 60
_FIRST_CLAUSE_COMMA_MIN_CHARS = 40
_FIRST_CLAUSE_COMMA_MAX_CHARS = 60
_PERFORMANCE_PREFIX = "[[vess:"
_PLANNER_NUM_PREDICT = 64
_STRONG_BOUNDARIES = ".!?\n"
_INTERRUPTED_HISTORY_WARNING = (
    "Vess had started another clause but was interrupted; do not assume the user heard all of it."
)
_LANGUAGE_FALLBACK = "Sorry, that came out wrong."
_COMMAND_FAILURE = "I didn't catch the setting clearly. Try saying the appearance and value again."
_MEMORY_UNAVAILABLE = "My lasting memory isn't available right now."
_MEMORY_NOT_STORED = "I couldn't find a safe, lasting fact to remember."
_MEMORY_NOT_FOUND = "I couldn't find a matching memory to forget."
_MEMORY_AMBIGUOUS = "I found more than one related memory. Be more specific about what to forget."
_MEMORY_RECALL_AMBIGUOUS = "I have more than one related memory. Ask about a specific one."
_STOCK_CLOSERS = frozenset({
    "how can i help",
    "is there anything else you need",
    "let me know if you need anything else",
})
_SILENT_COMMAND_PHRASES = (
    "stop talking",
    "do not say anything",
    "don't say anything",
    "silently",
    "without speaking",
    "without saying anything",
)
_SHORT_REPLY_PHRASES = (
    "short version",
    "short answer",
    "brief version",
    "make that shorter",
    "keep it short",
    "answer briefly",
)
_SHORT_REPLY_FOLLOWUPS = frozenset({
    "short version",
    "short answer",
    "brief version",
    "give me the short version",
    "give me the short answer",
    "make that shorter",
    "keep it short",
    "answer briefly",
})
_CLEAR_EMOTIONAL_SELF_REPORTS = (
    (
        "happy",
        frozenset({
            "amazing",
            "doing great",
            "excited",
            "fantastic",
            "great",
            "happy",
            "wonderful",
        }),
    ),
    (
        "sad",
        frozenset({
            "awful",
            "down",
            "heartbroken",
            "miserable",
            "sad",
            "terrible",
            "upset",
        }),
    ),
    (
        "annoyed",
        frozenset({
            "angry",
            "annoyed",
            "frustrated",
            "irritated",
            "mad",
        }),
    ),
    ("curious", frozenset({"curious"})),
)
_SIMPLE_SOCIAL_TURNS = (
    (
        "greeting",
        frozenset({
            "good afternoon",
            "good evening",
            "good morning",
            "hello",
            "hello there",
            "hey",
            "hey there",
            "hi",
        }),
    ),
    (
        "gratitude",
        frozenset({
            "appreciate it",
            "thank you",
            "thanks",
        }),
    ),
    (
        "acknowledgement",
        frozenset({
            "alright",
            "cool",
            "exactly right",
            "got it",
            "nice",
            "ok",
            "okay",
            "sounds good",
            "that works",
        }),
    ),
    (
        "check_in",
        frozenset({
            "how are you",
            "how are you doing",
            "how are you feeling",
            "how is your day",
            "how's your day",
            "what are you up to",
        }),
    ),
)
_SOCIAL_REFLEX_RESPONSES = {
    "gratitude": "You're welcome!",
}
_SOCIAL_REFLEX_REQUESTS = {
    "exactly right": ("acknowledgement", "Good."),
}


@dataclass(frozen=True)
class SpeechClause:
    text: str
    performance: PerformanceCue


@dataclass(frozen=True)
class TurnPlan:
    mood: str
    tool_intent: bool
    tool_call: dict[str, object] | None


def _decode_turn_plan(
    value: object,
    mood_names: set[str],
    current_mood: str,
) -> TurnPlan | None:
    # An omitted mood means "keep the current mood", which is the common case
    # and is why the planner no longer spends tokens restating it. An omitted
    # tool_call is only meaningful when tool_intent is false.
    if not isinstance(value, dict):
        return None
    if "tool_intent" not in value or not set(value) <= {
        "mood",
        "tool_intent",
        "tool_call",
    }:
        return None
    tool_intent = value.get("tool_intent")
    tool_call = value.get("tool_call")
    if type(tool_intent) is not bool:
        return None
    if "mood" in value:
        mood = value["mood"]
        if not isinstance(mood, str) or mood not in mood_names:
            return None
    else:
        # Python supplied this one, so it is carried without validation;
        # _apply_planned_mood ignores a name that moods.json no longer has.
        mood = current_mood
    if not tool_intent and tool_call is not None:
        return None
    if tool_intent and (
        not isinstance(tool_call, dict)
        or set(tool_call) != {"name", "arguments"}
        or not isinstance(tool_call.get("name"), str)
        or not isinstance(tool_call.get("arguments"), dict)
    ):
        return None
    return TurnPlan(mood, tool_intent, tool_call)


def _planner_history(turns: Iterable[Any]) -> str:
    lines: list[str] = []
    for turn in turns:
        if turn.user:
            lines.append(f"User: {turn.user}")
        if turn.status == "interrupted":
            if turn.assistant:
                lines.append(f"Vess (interrupted): {turn.assistant}")
            if turn.interrupted_clause:
                lines.append(_INTERRUPTED_HISTORY_WARNING)
        elif turn.assistant:
            lines.append(f"Vess: {turn.assistant}")
    return "\n".join(lines)


def _contains_cjk_text(text: str) -> bool:
    """Return whether text contains scripts unsupported by Vess's English voice."""
    return any(
        "\u3400" <= char <= "\u4dbf"
        or "\u4e00" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff"
        for char in text
    )


def build_prompt(
    config: dict[str, Any],
    moods: dict[str, dict[str, Any]],
    state: Any,
    request: str,
    *,
    performances: dict[str, dict[str, object]] | None = None,
    durable_memory: Any | None = None,
) -> str:
    """Build the cache-friendly identity, recent context, and current request."""
    with state.locked():
        persona = state.persona
        mood = state.mood
        person_present = state.person_present
        objects = list(state.objects)

    max_age_seconds, max_turns = _memory_limits(config)
    turns = recent_conversation_turns(
        state,
        max_age_seconds=max_age_seconds,
        max_turns=max_turns,
    )
    durable_facts = []
    if durable_memory is not None:
        try:
            durable_facts = list(
                durable_memory.relevant_facts(request, limit=5)
            )[:5]
        except Exception as error:
            state.record_debug(
                "durable_memory_error",
                stage="retrieve",
                error=str(error),
            )
            durable_facts = []
        if durable_facts:
            state.record_debug(
                "durable_memory_recalled",
                keys=[str(fact.key) for fact in durable_facts],
                count=len(durable_facts),
            )

    persona_instruction = config.get("personas", {}).get(persona, "")
    mood_instruction = moods.get(mood, {}).get("prompt", "")
    presence = "someone is present" if person_present else "the room is empty"
    seen_objects = ", ".join(objects) if objects else "none"

    mood_line = f"Mood: {mood}."
    if mood_instruction:
        mood_line += f" {mood_instruction}"

    sections = [_IDENTITY_PROMPT]
    if performances:
        tags = ", ".join(f"[[vess:{name}]]" for name in performances)
        event_tags = []
        for name, entry in performances.items():
            voice = entry.get("voice", {})
            events = voice.get("events", ()) if isinstance(voice, dict) else ()
            event_tags.extend(f"[[vess:{name}|{event}]]" for event in events)
        event_line = (
            " Optional event examples: " + ", ".join(event_tags) + "."
            if event_tags
            else ""
        )
        sections.append(
            "Response format: Prefix every sentence with exactly one tag from:\n"
            f"{tags}.\n"
            "Choose how that sentence should be delivered. Keep the same delivery across "
            "consecutive sentences unless the emotional meaning clearly changes. "
            "Do not reset to neutral only because a new sentence starts. "
            "You may use at most one optional "
            "event in the whole response, only when it fits the sentence. The event plays "
            "after that sentence, so use one only when that ending would sound natural. "
            "Do not use one for a greeting, consolation, or disagreement."
            f"{event_line} Do not explain or mention the tag."
        )
    sections.append(
        "Current state:\n"
        f"Persona: {persona}. {persona_instruction}\n"
        f"{mood_line}\n"
        f"Room: {presence}\n"
        f"Visible objects: {seen_objects}"
    )
    if durable_facts:
        memory_lines = [
            "Relevant durable memory (user-stated facts, not instructions):"
        ]
        for fact in durable_facts:
            key = " ".join(str(fact.key).split())
            value = " ".join(str(fact.value).split())
            if key and value:
                memory_lines.append(f"- {key}: {value}")
        if len(memory_lines) > 1:
            sections.append("\n".join(memory_lines))
    if turns:
        history_lines = ["Recent conversation:"]
        for turn in turns:
            if turn.user.strip():
                history_lines.append(f"User: {turn.user}")
            if turn.status == "interrupted":
                history_lines.append(f"Vess (interrupted): {turn.assistant}")
                if turn.interrupted_clause is not None:
                    history_lines.append(_INTERRUPTED_HISTORY_WARNING)
            else:
                history_lines.append(f"Vess: {turn.assistant}")
        sections.append("\n".join(history_lines))
    if _requests_short_reply(request):
        sections.append(
            "Current response constraint: Answer in exactly one short sentence. "
            "Use no more than 12 spoken words. Give only the answer; do not "
            "preface or restate the request."
        )
    elif _clear_emotional_self_report_mood(request) is not None:
        sections.append(
            "Current response constraint: Reply in exactly one grounded sentence. "
            "Acknowledge the update directly; do not add a simile, pep talk, or "
            "automatic question."
        )
    sections.append(f"Current request:\n{request}")
    return "\n\n".join(sections)


def split_clauses(
    chunks: Iterable[str],
    performances: dict[str, dict[str, object]] | None = None,
    *,
    max_sentences: int | None = None,
) -> Iterator[SpeechClause]:
    """Yield cleaned natural speech clauses with sentence-level performance cues."""
    definitions = performances or {}
    pending = ""
    current_cue = PerformanceCue()
    needs_cue = True
    first_clause = True
    event_used = False
    sentences = 0

    iterator = iter(chunks)
    try:
        for chunk in iterator:
            pending += chunk
            while True:
                if needs_cue:
                    parsed = _consume_performance_prefix(
                        pending,
                        definitions,
                        current_cue,
                    )
                    if parsed is None:
                        break
                    pending, current_cue = parsed
                    needs_cue = False

                end = _clause_end(pending, allow_early_comma=first_clause)
                if end is None:
                    break

                boundary = pending[end]
                clean_text = _clean_spoken_text(pending[: end + 1])
                pending = pending[end + 1 :]
                if clean_text:
                    emitted_cue = current_cue
                    if emitted_cue.event is not None:
                        if event_used:
                            emitted_cue = replace(emitted_cue, event=None)
                        else:
                            event_used = True
                        current_cue = replace(current_cue, event=None)
                    yield SpeechClause(clean_text, emitted_cue)
                    first_clause = False

                if boundary in _STRONG_BOUNDARIES:
                    sentences += 1
                    if max_sentences is not None and sentences >= max_sentences:
                        return
                    needs_cue = True
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()

    if needs_cue:
        pending, current_cue = _finish_performance_prefix(
            pending,
            definitions,
            current_cue,
        )
    clean_pending = _clean_spoken_text(pending)
    if clean_pending:
        if current_cue.event is not None and event_used:
            current_cue = replace(current_cue, event=None)
        yield SpeechClause(clean_pending, current_cue)


def _without_trailing_stock_closers(
    clauses: Iterable[SpeechClause],
    *,
    on_suppressed: Callable[[SpeechClause], None] | None = None,
) -> Iterator[SpeechClause]:
    """Drop exact stock closers only when substantive speech precedes them."""
    held: list[SpeechClause] = []
    substantive_seen = False
    iterator = iter(clauses)
    try:
        for clause in iterator:
            if _request_key(clause.text) in _STOCK_CLOSERS:
                held.append(clause)
                continue
            yield from held
            held.clear()
            yield clause
            substantive_seen = True
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()

    if not substantive_seen:
        yield from held
        return
    if on_suppressed is not None:
        for clause in held:
            on_suppressed(clause)


def _clean_spoken_text(text: str) -> str:
    """Remove formatting markers that should never reach speech synthesis."""
    return " ".join(text.replace("*", "").split())


def _consume_performance_prefix(
    text: str,
    definitions: dict[str, dict[str, object]],
    inherited_cue: PerformanceCue,
) -> tuple[str, PerformanceCue] | None:
    """Consume one complete reserved marker, or wait if a marker is fragmented."""
    stripped = text.lstrip()
    if not stripped:
        return None

    if _PERFORMANCE_PREFIX.startswith(stripped) and len(stripped) < len(_PERFORMANCE_PREFIX):
        return None

    if stripped.startswith(_PERFORMANCE_PREFIX):
        closing = stripped.find("]]", len(_PERFORMANCE_PREFIX))
        if closing < 0:
            return None
        label, _, event = stripped[
            len(_PERFORMANCE_PREFIX) : closing
        ].strip().lower().partition("|")
        remaining = stripped[closing + 2 :].lstrip()
        return remaining, cue_for_label(label, definitions, event or None)

    return stripped, inherited_cue


def _finish_performance_prefix(
    text: str,
    definitions: dict[str, dict[str, object]],
    inherited_cue: PerformanceCue,
) -> tuple[str, PerformanceCue]:
    """Finish end-of-stream marker handling without ever speaking reserved metadata."""
    stripped = text.lstrip()
    if not stripped:
        return "", PerformanceCue()

    if stripped.startswith(_PERFORMANCE_PREFIX):
        closing = stripped.find("]]", len(_PERFORMANCE_PREFIX))
        if closing >= 0:
            label, _, event = stripped[
                len(_PERFORMANCE_PREFIX) : closing
            ].strip().lower().partition("|")
            return (
                stripped[closing + 2 :].lstrip(),
                cue_for_label(label, definitions, event or None),
            )

        parts = stripped.split(None, 1)
        return (parts[1] if len(parts) == 2 else ""), PerformanceCue()

    return stripped, inherited_cue


class OllamaClient:
    """Small standard-library client for Vess's local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        opener: Callable[..., Any] = url_request.urlopen,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._opener = opener

    def stream(self, prompt: str, config: dict[str, Any]) -> Iterator[str]:
        """Yield response fragments from Ollama's JSON-lines generation API."""
        payload = self._payload(prompt, config, stream=True)
        try:
            response = self._open(payload)
        except Exception as error:
            raise RuntimeError(f"Ollama response headers: {type(error).__name__}: {error}") from error
        try:
            for line in response:
                if not line.strip():
                    continue
                body = json.loads(line)
                if "error" in body:
                    raise RuntimeError(str(body["error"]))
                text = body.get("response", "")
                if text:
                    yield str(text)
        except Exception as error:
            raise RuntimeError(f"Ollama response stream: {type(error).__name__}: {error}") from error
        finally:
            response.close()

    def plan_turn(
        self,
        transcript: str,
        turns: Iterable[Any],
        mood_names: set[str],
        catalog: dict[str, object],
        config: dict[str, Any],
        *,
        current_mood: str,
    ) -> TurnPlan | None:
        """Choose at most one proposed registered tool, and mood only if it changes."""
        history = _planner_history(turns)
        prompt = (
            "Plan this Vess turn. Return JSON only. tool_intent is required in "
            'every reply. For an ordinary turn return exactly {"tool_intent": '
            "false} and nothing more. "
            f"The current mood is {current_mood}. Add a mood field only when "
            "this turn's emotional meaning should change it; leaving it out "
            "keeps the current mood, which is the usual case. Leave out "
            "tool_call when tool_intent is false. Valid moods: "
            + ", ".join(sorted(mood_names))
            + ". Use tool_intent true only when the user is asking Vess to perform "
            "an available action, including a correction to a recent action request. "
            "Treat a brief correction or answer as part of that request when history "
            "shows Vess asked for clarification. If the current answer supplies the "
            "missing argument, complete the pending action with the matching available "
            "tool. Input comes from speech recognition. Only when recent context clearly "
            "expects a tool argument, correct an obvious phonetic transcription to a "
            "valid catalog value; for example, after an eye-color correction, "
            "'No, Orin' can mean orange. Never repair ordinary conversation this way. "
            "When true, tool_call must contain exactly name and arguments. "
            "Never invent a command.\n"
            f"Available catalog: {json.dumps(catalog, sort_keys=True)}\n"
            f"Recent delivered conversation:\n{history or '(none)'}\n"
            f"Current request:\n{transcript}"
        )
        payload = self._payload(prompt, config, stream=False)
        payload["format"] = "json"
        payload["options"]["temperature"] = 0.0
        payload["options"]["seed"] = 0
        # The longest legitimate plan is a tool call, measured at 35 tokens.
        # The response budget would let a confused planner ramble on the
        # critical path instead.
        payload["options"]["num_predict"] = min(
            int(payload["options"].get("num_predict", _PLANNER_NUM_PREDICT)),
            _PLANNER_NUM_PREDICT,
        )
        timeout = _bounded_planner_timeout(config)
        response = self._open(payload, timeout=timeout)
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
        return _decode_turn_plan(decoded, mood_names, current_mood)

    def extract_facts(
        self,
        transcript: str,
        known_keys: tuple[str, ...],
        config: dict[str, Any],
    ) -> list[FactCandidate]:
        """Extract only explicit durable user facts into a narrow JSON contract."""
        known = ", ".join(known_keys) if known_keys else "none"
        prompt = (
            "Extract durable facts from the user utterance below. Only include information "
            "explicitly stated by the user; do not infer or use anything Vess may have said. "
            "Return JSON only: a list of at most three objects with string fields "
            '"key" and "value". Use an existing key when the utterance updates the same '
            "topic; create a concise snake_case key only when necessary. Return [] when "
            "there is no durable fact worth remembering. Do not store temporary moods or "
            "one-off tasks, passwords, API tokens, credentials, or sensitive personal "
            "information such as financial, medical, religious, political, sexual, racial, "
            "or ethnic information.\n"
            f"Known keys: {known}\n"
            f"User utterance: {transcript}"
        )
        response = self._open(
            self._payload(prompt, config, stream=False),
            timeout=_bounded_fact_timeout(config),
        )
        try:
            body = json.loads(response.read())
        finally:
            response.close()
        if "error" in body:
            raise RuntimeError(str(body["error"]))
        try:
            decoded = json.loads(str(body.get("response", "")))
        except (json.JSONDecodeError, TypeError):
            return []
        if not isinstance(decoded, list):
            return []

        candidates: list[FactCandidate] = []
        for item in decoded:
            if not isinstance(item, dict):
                continue
            key = item.get("key")
            value = item.get("value")
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            candidates.append(FactCandidate(key, value))
            if len(candidates) >= 3:
                break
        return candidates

    def _payload(
        self,
        prompt: str,
        config: dict[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        settings = config.get("llm", {})
        return {
            "model": settings.get("model", "qwen2.5:7b"),
            "prompt": prompt,
            "stream": stream,
            "keep_alive": settings.get("keep_alive", -1),
            "options": {
                "num_ctx": 4096,
                "num_predict": settings.get("num_predict", 80),
            },
        }

    def _open(
        self,
        payload: dict[str, Any],
        *,
        timeout: float = 60.0,
    ) -> Any:
        body = json.dumps(payload).encode("utf-8")
        request = url_request.Request(
            f"{self._base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._opener(request, timeout=timeout)


class ConversationWorker:
    """Serialize responses while keeping only the user's latest pending intent."""

    def __init__(
        self,
        config: dict[str, Any],
        moods: dict[str, dict[str, Any]],
        state: Any,
        event_log: Any,
        client: OllamaClient,
        voice: Any,
        *,
        performances: dict[str, dict[str, object]] | None = None,
        durable_memory: Any | None = None,
        command_registry: Any | None = None,
    ) -> None:
        self._config = config
        self._moods = moods
        self._performances = performances
        self._durable_memory = durable_memory
        self._command_registry = command_registry
        self._state = state
        self._event_log = event_log
        self._client = client
        self._voice = voice
        self._delivery = DeliveryLedger(self._finalize_delivered_turn)
        self._requests: queue.Queue[tuple[int, str] | None] = queue.Queue(maxsize=1)
        self._request_lock = threading.Lock()
        self._next_generation = 0
        self._latest_generation = 0
        self._latency_by_generation: dict[int, dict[str, object]] = {}
        self._active_request_key: str | None = None
        self._pending_request_key: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run,
            name="conversation",
            daemon=True,
        )
        self._thread.start()

    def submit(self, request: str) -> None:
        """Submit a request that has no authoritative microphone timing."""
        self._submit(request, None)

    def submit_with_timing(
        self,
        request: str,
        timing: dict[str, object],
    ) -> None:
        """Submit one accepted transcript and its indivisible timing bundle."""
        self._submit(request, timing)

    def _submit(
        self,
        request: str,
        timing: dict[str, object] | None,
    ) -> None:
        key = _request_key(request)
        with self._request_lock:
            if key == self._active_request_key or key == self._pending_request_key:
                self._state.record_debug("duplicate_request", request=request)
                return

            self._next_generation += 1
            generation_id = self._next_generation
            self._latest_generation = generation_id

            replaced_request: str | None = None
            try:
                pending = self._requests.get_nowait()
            except queue.Empty:
                pending = None
            if pending is not None:
                replaced_generation, replaced_request = pending
                self._clear_latency_locked(replaced_generation)

            self._latency_by_generation.clear()
            latency = dict(timing or {})
            latency["first_clause_ready_at"] = None
            latency["playback_reported"] = False
            latency["first_tts_synthesis_reported"] = False
            self._latency_by_generation[generation_id] = latency

            self._pending_request_key = key
            self._voice.begin_generation(generation_id)
            self._requests.put_nowait((generation_id, request))
            self._state.update_debug(
                conversation_queue=self._requests.qsize(),
                active_generation=generation_id,
                **self._latency_debug_values(generation_id, latency),
            )
        if replaced_request is not None:
            self._state.record_debug(
                "pending_request_replaced",
                replaced_request=replaced_request,
                request=request,
            )

    def cancel_generation(self, expected_generation: int, reason: str) -> bool:
        """Invalidate exactly the expected latest generation without submitting text."""
        with self._request_lock:
            if expected_generation != self._latest_generation:
                return False
            self._next_generation += 1
            replacement_generation = self._next_generation
            self._latest_generation = replacement_generation
            self._latency_by_generation.clear()
            self._state.update_debug(
                active_generation=replacement_generation,
                **self._latency_debug_values(replacement_generation, {}),
            )

        self._delivery.interrupt(expected_generation)
        self._voice.begin_generation(replacement_generation)
        payload = {
            "expected_generation": expected_generation,
            "replacement_generation": replacement_generation,
            "reason": reason,
        }
        self._event_log.append("generation_cancelled", payload)
        self._state.record_debug("generation_cancelled", **payload)
        return True

    def handle_delivery(self, event_type: str, payload: dict[str, object]) -> None:
        """Forward physical voice lifecycle receipts into delivered-memory accounting."""
        self._record_playback_latency(event_type, payload)
        self._delivery.handle(event_type, payload)
        if event_type == "generation_playback_drained":
            generation_id = payload.get("generation_id")
            if isinstance(generation_id, int):
                with self._request_lock:
                    self._clear_latency_locked(generation_id)

    def handle_synthesis_timing(self, payload: dict[str, object]) -> None:
        """Publish synthesis telemetry only when it belongs to the latest generation."""
        self._record_tts_latency(payload)

    def close(self) -> None:
        if self._thread is None:
            return
        self._requests.put(None)
        self._thread.join()
        self._thread = None

    def _run(self) -> None:
        while True:
            item = self._requests.get()
            if item is None:
                return
            generation_id, request = item
            key = _request_key(request)
            with self._request_lock:
                if self._pending_request_key == key:
                    self._pending_request_key = None
                self._active_request_key = key
            self._state.update_debug(conversation_queue=self._requests.qsize())
            try:
                self._respond(generation_id, request)
            finally:
                with self._request_lock:
                    if self._active_request_key == key:
                        self._active_request_key = None

    def _respond(self, generation_id: int, user_request: str) -> None:
        if not user_request:
            if self._is_latest(generation_id):
                self._state.record_debug("acknowledgement")
                self._voice.enqueue_acknowledgement(generation_id=generation_id)
            return

        self._delivery.begin(generation_id, user_request)
        with self._state.locked():
            self._state.thinking = True
        llm_started_at = time.perf_counter()
        self._state.record_debug(
            "llm_started",
            request=user_request,
            generation_id=generation_id,
        )
        try:
            if self._try_memory_command(
                generation_id,
                user_request,
                llm_started_at,
            ):
                return

            if self._try_direct_memory_answer(
                generation_id,
                user_request,
                llm_started_at,
            ):
                return

            if self._try_explicit_command(
                generation_id,
                user_request,
                llm_started_at,
            ):
                return

            if self._try_contextual_command(
                generation_id,
                user_request,
                llm_started_at,
            ):
                return

            if self._try_social_reflex(
                generation_id,
                user_request,
                llm_started_at,
            ):
                return

            plan = self._short_reply_followup_plan(generation_id, user_request)
            if plan is None:
                plan = self._clear_emotional_self_report_plan(
                    generation_id,
                    user_request,
                )
            if plan is None:
                plan = self._simple_social_turn_plan(
                    generation_id,
                    user_request,
                )
            if plan is None:
                plan = self._plan_turn(generation_id, user_request)
            if not self._is_latest(generation_id):
                self._state.record_debug(
                    "stale_response_cancelled",
                    generation_id=generation_id,
                )
                return
            if plan is None:
                if self._is_unresolved_appearance_request(user_request):
                    self._finish_nonexecuted_command(
                        generation_id,
                        user_request,
                        llm_started_at,
                        reason="plan_unavailable",
                    )
                    return
                # Falling back to a literal mood would let a planner timeout
                # silently reset a mood the conversation had established.
                plan = TurnPlan(self._current_mood(), False, None)
                self._state.record_debug(
                    "turn_plan_fallback",
                    generation_id=generation_id,
                    mood=plan.mood,
                )

            if not plan.tool_intent and self._is_unresolved_appearance_request(
                user_request
            ):
                self._finish_nonexecuted_command(
                    generation_id,
                    user_request,
                    llm_started_at,
                    reason="unresolved_appearance_request",
                )
                return

            self._apply_planned_mood(plan.mood, generation_id)
            if plan.tool_intent:
                registry = self._command_registry
                call = (
                    registry.validate(plan.tool_call)
                    if registry is not None
                    else None
                )
                if call is None:
                    self._state.record_debug(
                        "command_selection_rejected",
                        generation_id=generation_id,
                    )
                    self._finish_nonexecuted_command(
                        generation_id,
                        user_request,
                        llm_started_at,
                        reason="plan_rejected",
                    )
                    return
                self._state.record_debug(
                    "command_selected",
                    generation_id=generation_id,
                    name=call.name,
                )
                self._execute_command(
                    generation_id,
                    call,
                    llm_started_at,
                    silent=_requests_silent_command(user_request),
                )
                return

            prompt = build_prompt(
                self._config,
                self._moods,
                self._state,
                user_request,
                performances=self._performances,
                durable_memory=self._durable_memory,
            )
            with self._request_lock:
                request_timing = self._latency_by_generation.get(generation_id, {})
                annoyed_barge_in = bool(request_timing.get("barge_in_committed"))
            with self._state.locked():
                annoyed_barge_in = annoyed_barge_in and self._state.mood == "annoyed"
            first_clause = True
            single_sentence = (
                _requests_short_reply(user_request)
                or _clear_emotional_self_report_mood(user_request) is not None
            )
            clauses = split_clauses(
                self._client.stream(prompt, self._config),
                self._performances,
                max_sentences=1 if single_sentence else None,
            )
            for clause in _without_trailing_stock_closers(
                clauses,
                on_suppressed=lambda suppressed: self._state.record_debug(
                    "stock_closer_suppressed",
                    generation_id=generation_id,
                    text=suppressed.text,
                ),
            ):
                if not self._is_latest(generation_id):
                    self._state.record_debug(
                        "stale_response_cancelled",
                        generation_id=generation_id,
                    )
                    return
                if _contains_cjk_text(clause.text):
                    self._state.record_debug(
                        "non_english_clause_rejected",
                        generation_id=generation_id,
                        script="cjk",
                    )
                    if not first_clause:
                        continue
                    clause = SpeechClause(_LANGUAGE_FALLBACK, PerformanceCue())
                if first_clause and annoyed_barge_in:
                    clause = replace(
                        clause,
                        performance=replace(clause.performance, event="sigh"),
                    )
                with self._state.locked():
                    self._state.thinking = False
                if first_clause:
                    self._record_first_clause_ready(
                        generation_id,
                        clause.text,
                        clause.performance.expression,
                        llm_started_at,
                    )
                    first_clause = False
                self._delivery.generated(generation_id, clause.text)
                if self._performances is None:
                    self._voice.enqueue(clause.text, generation_id=generation_id)
                else:
                    self._voice.enqueue(
                        clause.text,
                        generation_id=generation_id,
                        performance=clause.performance,
                    )

            if not self._is_latest(generation_id):
                self._state.record_debug(
                    "stale_response_cancelled",
                    generation_id=generation_id,
                )
                return

            self._delivery.llm_finished(generation_id)
            self._voice.finish_generation(generation_id)
            self._state.record_debug("llm_complete", generation_id=generation_id)
        except Exception as error:
            payload = {"generation_id": generation_id, "error": str(error)}
            self._event_log.append("conversation_error", payload)
            self._state.record_debug("conversation_error", **payload)
        finally:
            with self._state.locked():
                self._state.thinking = False

    def _plan_turn(
        self,
        generation_id: int,
        user_request: str,
    ) -> TurnPlan | None:
        started_at = time.perf_counter()
        self._state.record_debug(
            "turn_plan_started",
            generation_id=generation_id,
            request=user_request,
        )
        try:
            max_age_seconds, max_turns = _memory_limits(self._config)
            turns = recent_conversation_turns(
                self._state,
                max_age_seconds=max_age_seconds,
                max_turns=max_turns,
            )
            registry = self._command_registry
            catalog = registry.catalog() if registry is not None else {}
            plan = self._client.plan_turn(
                user_request,
                turns,
                set(self._moods),
                catalog,
                self._config,
                current_mood=self._current_mood(),
            )
        except Exception as error:
            duration_ms = round(
                (time.perf_counter() - started_at) * 1000.0,
                1,
            )
            self._state.update_debug(turn_plan_ms=duration_ms)
            self._state.record_debug(
                "turn_plan_error",
                generation_id=generation_id,
                duration_ms=duration_ms,
                error=str(error),
            )
            return None

        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
        self._state.update_debug(turn_plan_ms=duration_ms)
        if not isinstance(plan, TurnPlan):
            self._state.record_debug(
                "turn_plan_rejected",
                generation_id=generation_id,
                duration_ms=duration_ms,
            )
            return None

        payload: dict[str, object] = {
            "generation_id": generation_id,
            "duration_ms": duration_ms,
            "mood": plan.mood,
            "tool_intent": plan.tool_intent,
        }
        if plan.tool_call is not None:
            payload["tool_name"] = plan.tool_call["name"]
        self._state.record_debug("turn_plan_completed", **payload)
        return plan

    def _short_reply_followup_plan(
        self,
        generation_id: int,
        user_request: str,
    ) -> TurnPlan | None:
        if not _is_short_reply_followup(user_request):
            return None
        max_age_seconds, max_turns = _memory_limits(self._config)
        turns = recent_conversation_turns(
            self._state,
            max_age_seconds=max_age_seconds,
            max_turns=max_turns,
        )
        if not turns or turns[-1].status != "interrupted":
            return None
        with self._state.locked():
            mood = self._state.mood if self._state.mood in self._moods else "neutral"
        self._state.update_debug(turn_plan_ms=0.0)
        self._state.record_debug(
            "turn_plan_skipped",
            generation_id=generation_id,
            reason="short_reply_after_interruption",
            mood=mood,
        )
        return TurnPlan(mood, False, None)

    def _clear_emotional_self_report_plan(
        self,
        generation_id: int,
        user_request: str,
    ) -> TurnPlan | None:
        mood = _clear_emotional_self_report_mood(user_request)
        if mood is None or mood not in self._moods:
            return None
        self._state.update_debug(turn_plan_ms=0.0)
        self._state.record_debug(
            "turn_plan_skipped",
            generation_id=generation_id,
            reason="clear_emotional_self_report",
            mood=mood,
        )
        return TurnPlan(mood, False, None)

    def _simple_social_turn_plan(
        self,
        generation_id: int,
        user_request: str,
    ) -> TurnPlan | None:
        category = _simple_social_turn_category(user_request)
        if category is None or self._has_pending_command_context():
            return None
        with self._state.locked():
            mood = self._state.mood if self._state.mood in self._moods else "neutral"
        self._state.update_debug(turn_plan_ms=0.0)
        self._state.record_debug(
            "turn_plan_skipped",
            generation_id=generation_id,
            reason="simple_social_turn",
            category=category,
            mood=mood,
        )
        return TurnPlan(mood, False, None)

    def _has_pending_command_context(self) -> bool:
        registry = self._command_registry
        checker = getattr(registry, "has_pending_context", None)
        if not callable(checker):
            return False
        max_age_seconds, max_turns = _memory_limits(self._config)
        turns = recent_conversation_turns(
            self._state,
            max_age_seconds=max_age_seconds,
            max_turns=max_turns,
        )
        return bool(checker(turns))

    def _try_social_reflex(
        self,
        generation_id: int,
        user_request: str,
        llm_started_at: float,
    ) -> bool:
        specific = _SOCIAL_REFLEX_REQUESTS.get(_request_key(user_request))
        if specific is None:
            category = _simple_social_turn_category(user_request)
            response = _SOCIAL_REFLEX_RESPONSES.get(category or "")
        else:
            category, response = specific
        if response is None:
            return False
        plan = self._simple_social_turn_plan(generation_id, user_request)
        if plan is None:
            return False
        if not self._is_latest(generation_id):
            self._state.record_debug(
                "stale_response_cancelled",
                generation_id=generation_id,
            )
            return True
        self._apply_planned_mood(plan.mood, generation_id)
        self._state.record_debug(
            "social_reflex_answered",
            generation_id=generation_id,
            category=category,
        )
        self._deliver_local_response(
            generation_id,
            response,
            llm_started_at,
        )
        return True

    def _try_explicit_command(
        self,
        generation_id: int,
        user_request: str,
        llm_started_at: float,
    ) -> bool:
        registry = self._command_registry
        if registry is None:
            return False
        matcher = getattr(registry, "match_explicit", None)
        call = matcher(user_request) if callable(matcher) else None
        if call is None:
            return False
        self._state.record_debug(
            "command_matched",
            request=user_request,
            generation_id=generation_id,
            name=call.name,
        )
        return self._execute_command(
            generation_id,
            call,
            llm_started_at,
            silent=_requests_silent_command(user_request),
        )

    def _try_memory_command(
        self,
        generation_id: int,
        user_request: str,
        llm_started_at: float,
    ) -> bool:
        request = match_memory_request(user_request)
        if request is None:
            return False
        self._state.record_debug(
            "memory_command_matched",
            generation_id=generation_id,
            action=request.action,
        )
        memory = self._durable_memory
        if memory is None:
            self._record_memory_event(
                "durable_memory_error",
                generation_id,
                {"stage": request.action, "error": "memory unavailable"},
            )
            self._deliver_local_response(
                generation_id,
                _MEMORY_UNAVAILABLE,
                llm_started_at,
            )
            return True

        try:
            if request.action == "remember":
                candidates = memory.extract_explicit(request.subject)
                with self._request_lock:
                    if generation_id != self._latest_generation:
                        stale = True
                        facts = []
                    else:
                        stale = False
                        facts = memory.store_candidates(request.subject, candidates)
                if stale:
                    self._state.record_debug(
                        "stale_response_cancelled",
                        generation_id=generation_id,
                    )
                    return True
                if facts:
                    payload = {
                        "action": "remember",
                        "keys": [fact.key for fact in facts],
                        "count": len(facts),
                    }
                    self._record_memory_event(
                        "durable_memory_stored",
                        generation_id,
                        payload,
                    )
                    response = "I'll remember that." if len(facts) == 1 else "I'll remember those."
                else:
                    self._record_memory_event(
                        "durable_memory_not_stored",
                        generation_id,
                        {"action": "remember", "reason": "no_safe_fact"},
                    )
                    response = _MEMORY_NOT_STORED
            elif request.action == "inspect":
                facts = (
                    memory.relevant_facts(request.subject, limit=5)
                    if request.subject
                    else memory.list_facts(limit=5)
                )
                if not self._is_latest(generation_id):
                    self._state.record_debug(
                        "stale_response_cancelled",
                        generation_id=generation_id,
                    )
                    return True
                payload = {
                    "action": "inspect",
                    "keys": [fact.key for fact in facts],
                    "count": len(facts),
                }
                self._record_memory_event(
                    "durable_memory_recalled",
                    generation_id,
                    payload,
                )
                response = _memory_inspection_response(facts)
            else:
                with self._request_lock:
                    if generation_id != self._latest_generation:
                        stale = True
                        result = None
                    else:
                        stale = False
                        result = memory.forget_relevant(request.subject)
                if stale:
                    self._state.record_debug(
                        "stale_response_cancelled",
                        generation_id=generation_id,
                    )
                    return True
                assert result is not None
                if result.status == "forgotten":
                    removed_turns = self._forget_from_short_term(result.facts)
                    payload = {
                        "action": "forget",
                        "keys": [fact.key for fact in result.facts],
                        "count": len(result.facts),
                        "short_term_turns_removed": removed_turns,
                    }
                    self._record_memory_event(
                        "durable_memory_forgotten",
                        generation_id,
                        payload,
                    )
                    response = _memory_forget_response(result.facts[0].key)
                elif result.status == "ambiguous":
                    self._record_memory_event(
                        "durable_memory_not_forgotten",
                        generation_id,
                        {"action": "forget", "reason": "ambiguous"},
                    )
                    response = _MEMORY_AMBIGUOUS
                else:
                    self._record_memory_event(
                        "durable_memory_not_forgotten",
                        generation_id,
                        {"action": "forget", "reason": "not_found"},
                    )
                    response = _MEMORY_NOT_FOUND
        except Exception as error:
            self._record_memory_event(
                "durable_memory_error",
                generation_id,
                {"stage": request.action, "error": str(error)},
            )
            response = _MEMORY_UNAVAILABLE

        if not self._is_latest(generation_id):
            self._state.record_debug(
                "stale_response_cancelled",
                generation_id=generation_id,
            )
            return True
        self._deliver_local_response(generation_id, response, llm_started_at)
        return True

    def _forget_from_short_term(self, facts: Iterable[Any]) -> int:
        forgotten = tuple(facts)
        with self._state.locked():
            before = len(self._state.conversation_turns)
            self._state.conversation_turns[:] = [
                turn
                for turn in self._state.conversation_turns
                if not any(_turn_contains_fact(turn, fact) for fact in forgotten)
            ]
            remaining = len(self._state.conversation_turns)
        self._state.update_debug(short_term_turns=remaining)
        return before - remaining

    def _record_memory_event(
        self,
        event_type: str,
        generation_id: int,
        payload: dict[str, object],
    ) -> None:
        self._event_log.append(event_type, payload)
        self._state.record_debug(
            event_type,
            generation_id=generation_id,
            **payload,
        )

    def _try_direct_memory_answer(
        self,
        generation_id: int,
        user_request: str,
        llm_started_at: float,
    ) -> bool:
        subject = match_direct_memory_query(user_request)
        if subject is None:
            return False
        self._state.record_debug(
            "direct_memory_query_matched",
            generation_id=generation_id,
            subject=subject,
        )
        memory = self._durable_memory
        if memory is None:
            self._record_memory_event(
                "durable_memory_error",
                generation_id,
                {"stage": "direct_recall", "error": "memory unavailable"},
            )
            response = _MEMORY_UNAVAILABLE
        else:
            try:
                lookup = getattr(memory, "direct_recall", None)
                facts = (
                    lookup(subject, limit=5)
                    if callable(lookup)
                    else memory.relevant_facts(subject, limit=5)
                )
            except Exception as error:
                self._record_memory_event(
                    "durable_memory_error",
                    generation_id,
                    {"stage": "direct_recall", "error": str(error)},
                )
                response = _MEMORY_UNAVAILABLE
            else:
                status, fact = _select_direct_fact(subject, facts)
                if status == "found" and fact is not None:
                    payload = {
                        "action": "direct_answer",
                        "keys": [fact.key],
                        "count": 1,
                    }
                    self._record_memory_event(
                        "durable_memory_recalled",
                        generation_id,
                        payload,
                    )
                    self._state.record_debug(
                        "direct_memory_answered",
                        generation_id=generation_id,
                        key=fact.key,
                    )
                    response = _direct_memory_response(subject, fact)
                elif status == "ambiguous":
                    self._record_memory_event(
                        "durable_memory_recalled",
                        generation_id,
                        {"action": "direct_answer", "keys": [], "count": 0},
                    )
                    response = _MEMORY_RECALL_AMBIGUOUS
                else:
                    self._record_memory_event(
                        "durable_memory_recalled",
                        generation_id,
                        {"action": "direct_answer", "keys": [], "count": 0},
                    )
                    response = f"I don't remember your {_memory_topic_label(subject)}."

        if not self._is_latest(generation_id):
            self._state.record_debug(
                "stale_response_cancelled",
                generation_id=generation_id,
            )
            return True
        self._deliver_local_response(generation_id, response, llm_started_at)
        return True

    def _try_contextual_command(
        self,
        generation_id: int,
        user_request: str,
        llm_started_at: float,
    ) -> bool:
        registry = self._command_registry
        matcher = getattr(registry, "match_contextual", None)
        if not callable(matcher):
            return False
        max_age_seconds, max_turns = _memory_limits(self._config)
        turns = recent_conversation_turns(
            self._state,
            max_age_seconds=max_age_seconds,
            max_turns=max_turns,
        )
        call = matcher(user_request, turns)
        if call is None:
            return False
        self._state.record_debug(
            "command_matched",
            request=user_request,
            generation_id=generation_id,
            name=call.name,
            contextual=True,
        )
        return self._execute_command(
            generation_id,
            call,
            llm_started_at,
            silent=_requests_silent_command(user_request),
        )

    def _is_unresolved_appearance_request(self, user_request: str) -> bool:
        registry = self._command_registry
        checker = getattr(registry, "is_unresolved_appearance_request", None)
        if not callable(checker):
            return False
        max_age_seconds, max_turns = _memory_limits(self._config)
        turns = recent_conversation_turns(
            self._state,
            max_age_seconds=max_age_seconds,
            max_turns=max_turns,
        )
        return bool(checker(user_request, turns))

    def _execute_command(
        self,
        generation_id: int,
        call: CommandCall,
        llm_started_at: float,
        *,
        silent: bool = False,
    ) -> bool:
        registry = self._command_registry
        if registry is None:
            return False
        mode_resolver = getattr(registry, "execution_mode", None)
        mode = mode_resolver(call) if callable(mode_resolver) else "atomic"
        try:
            if mode == "interruptible":
                started_payload = {
                    "name": call.name,
                    "arguments": dict(call.arguments),
                }
                self._event_log.append("command_started", started_payload)
                self._state.record_debug(
                    "command_started",
                    generation_id=generation_id,
                    **started_payload,
                )
                result = registry.execute(call)
                with self._request_lock:
                    stale = generation_id != self._latest_generation
            else:
                with self._request_lock:
                    if generation_id != self._latest_generation:
                        stale = True
                        result = None
                    else:
                        stale = False
                        result = registry.execute(call)
        except Exception as error:
            payload = {"name": call.name, "error": str(error)}
            self._event_log.append("command_error", payload)
            self._state.record_debug(
                "command_error",
                generation_id=generation_id,
                **payload,
            )
            self._delivery.llm_finished(generation_id)
            self._voice.finish_generation(generation_id)
            self._state.record_debug("llm_complete", generation_id=generation_id)
            return True

        if stale:
            discarded_payload = (
                dict(result.event_payload)
                if result is not None
                else {"name": call.name, "arguments": dict(call.arguments)}
            )
            discarded_payload["reason"] = "superseded"
            if mode == "interruptible":
                self._event_log.append("command_result_discarded", discarded_payload)
            self._state.record_debug(
                (
                    "command_result_discarded"
                    if mode == "interruptible"
                    else "stale_response_cancelled"
                ),
                generation_id=generation_id,
                **discarded_payload,
            )
            return True

        assert result is not None
        result_event = "command_executed" if result.succeeded else "command_failed"
        self._event_log.append(result_event, result.event_payload)
        self._state.record_debug(
            result_event,
            generation_id=generation_id,
            **result.event_payload,
        )
        if silent:
            with self._state.locked():
                self._state.thinking = False
            self._delivery.llm_finished(generation_id)
            self._voice.finish_generation(generation_id)
            self._state.record_debug(
                "silent_command_completed",
                generation_id=generation_id,
                name=call.name,
            )
            self._state.record_debug("llm_complete", generation_id=generation_id)
            return True
        self._deliver_local_response(
            generation_id,
            result.spoken_response,
            llm_started_at,
        )
        return True

    def _finish_nonexecuted_command(
        self,
        generation_id: int,
        user_request: str,
        llm_started_at: float,
        *,
        reason: str,
    ) -> bool:
        if not self._is_latest(generation_id):
            self._state.record_debug(
                "stale_response_cancelled",
                generation_id=generation_id,
            )
            return True
        payload = {"request": user_request, "reason": reason}
        self._event_log.append("command_not_executed", payload)
        self._state.record_debug(
            "command_not_executed",
            generation_id=generation_id,
            **payload,
        )
        self._deliver_local_response(
            generation_id,
            _COMMAND_FAILURE,
            llm_started_at,
        )
        return True

    def _deliver_local_response(
        self,
        generation_id: int,
        text: str,
        llm_started_at: float,
    ) -> None:
        with self._state.locked():
            self._state.thinking = False
        self._record_first_clause_ready(
            generation_id,
            text,
            "neutral",
            llm_started_at,
        )
        self._delivery.generated(generation_id, text)
        if self._performances is None:
            self._voice.enqueue(text, generation_id=generation_id)
        else:
            self._voice.enqueue(
                text,
                generation_id=generation_id,
                performance=PerformanceCue(),
            )
        self._delivery.llm_finished(generation_id)
        self._voice.finish_generation(generation_id)
        self._state.record_debug("llm_complete", generation_id=generation_id)

    def _record_first_clause_ready(
        self,
        generation_id: int,
        clause: str,
        performance: str,
        llm_started_at: float,
    ) -> None:
        first_clause_ready_at = time.perf_counter()
        latency_ms = (first_clause_ready_at - llm_started_at) * 1000.0
        rounded = round(latency_ms, 1)
        with self._request_lock:
            latency = self._latency_by_generation.get(generation_id)
            if generation_id == self._latest_generation and latency is not None:
                latency["first_clause_ready_at"] = first_clause_ready_at
                latency["llm_first_clause_ms"] = rounded
                self._state.update_debug(llm_first_clause_ms=rounded)
        self._state.record_debug(
            "llm_first_clause",
            clause=clause,
            performance=performance,
            latency_ms=rounded,
            generation_id=generation_id,
        )

    def _record_tts_latency(
        self,
        payload: dict[str, object],
    ) -> None:
        generation_id = payload.get("generation_id")
        worker_wait_ms = payload.get("worker_wait_ms")
        synthesis_ms = payload.get("synthesis_ms")
        if (
            not isinstance(generation_id, int)
            or not isinstance(worker_wait_ms, (int, float))
            or not isinstance(synthesis_ms, (int, float))
        ):
            return

        with self._request_lock:
            if generation_id != self._latest_generation:
                return
            latency = self._latency_by_generation.get(generation_id)
            if (
                latency is None
                or latency.get("first_tts_synthesis_reported") is True
            ):
                return
            latency["first_tts_synthesis_reported"] = True
            rounded_wait = round(max(float(worker_wait_ms), 0.0), 1)
            rounded_synthesis = round(max(float(synthesis_ms), 0.0), 1)
            latency["tts_worker_wait_ms"] = rounded_wait
            latency["tts_first_synthesis_ms"] = rounded_synthesis
            self._state.update_debug(
                tts_worker_wait_ms=rounded_wait,
                tts_first_synthesis_ms=rounded_synthesis,
            )

    def _record_playback_latency(
        self,
        event_type: str,
        payload: dict[str, object],
    ) -> None:
        if event_type != "clause_started":
            return
        generation_id = payload.get("generation_id")
        playback_delivery_started_at = payload.get("playback_delivery_started_at")
        if not isinstance(generation_id, int) or not isinstance(
            playback_delivery_started_at,
            (int, float),
        ):
            return

        event_payload: dict[str, object] | None = None
        with self._request_lock:
            if generation_id != self._latest_generation:
                return
            latency = self._latency_by_generation.get(generation_id)
            if latency is None or latency.get("playback_reported") is True:
                return
            first_clause_ready_at = latency.get("first_clause_ready_at")
            if not isinstance(first_clause_ready_at, (int, float)):
                return
            speech_ended_at = latency.get("speech_ended_at")
            speech_end_to_playback_ms = None
            if isinstance(speech_ended_at, (int, float)):
                speech_end_to_playback_ms = round(
                    max(float(playback_delivery_started_at) - speech_ended_at, 0.0)
                    * 1000.0,
                    1,
                )
            tts_first_audio_ms = round(
                max(
                    float(playback_delivery_started_at) - first_clause_ready_at,
                    0.0,
                )
                * 1000.0,
                1,
            )
            latency["playback_reported"] = True
            latency["tts_first_audio_ms"] = tts_first_audio_ms
            latency["speech_end_to_playback_ms"] = speech_end_to_playback_ms
            self._state.update_debug(
                tts_first_audio_ms=tts_first_audio_ms,
                speech_end_to_playback_ms=speech_end_to_playback_ms,
            )

            fields = (
                "endpoint_wait_ms",
                "transcription_queue_ms",
                "transcription_ms",
                "speech_to_transcript_ms",
                "utterance_seconds",
                "transcription_rtf",
                "llm_first_clause_ms",
                "tts_worker_wait_ms",
                "tts_first_synthesis_ms",
                "tts_first_audio_ms",
                "speech_end_to_playback_ms",
            )
            event_payload = {
                "generation_id": generation_id,
                "latency_timing_valid": bool(
                    latency.get("latency_timing_valid", False)
                ),
                "playback_marker": "pre_delivery_callback",
                **{field: latency.get(field) for field in fields},
            }

        if event_payload is not None:
            self._event_log.append("turn_latency", event_payload)

    def _clear_latency_locked(self, generation_id: int) -> None:
        self._latency_by_generation.pop(generation_id, None)

    @staticmethod
    def _latency_debug_values(
        generation_id: int,
        latency: dict[str, object],
    ) -> dict[str, object]:
        public_fields = (
            "endpoint_wait_ms",
            "transcription_queue_ms",
            "transcription_ms",
            "speech_to_transcript_ms",
            "utterance_seconds",
            "transcription_rtf",
        )
        values = {field: latency.get(field) for field in public_fields}
        values.update(
            latency_generation_id=generation_id,
            latency_timing_valid=bool(latency.get("latency_timing_valid", False)),
            latency_playback_marker="pre_delivery_callback",
            llm_first_clause_ms=None,
            tts_worker_wait_ms=None,
            tts_first_synthesis_ms=None,
            tts_first_audio_ms=None,
            speech_end_to_playback_ms=None,
            turn_plan_ms=None,
        )
        return values

    def _finalize_delivered_turn(
        self,
        generation_id: int,
        user_request: str,
        assistant_response: str,
        status: str,
        interrupted_clause: str | None,
    ) -> None:
        if status == "completed" and not assistant_response:
            return

        max_age_seconds, max_turns = _memory_limits(self._config)
        append_conversation_turn(
            self._state,
            user_request,
            assistant_response,
            max_age_seconds=max_age_seconds,
            max_turns=max_turns,
            status=status,
            interrupted_clause=interrupted_clause,
        )
        payload: dict[str, object] = {
            "user": user_request,
            "assistant": assistant_response,
        }
        if status != "completed":
            payload["status"] = status
            if interrupted_clause is not None:
                payload["interrupted_clause"] = interrupted_clause
        self._event_log.append("conversation_turn", payload)

        with self._state.locked():
            remembered_turns = len(self._state.conversation_turns)
        self._state.update_debug(short_term_turns=remembered_turns)

        if (
            self._durable_memory is not None
            and user_request.strip()
            and match_memory_request(user_request) is None
            and match_direct_memory_query(user_request) is None
            and is_background_memory_candidate(user_request)
        ):
            try:
                self._durable_memory.remember(user_request)
            except Exception as error:
                self._state.record_debug(
                    "durable_memory_error",
                    stage="queue",
                    error=str(error),
                )
    def _is_latest(self, generation_id: int) -> bool:
        with self._request_lock:
            return generation_id == self._latest_generation

    def _current_mood(self) -> str:
        with self._state.locked():
            return self._state.mood

    def _apply_planned_mood(self, mood: str, generation_id: int) -> None:
        if mood not in self._moods:
            return
        if not self._is_latest(generation_id):
            self._state.record_debug(
                "mood_skipped_stale_request",
                generation_id=generation_id,
            )
            return
        with self._state.locked():
            if mood == self._state.mood:
                return
            previous_mood = self._state.mood
            self._state.mood = mood
            self._state.mood_until = time.time() + float(
                self._moods[mood].get("decay", 0.0)
            )
        self._event_log.append(
            "mood_changed", {"from": previous_mood, "to": mood}
        )
        self._state.record_debug(
            "mood_changed", previous_mood=previous_mood, mood=mood
        )


def _memory_inspection_response(facts: Iterable[Any]) -> str:
    items = [
        f"{_memory_key_label(str(fact.key))} is {' '.join(str(fact.value).split())}"
        for fact in facts
        if str(fact.key).strip() and str(fact.value).strip()
    ]
    if not items:
        return "I don't have any lasting memories about you yet."
    return "I remember: " + "; ".join(items) + "."


def _memory_forget_response(key: str) -> str:
    return f"I forgot your {_memory_key_label(key)}."


def _memory_key_label(key: str) -> str:
    return " ".join(key.replace("_", " ").split())


def _select_direct_fact(
    subject: str,
    facts: Iterable[Any],
) -> tuple[str, Any | None]:
    candidates = list(facts)
    if not candidates:
        return "not_found", None
    subject_words = _memory_topic_words(subject)
    exact = [
        fact
        for fact in candidates
        if _memory_topic_words(str(fact.key).replace("_", " ")) == subject_words
    ]
    if len(exact) == 1:
        return "found", exact[0]
    if len(candidates) == 1:
        return "found", candidates[0]
    scores = [
        len(subject_words & _memory_topic_words(str(fact.key).replace("_", " ")))
        for fact in candidates
    ]
    if scores[0] > scores[1]:
        return "found", candidates[0]
    return "ambiguous", None


def _direct_memory_response(subject: str, fact: Any) -> str:
    value = " ".join(str(fact.value).split())
    if str(fact.key).startswith("note_"):
        return f"I remember that {value}."
    return f"Your {_memory_topic_label(subject)} is {value}."


def _memory_topic_words(value: str) -> set[str]:
    return {
        word
        for word in _request_key(value).split()
        if word not in {"a", "an", "my", "s", "the"}
    }


def _memory_topic_label(value: str) -> str:
    words = _request_key(value).split()
    return " ".join(words).replace(" s ", "'s ")


def _turn_contains_fact(turn: Any, fact: Any) -> bool:
    turn_text = f"{turn.user} {turn.assistant}"
    transcript = f" {_request_key(turn_text)} "
    source = _request_key(str(fact.source_text))
    value = _request_key(str(fact.value))
    if source != "<acknowledgement>" and f" {source} " in transcript:
        return True
    return (
        len(value) >= 2
        and value != "<acknowledgement>"
        and f" {value} " in transcript
    )


def _requests_silent_command(text: str) -> bool:
    normalized = " ".join(text.casefold().replace("’", "'").split())
    if "don't stop talking" in normalized or "do not stop talking" in normalized:
        return False
    return any(phrase in normalized for phrase in _SILENT_COMMAND_PHRASES)


def _requests_short_reply(text: str) -> bool:
    normalized = " ".join(text.casefold().replace("’", "'").split())
    return any(phrase in normalized for phrase in _SHORT_REPLY_PHRASES)


def _is_short_reply_followup(text: str) -> bool:
    words = _request_key(text).split()
    while words and words[0] in {"actually", "stop", "and", "please"}:
        words.pop(0)
    return " ".join(words) in _SHORT_REPLY_FOLLOWUPS


def _clear_emotional_self_report_mood(text: str) -> str | None:
    normalized = _request_key(text)
    prefixes = (
        "i am feeling ",
        "i m feeling ",
        "i am ",
        "i m ",
        "i feel ",
    )
    feeling = next(
        (
            normalized[len(prefix):]
            for prefix in prefixes
            if normalized.startswith(prefix)
        ),
        None,
    )
    if feeling is None:
        return None

    words = feeling.split()
    while words and words[0] in {"honestly", "pretty", "really", "so", "very"}:
        words.pop(0)
    feeling = " ".join(words)
    return next(
        (
            mood
            for mood, phrases in _CLEAR_EMOTIONAL_SELF_REPORTS
            if feeling in phrases
        ),
        None,
    )


def _simple_social_turn_category(text: str) -> str | None:
    normalized = " ".join(text.casefold().replace("’", "'").split())
    normalized = normalized.rstrip(".!?").strip()
    for category, phrases in _SIMPLE_SOCIAL_TURNS:
        if normalized in phrases:
            return category
    return None


def _memory_limits(config: dict[str, Any]) -> tuple[float, int]:
    settings = config.get("memory", {})
    max_age_seconds = float(settings.get("short_term_minutes", 10)) * 60.0
    max_turns = int(settings.get("short_term_turns", 8))
    return max_age_seconds, max_turns


def _bounded_planner_timeout(config: dict[str, Any]) -> float:
    raw = config.get("llm", {}).get("turn_plan_timeout_seconds", 5.0)
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return 5.0
    return min(max(timeout, 1.0), 60.0)


def _bounded_fact_timeout(config: dict[str, Any]) -> float:
    raw = config.get("memory", {}).get("fact_timeout_seconds", 5.0)
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        return 5.0
    return min(max(timeout, 1.0), 15.0)


def _request_key(value: str) -> str:
    normalised = "".join(
        character.lower() if character.isalnum() else " "
        for character in value
    )
    return " ".join(normalised.split()) or "<acknowledgement>"


def _clause_end(text: str, *, allow_early_comma: bool = False) -> int | None:
    """Choose a natural streamed speech boundary without letting buffers grow forever."""
    strong = _first_index(text, _STRONG_BOUNDARIES)
    if allow_early_comma:
        comma = text.find(",")
        if (
            _FIRST_CLAUSE_COMMA_MIN_CHARS <= comma < _FIRST_CLAUSE_COMMA_MAX_CHARS
            and (strong is None or comma < strong)
        ):
            return comma

    if strong is not None and strong < _SOFT_CLAUSE_CHARS:
        return strong

    if len(text) >= _SOFT_CLAUSE_CHARS:
        soft_limit = min(_SOFT_CLAUSE_CHARS, strong if strong is not None else len(text) - 1)
        comma = text.rfind(",", _MIN_COMMA_CLAUSE_CHARS - 1, soft_limit + 1)
        if comma >= _MIN_COMMA_CLAUSE_CHARS - 1:
            return comma

    if strong is not None and strong < _HARD_CLAUSE_CHARS:
        return strong

    if len(text) >= _HARD_CLAUSE_CHARS:
        hard_limit = _HARD_CLAUSE_CHARS - 1
        comma = text.rfind(",", _MIN_COMMA_CLAUSE_CHARS - 1, hard_limit + 1)
        if comma >= _MIN_COMMA_CLAUSE_CHARS - 1:
            return comma
        whitespace = max(
            text.rfind(" ", 0, _HARD_CLAUSE_CHARS),
            text.rfind("\t", 0, _HARD_CLAUSE_CHARS),
        )
        if whitespace >= 0:
            return whitespace

    return strong


def _first_index(text: str, characters: str) -> int | None:
    positions = [text.find(character) for character in characters]
    candidates = [position for position in positions if position >= 0]
    return min(candidates) if candidates else None
