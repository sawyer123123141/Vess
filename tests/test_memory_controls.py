"""Explicit durable-memory controls and their conversation receipts."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from brain.facts import (
    DurableFact,
    FactCandidate,
    FactMemory,
    ForgetResult,
    match_direct_memory_query,
    match_memory_request,
)
from brain.llm import ConversationWorker, TurnPlan
from brain.memory import append_conversation_turn
from state import State


class MemoryRequestParsingTests(unittest.TestCase):
    def test_matches_explicit_memory_controls_without_claiming_memory_questions(self) -> None:
        remember = match_memory_request("Please remember that my dog is Rex.")
        forget = match_memory_request("Forget about my favorite color.")
        inspect = match_memory_request("What do you remember about me?")

        self.assertEqual((remember.action, remember.subject), ("remember", "my dog is Rex."))
        self.assertEqual((forget.action, forget.subject), ("forget", "my favorite color."))
        self.assertEqual((inspect.action, inspect.subject), ("inspect", ""))
        self.assertIsNone(match_memory_request("Do you remember when we discussed rainbows?"))

    def test_matches_direct_personal_fact_questions(self) -> None:
        self.assertEqual(
            match_direct_memory_query("What's my favorite color?"),
            "favorite color",
        )
        self.assertEqual(
            match_direct_memory_query("What is my dog's name?"),
            "dog s name",
        )
        self.assertIsNone(match_direct_memory_query("Why is the sky blue?"))
        self.assertIsNone(match_direct_memory_query("What's my next step?"))


class ExplicitFactMemoryTests(unittest.TestCase):
    def test_explicit_extract_store_update_and_forget_are_synchronous(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.sqlite3"
            values = iter(("blue", "green"))
            seen_known: list[tuple[str, ...]] = []

            def extractor(_text: str, known: tuple[str, ...]) -> list[FactCandidate]:
                seen_known.append(known)
                return [FactCandidate("favorite_color", next(values))]

            memory = FactMemory(path, extractor)
            first_candidates = memory.extract_explicit("first preference")
            first = memory.store_candidates("first preference", first_candidates)
            second_candidates = memory.extract_explicit("updated preference")
            second = memory.store_candidates("updated preference", second_candidates)
            forgotten = memory.forget_relevant("my favorite color")
            remaining = memory.list_facts()
            memory.close()

        self.assertEqual(seen_known, [(), ("favorite_color",)])
        self.assertEqual([(fact.key, fact.value) for fact in first], [("favorite_color", "blue")])
        self.assertEqual([(fact.key, fact.value) for fact in second], [("favorite_color", "green")])
        self.assertEqual(forgotten.status, "forgotten")
        self.assertEqual([fact.key for fact in forgotten.facts], ["favorite_color"])
        self.assertEqual(remaining, [])

    def test_forget_refuses_ambiguous_or_missing_matches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.sqlite3"
            memory = FactMemory(
                path,
                lambda _text, _known: [
                    FactCandidate("dog_name", "Rex"),
                    FactCandidate("dog_breed", "collie"),
                ],
            )
            memory.store_candidates("dog facts", memory.extract_explicit("dog facts"))
            ambiguous = memory.forget_relevant("dog")
            missing = memory.forget_relevant("favorite color")
            keys = memory.known_keys()
            memory.close()

        self.assertEqual(ambiguous, ForgetResult("ambiguous", ()))
        self.assertEqual(missing, ForgetResult("not_found", ()))
        self.assertEqual(keys, ("dog_breed", "dog_name"))


class MemoryConversationControlTests(unittest.TestCase):
    def test_remember_command_bypasses_planner_and_reports_only_after_storage(self) -> None:
        memory = RecordingMemory()
        state, log, client, voice, worker = _worker(memory)

        worker.start()
        worker.submit("Remember that my favorite color is blue.")
        worker.close()

        self.assertEqual(memory.extracted, ["my favorite color is blue."])
        self.assertEqual(memory.stored_sources, ["my favorite color is blue."])
        self.assertEqual(memory.background, [])
        self.assertEqual(client.plan_requests, 0)
        self.assertEqual(client.stream_requests, 0)
        self.assertEqual([text for _, text in voice.clauses], ["I'll remember that."])
        self.assertIn("durable_memory_stored", _debug_names(state))
        self.assertIn("durable_memory_stored", [name for name, _ in log.events])

    def test_superseded_remember_never_commits_stale_fact(self) -> None:
        memory = BlockingMemory()
        state, _log, client, voice, worker = _worker(memory)
        worker.start()

        worker.submit("Remember that my favorite color is blue.")
        self.assertTrue(memory.extract_started.wait(timeout=0.5))
        worker.submit("Tell me something else.")
        memory.release_extract.set()
        worker.close()

        self.assertEqual(memory.stored_sources, [])
        self.assertEqual([text for _, text in voice.clauses], ["Unexpected chat response."])
        self.assertIn("stale_response_cancelled", _debug_names(state))

    def test_inspect_and_forget_use_deterministic_receipts(self) -> None:
        memory = RecordingMemory()
        memory.facts = [
            DurableFact("favorite_color", "blue", "source", 1.0, 2.0),
            DurableFact("dog_name", "Rex", "source", 1.0, 3.0),
        ]
        state, _log, client, voice, worker = _worker(memory)

        worker.start()
        worker.submit("What do you remember about me?")
        worker.close()

        self.assertEqual(
            [text for _, text in voice.clauses],
            ["I remember: dog name is Rex; favorite color is blue."],
        )
        self.assertEqual(client.plan_requests, 0)
        self.assertIn("durable_memory_recalled", _debug_names(state))

        state, _log, client, voice, worker = _worker(memory)
        worker.start()
        worker.submit("Forget my favorite color.")
        worker.close()

        self.assertEqual([text for _, text in voice.clauses], ["I forgot your favorite color."])
        self.assertEqual(client.plan_requests, 0)
        self.assertIn("durable_memory_forgotten", _debug_names(state))

    def test_forget_removes_matching_short_term_turn_before_later_prompts(self) -> None:
        memory = RecordingMemory()
        memory.facts = [
            DurableFact(
                "favorite_color",
                "blue",
                "my favorite color is blue.",
                1.0,
                2.0,
            )
        ]
        state, log, _client, _voice, worker = _worker(memory)
        append_conversation_turn(
            state,
            "Remember that my favorite color is blue.",
            "I'll remember that.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        append_conversation_turn(
            state,
            "How is the weather?",
            "Quiet here.",
            max_age_seconds=600.0,
            max_turns=8,
        )

        worker.start()
        worker.submit("Forget my favorite color.")
        worker.close()

        with state.locked():
            transcript = " ".join(
                f"{turn.user} {turn.assistant}" for turn in state.conversation_turns
            ).lower()
        self.assertNotIn("blue", transcript)
        self.assertIn("how is the weather", transcript)
        forgotten = next(payload for name, payload in log.events if name == "durable_memory_forgotten")
        self.assertEqual(forgotten["short_term_turns_removed"], 1)

    def test_direct_memory_question_bypasses_planner_and_chat(self) -> None:
        memory = RecordingMemory()
        memory.facts = [
            DurableFact("favorite_color", "blue", "source", 1.0, 2.0),
            DurableFact("favorite_food", "pizza", "source", 1.0, 1.0),
        ]
        state, log, client, voice, worker = _worker(memory)

        worker.start()
        worker.submit("What's my favorite color?")
        worker.close()

        self.assertEqual([text for _, text in voice.clauses], ["Your favorite color is blue."])
        self.assertEqual(client.plan_requests, 0)
        self.assertEqual(client.stream_requests, 0)
        self.assertEqual(memory.background, [])
        recalled = next(payload for name, payload in log.events if name == "durable_memory_recalled")
        self.assertEqual(recalled["action"], "direct_answer")
        self.assertEqual(recalled["keys"], ["favorite_color"])
        self.assertIn("direct_memory_answered", _debug_names(state))

    def test_missing_direct_memory_question_answers_honestly_without_chat(self) -> None:
        memory = RecordingMemory()
        _state, _log, client, voice, worker = _worker(memory)

        worker.start()
        worker.submit("What's my favorite color?")
        worker.close()

        self.assertEqual(
            [text for _, text in voice.clauses],
            ["I don't remember your favorite color."],
        )
        self.assertEqual(client.plan_requests, 0)
        self.assertEqual(client.stream_requests, 0)

    def test_direct_memory_read_failure_is_not_reported_as_missing(self) -> None:
        memory = FailingDirectMemory()
        state, _log, client, voice, worker = _worker(memory)

        worker.start()
        worker.submit("What's my favorite color?")
        worker.close()

        self.assertEqual(
            [text for _, text in voice.clauses],
            ["My lasting memory isn't available right now."],
        )
        self.assertEqual(client.plan_requests, 0)
        error = next(
            event
            for event in state.debug_snapshot()["events"]
            if event["event"] == "durable_memory_error"
        )
        self.assertEqual(error["stage"], "direct_recall")


def _debug_names(state: State) -> list[str]:
    return [event["event"] for event in state.debug_snapshot()["events"]]


def _worker(memory: object):
    state = State()
    log = RecordingLog()
    client = RecordingClient()
    voice = DeliveringVoice()
    worker = ConversationWorker(
        {
            "personas": {"friendly": "Warm."},
            "memory": {"short_term_minutes": 10, "short_term_turns": 8},
        },
        {"neutral": {}},
        state,
        log,
        client,
        voice,
        durable_memory=memory,
    )
    voice.delivery_callback = worker.handle_delivery
    return state, log, client, voice, worker


class RecordingMemory:
    def __init__(self) -> None:
        self.facts: list[DurableFact] = []
        self.extracted: list[str] = []
        self.stored_sources: list[str] = []
        self.background: list[str] = []
        self.queries: list[tuple[str, int]] = []

    def extract_explicit(self, text: str) -> list[FactCandidate]:
        self.extracted.append(text)
        return [FactCandidate("favorite_color", "blue")]

    def store_candidates(self, source: str, candidates) -> list[DurableFact]:
        self.stored_sources.append(source)
        facts = [DurableFact(candidate.key, candidate.value, source, 1.0, 2.0) for candidate in candidates]
        self.facts = facts
        return facts

    def list_facts(self, *, limit: int = 5) -> list[DurableFact]:
        return sorted(self.facts, key=lambda fact: fact.updated_at, reverse=True)[:limit]

    def relevant_facts(self, query: str, *, limit: int = 5) -> list[DurableFact]:
        self.queries.append((query, limit))
        query_words = set(query.replace("_", " ").lower().split())
        ranked = sorted(
            self.facts,
            key=lambda fact: (
                len(query_words & set(fact.key.replace("_", " ").split())),
                fact.updated_at,
            ),
            reverse=True,
        )
        return [
            fact
            for fact in ranked
            if query_words & set(fact.key.replace("_", " ").split())
        ][:limit]

    def forget_relevant(self, query: str) -> ForgetResult:
        matches = [fact for fact in self.facts if "favorite_color" == fact.key]
        if not matches:
            return ForgetResult("not_found", ())
        self.facts = [fact for fact in self.facts if fact not in matches]
        return ForgetResult("forgotten", tuple(matches))

    def remember(self, text: str) -> None:
        self.background.append(text)


class BlockingMemory(RecordingMemory):
    def __init__(self) -> None:
        super().__init__()
        self.extract_started = threading.Event()
        self.release_extract = threading.Event()

    def extract_explicit(self, text: str) -> list[FactCandidate]:
        self.extract_started.set()
        self.release_extract.wait(timeout=1.0)
        return super().extract_explicit(text)


class FailingDirectMemory(RecordingMemory):
    def direct_recall(self, query: str, *, limit: int = 5) -> list[DurableFact]:
        raise RuntimeError("database unavailable")


class RecordingClient:
    def __init__(self) -> None:
        self.plan_requests = 0
        self.stream_requests = 0

    def plan_turn(self, *_args, **_kwargs) -> TurnPlan:
        self.plan_requests += 1
        return TurnPlan("neutral", False, None)

    def stream(self, *_args, **_kwargs):
        self.stream_requests += 1
        yield "Unexpected chat response."


class RecordingLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, event_type: str, payload: dict[str, object]) -> None:
        self.events.append((event_type, payload))


class DeliveringVoice:
    def __init__(self) -> None:
        self.clauses: list[tuple[int, str]] = []
        self.delivery_callback = None

    def begin_generation(self, generation_id: int) -> None:
        pass

    def enqueue(self, text: str, generation_id: int | None = None, **_kwargs) -> None:
        assert generation_id is not None
        self.clauses.append((generation_id, text))
        self.delivery_callback("clause_started", {"generation_id": generation_id, "text": text})
        self.delivery_callback("clause_completed", {"generation_id": generation_id, "text": text})

    def finish_generation(self, generation_id: int) -> None:
        self.delivery_callback("generation_playback_drained", {"generation_id": generation_id})


if __name__ == "__main__":
    unittest.main()
