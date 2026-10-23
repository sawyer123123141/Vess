"""Bounded, source-preserving Wikipedia lookup through the closed registry."""

import json
import threading
import unittest
from urllib.parse import parse_qs, urlparse

from brain.commands import CommandCall, CommandRegistry
from brain.llm import ConversationWorker, TurnPlan
from brain.memory import append_conversation_turn
from brain.web_search import WikipediaResult, WikipediaSearchClient
from state import State


CONFIG = {
    "personas": {"friendly": "Warm."},
    "memory": {"short_term_minutes": 10, "short_term_turns": 8},
    "commands": {"colors": {"blue": [10, 20, 30]}},
}


class WikipediaSearchClientTests(unittest.TestCase):
    def test_fixed_endpoint_returns_plain_source_preserving_result(self) -> None:
        opener = RecordingOpener(
            {
                "pages": [
                    {
                        "id": 1208,
                        "title": "Alan Turing",
                        "description": "English mathematician.",
                        "excerpt": "Alan Turing was an English mathematician.",
                    }
                ]
            }
        )
        client = WikipediaSearchClient(opener=opener, timeout_seconds=2.5)

        result = client.lookup("Alan Turing")

        self.assertEqual(
            result,
            WikipediaResult(
                title="Alan Turing",
                excerpt="English mathematician",
                url="https://en.wikipedia.org/wiki/Alan_Turing",
            ),
        )
        parsed = urlparse(opener.request.full_url)
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.netloc, "en.wikipedia.org")
        self.assertEqual(parse_qs(parsed.query)["q"], ["Alan Turing"])
        self.assertEqual(opener.timeout, 2.5)
        self.assertIn("Vess/", opener.request.get_header("User-agent"))

    def test_invalid_or_oversized_response_fails_closed(self) -> None:
        client = WikipediaSearchClient(
            opener=RecordingOpener({}, extra_bytes=WikipediaSearchClient.MAX_RESPONSE_BYTES),
        )

        with self.assertRaisesRegex(RuntimeError, "too large"):
            client.lookup("large result")

    def test_prefix_query_ranks_specific_title_above_generic_first_result(self) -> None:
        opener = RecordingOpener(
            {
                "pages": [
                    {
                        "title": "Lovelace",
                        "description": "Family name",
                        "excerpt": "Lovelace is a surname.",
                    },
                    {
                        "title": "Ada Lovelace",
                        "description": "English mathematician (1815–1852)",
                        "excerpt": "Ada Lovelace was an English mathematician.",
                    },
                    {
                        "title": "Linda Lovelace",
                        "description": "American actress",
                        "excerpt": "Linda Lovelace was an American actress.",
                    },
                ]
            }
        )

        result = WikipediaSearchClient(opener=opener).lookup("Ada lovel*")

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.title, "Ada Lovelace")
        parsed = urlparse(opener.request.full_url)
        self.assertEqual(parse_qs(parsed.query)["limit"], ["3"])

    def test_ordinary_query_keeps_provider_relevance_order(self) -> None:
        opener = RecordingOpener(
            {
                "pages": [
                    {
                        "title": "Mercury (planet)",
                        "description": "Smallest planet in the Solar System",
                    },
                    {
                        "title": "Planet",
                        "description": "Astronomical body orbiting a star",
                    },
                ]
            }
        )

        result = WikipediaSearchClient(opener=opener).lookup("smallest planet")

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.title, "Mercury (planet)")


class WikipediaRegistryTests(unittest.TestCase):
    def test_explicit_lookup_is_validated_and_returns_a_cited_spoken_answer(self) -> None:
        search = StaticSearchClient(
            WikipediaResult(
                "Alan Turing",
                "an English mathematician",
                "https://en.wikipedia.org/wiki/Alan_Turing",
            )
        )
        registry = CommandRegistry(CONFIG, State(), search_client=search)

        call = registry.match_explicit("Could you search Wikipedia for Alan Turing?")

        self.assertEqual(call, CommandCall("lookup_wikipedia", {"query": "Alan Turing"}))
        self.assertEqual(registry.execution_mode(call), "interruptible")
        self.assertIsNotNone(
            registry.validate(
                {"name": "lookup_wikipedia", "arguments": {"query": "Alan Turing"}}
            )
        )
        result = registry.execute(call)
        self.assertTrue(result.succeeded)
        self.assertEqual(
            result.spoken_response,
            "Wikipedia describes Alan Turing as an English mathematician.",
        )
        self.assertEqual(result.event_payload["source_url"], search.result.url)

    def test_lookup_rejects_empty_long_and_unexpected_arguments(self) -> None:
        registry = CommandRegistry(CONFIG, State(), search_client=StaticSearchClient(None))
        invalid = [
            {"name": "lookup_wikipedia", "arguments": {"query": ""}},
            {"name": "lookup_wikipedia", "arguments": {"query": "x" * 201}},
            {
                "name": "lookup_wikipedia",
                "arguments": {"query": "cats", "url": "https://example.com"},
            },
        ]

        for payload in invalid:
            with self.subTest(payload=payload):
                self.assertIsNone(registry.validate(payload))

    def test_contextual_correction_retries_the_recent_lookup(self) -> None:
        state = State()
        append_conversation_turn(
            state,
            "search wikipedia for AdderLoveLake",
            "Wikipedia describes Don Lake as a Canadian actor.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        registry = CommandRegistry(
            CONFIG,
            state,
            search_client=StaticSearchClient(None),
        )

        call = registry.match_contextual(
            "no, I meant Ada, lovely",
            state.conversation_turns,
        )

        self.assertEqual(
            call,
            CommandCall("lookup_wikipedia", {"query": "Ada lovel*"}),
        )

    def test_lookup_correction_requires_wikipedia_to_be_the_latest_turn(self) -> None:
        state = State()
        append_conversation_turn(
            state,
            "search wikipedia for AdderLoveLake",
            "Wikipedia describes Don Lake as a Canadian actor.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        append_conversation_turn(
            state,
            "tell me something else",
            "Something else.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        registry = CommandRegistry(
            CONFIG,
            state,
            search_client=StaticSearchClient(None),
        )

        call = registry.match_contextual(
            "no, I meant Ada, lovely",
            state.conversation_turns,
        )

        self.assertIsNone(call)

    def test_spelled_correction_keeps_context_across_corrections_and_barge_in(
        self,
    ) -> None:
        state = State()
        append_conversation_turn(
            state,
            "search wikipedia for Ada, Ada lovely",
            "Wikipedia describes Ada Wong as a character in Resident Evil.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        append_conversation_turn(
            state,
            "no, I meant out of lovely",
            "Wikipedia describes Lovelyz as a South Korean girl group.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        append_conversation_turn(
            state,
            "no, I'm Aida, lovely",
            "",
            status="interrupted",
            interrupted_clause="I see, Aida Lovelace was a British mathematician.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        registry = CommandRegistry(
            CONFIG,
            state,
            search_client=StaticSearchClient(None),
        )

        call = registry.match_contextual(
            "no no no no, A-D-A",
            state.conversation_turns,
        )

        self.assertEqual(
            call,
            CommandCall("lookup_wikipedia", {"query": "ada lovel*"}),
        )

    def test_spelled_correction_does_not_reuse_words_from_search_command(self) -> None:
        state = State()
        append_conversation_turn(
            state,
            "search wikipedia for Ada Lovelace",
            "Wikipedia describes Ada Lovelace as an English mathematician.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        registry = CommandRegistry(
            CONFIG,
            state,
            search_client=StaticSearchClient(None),
        )

        call = registry.match_contextual("no, A-D-A", state.conversation_turns)

        self.assertEqual(call, CommandCall("lookup_wikipedia", {"query": "ada"}))

    def test_network_failure_is_reported_without_inventing_an_answer(self) -> None:
        registry = CommandRegistry(CONFIG, State(), search_client=FailingSearchClient())

        result = registry.execute(CommandCall("lookup_wikipedia", {"query": "current test"}))

        self.assertFalse(result.succeeded)
        self.assertEqual(result.spoken_response, "I couldn't reach Wikipedia right now.")
        self.assertEqual(result.event_payload["status"], "error")
        self.assertNotIn("source_url", result.event_payload)

    def test_untrusted_provider_shape_is_not_spoken(self) -> None:
        registry = CommandRegistry(
            CONFIG,
            State(),
            search_client=StaticSearchClient({"title": "invented"}),
        )

        result = registry.execute(CommandCall("lookup_wikipedia", {"query": "test"}))

        self.assertFalse(result.succeeded)
        self.assertEqual(result.event_payload["status"], "invalid_result")
        self.assertNotIn("invented", result.spoken_response)


class WikipediaConversationFlowTests(unittest.TestCase):
    def test_explicit_lookup_bypasses_planner_and_preserves_source_evidence(self) -> None:
        state = State()
        log = RecordingLog()
        client = ConversationClient()
        voice = DeliveringVoice()
        registry = CommandRegistry(
            CONFIG,
            state,
            search_client=StaticSearchClient(
                WikipediaResult(
                    "Ada Lovelace",
                    "an English mathematician",
                    "https://en.wikipedia.org/wiki/Ada_Lovelace",
                )
            ),
        )
        worker = ConversationWorker(
            CONFIG,
            {"neutral": {}},
            state,
            log,
            client,
            voice,
            command_registry=registry,
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("look up Ada Lovelace on Wikipedia")
        worker.close()

        self.assertEqual(client.plan_calls, 0)
        self.assertEqual(client.stream_calls, 0)
        self.assertEqual(
            voice.clauses,
            [(1, "Wikipedia describes Ada Lovelace as an English mathematician.")],
        )
        event = next(payload for name, payload in log.events if name == "command_executed")
        self.assertEqual(event["source_url"], "https://en.wikipedia.org/wiki/Ada_Lovelace")

    def test_planner_can_select_lookup_from_the_same_closed_catalog(self) -> None:
        state = State()
        client = ConversationClient(
            TurnPlan(
                "neutral",
                True,
                {"name": "lookup_wikipedia", "arguments": {"query": "Ada Lovelace"}},
            )
        )
        voice = DeliveringVoice()
        registry = CommandRegistry(
            CONFIG,
            state,
            search_client=StaticSearchClient(
                WikipediaResult(
                    "Ada Lovelace",
                    "an English mathematician",
                    "https://en.wikipedia.org/wiki/Ada_Lovelace",
                )
            ),
        )
        worker = ConversationWorker(
            CONFIG,
            {"neutral": {}},
            state,
            RecordingLog(),
            client,
            voice,
            command_registry=registry,
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("who was Ada Lovelace?")
        worker.close()

        self.assertEqual(client.plan_calls, 1)
        self.assertEqual(client.stream_calls, 0)
        self.assertEqual(
            voice.clauses,
            [(1, "Wikipedia describes Ada Lovelace as an English mathematician.")],
        )

    def test_interruption_supersedes_lookup_without_waiting_for_network_commit_lock(self) -> None:
        state = State()
        search = BlockingSearchClient()
        log = RecordingLog()
        client = ConversationClient()
        voice = DeliveringVoice()
        worker = ConversationWorker(
            CONFIG,
            {"neutral": {}},
            state,
            log,
            client,
            voice,
            command_registry=CommandRegistry(CONFIG, state, search_client=search),
        )
        voice.delivery_callback = worker.handle_delivery
        worker.start()
        worker.submit("search Wikipedia for Alan Turing")
        self.assertTrue(search.started.wait(timeout=0.5))

        submitted = threading.Event()
        submit_thread = threading.Thread(
            target=lambda: (worker.submit("tell me something"), submitted.set()),
            daemon=True,
        )
        submit_thread.start()
        self.assertTrue(
            submitted.wait(timeout=0.25),
            "an interruptible lookup held the generation lock",
        )
        search.release.set()
        submit_thread.join(timeout=1.0)
        worker.close()

        self.assertEqual(voice.clauses, [(2, "Fresh answer.")])
        names = [event["event"] for event in state.debug_snapshot()["events"]]
        self.assertIn("command_result_discarded", names)
        self.assertNotIn("command_executed", [name for name, _ in log.events])
        self.assertIn("command_result_discarded", [name for name, _ in log.events])

    def test_spoken_correction_reruns_lookup_without_planner_or_chat(self) -> None:
        state = State()
        append_conversation_turn(
            state,
            "search wikipedia for AdderLoveLake",
            "Wikipedia describes Don Lake as a Canadian actor.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        search = StaticSearchClient(
            WikipediaResult(
                "Ada Lovelace",
                "English mathematician (1815–1852)",
                "https://en.wikipedia.org/wiki/Ada_Lovelace",
            )
        )
        client = ConversationClient()
        voice = DeliveringVoice()
        worker = ConversationWorker(
            CONFIG,
            {"neutral": {}},
            state,
            RecordingLog(),
            client,
            voice,
            command_registry=CommandRegistry(CONFIG, state, search_client=search),
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("no, I meant Ada, lovely")
        worker.close()

        self.assertEqual(search.queries, ["Ada lovel*"])
        self.assertEqual(client.plan_calls, 0)
        self.assertEqual(client.stream_calls, 0)
        self.assertEqual(
            voice.clauses,
            [
                (
                    1,
                    "Wikipedia describes Ada Lovelace as English mathematician "
                    "(1815–1852).",
                )
            ],
        )

    def test_spelled_barge_in_correction_reruns_lookup_without_chat(self) -> None:
        state = State()
        append_conversation_turn(
            state,
            "search wikipedia for Ada, Ada lovely",
            "Wikipedia describes Ada Wong as a character in Resident Evil.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        append_conversation_turn(
            state,
            "no, I meant out of lovely",
            "Wikipedia describes Lovelyz as a South Korean girl group.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        append_conversation_turn(
            state,
            "no, I'm Aida, lovely",
            "",
            status="interrupted",
            interrupted_clause="I see, Aida Lovelace was a British mathematician.",
            max_age_seconds=600.0,
            max_turns=8,
        )
        search = StaticSearchClient(
            WikipediaResult(
                "Ada Lovelace",
                "English mathematician (1815–1852)",
                "https://en.wikipedia.org/wiki/Ada_Lovelace",
            )
        )
        client = ConversationClient()
        voice = DeliveringVoice()
        worker = ConversationWorker(
            CONFIG,
            {"neutral": {}},
            state,
            RecordingLog(),
            client,
            voice,
            command_registry=CommandRegistry(CONFIG, state, search_client=search),
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("no no no no, A-D-A")
        worker.close()

        self.assertEqual(search.queries, ["ada lovel*"])
        self.assertEqual(client.plan_calls, 0)
        self.assertEqual(client.stream_calls, 0)
        self.assertEqual(
            voice.clauses,
            [
                (
                    1,
                    "Wikipedia describes Ada Lovelace as English mathematician "
                    "(1815–1852).",
                )
            ],
        )


class RecordingOpener:
    def __init__(self, payload: dict[str, object], *, extra_bytes: int = 0) -> None:
        self.payload = json.dumps(payload).encode("utf-8") + (b"x" * extra_bytes)
        self.request = None
        self.timeout = None

    def __call__(self, request, *, timeout):
        self.request = request
        self.timeout = timeout
        return ByteResponse(self.payload)


class ByteResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def read(self, limit: int = -1) -> bytes:
        return self.payload if limit < 0 else self.payload[:limit]

    def close(self) -> None:
        pass


class StaticSearchClient:
    def __init__(self, result: object | None) -> None:
        self.result = result
        self.queries: list[str] = []

    def lookup(self, query: str) -> object | None:
        self.queries.append(query)
        return self.result


class FailingSearchClient:
    def lookup(self, query: str) -> WikipediaResult | None:
        raise OSError("offline")


class BlockingSearchClient:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def lookup(self, query: str) -> WikipediaResult:
        self.started.set()
        self.release.wait(timeout=1.0)
        return WikipediaResult(
            "Alan Turing",
            "Alan Turing was an English mathematician.",
            "https://en.wikipedia.org/wiki/Alan_Turing",
        )


class ConversationClient:
    def __init__(self, plan: TurnPlan | None = None) -> None:
        self.plan = plan or TurnPlan("neutral", False, None)
        self.plan_calls = 0
        self.stream_calls = 0

    def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
        self.plan_calls += 1
        return self.plan

    def stream(self, prompt, config):
        self.stream_calls += 1
        yield "Fresh answer."


class DeliveringVoice:
    def __init__(self) -> None:
        self.clauses: list[tuple[int, str]] = []
        self.delivery_callback = None

    def begin_generation(self, generation_id: int) -> None:
        pass

    def enqueue(self, text: str, generation_id: int | None = None, **kwargs) -> None:
        assert generation_id is not None
        self.clauses.append((generation_id, text))
        if self.delivery_callback is not None:
            self.delivery_callback(
                "clause_started", {"generation_id": generation_id, "text": text}
            )
            self.delivery_callback(
                "clause_completed", {"generation_id": generation_id, "text": text}
            )

    def finish_generation(self, generation_id: int) -> None:
        if self.delivery_callback is not None:
            self.delivery_callback(
                "generation_playback_drained", {"generation_id": generation_id}
            )

    def enqueue_acknowledgement(self, generation_id: int | None = None) -> None:
        pass


class RecordingLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, event_type: str, payload: dict[str, object]) -> None:
        self.events.append((event_type, payload))


if __name__ == "__main__":
    unittest.main()
