"""Prompt and stream parsing behavior for the local LLM client."""

import json
import time
import unittest
from unittest.mock import patch

from brain.commands import CommandRegistry
from brain.llm import (
    ConversationWorker,
    OllamaClient,
    SpeechClause,
    TurnPlan,
    _clear_emotional_self_report_mood,
    _decode_turn_plan,
    build_prompt,
    split_clauses,
)
from brain.memory import append_conversation_turn
from performance import PerformanceCue
from state import State


PERFORMANCES = {
    "neutral": {"intensity": 0.0, "shape": {}, "movement": {}, "voice": {"events": ()}},
    "amused": {"intensity": 0.5, "shape": {}, "movement": {}, "voice": {"events": ("chuckle",)}},
    "playful": {"intensity": 0.65, "shape": {}, "movement": {}, "voice": {"events": ("chuckle", "laugh")}},
    "thoughtful": {"intensity": 0.55, "shape": {}, "movement": {}, "voice": {"events": ()}},
}


class LlmTests(unittest.TestCase):
    def test_clear_emotional_self_report_requires_an_unambiguous_whole_utterance(self) -> None:
        cases = {
            "I'm really happy!": "happy",
            "I feel pretty awful": "sad",
            "I am very frustrated": "annoyed",
            "I'm curious": "curious",
            "I'm not doing great": None,
            "I'm happy, search for Ada Lovelace": None,
            "Great, now it broke": None,
        }

        for request, expected in cases.items():
            with self.subTest(request=request):
                self.assertEqual(_clear_emotional_self_report_mood(request), expected)

    def test_conversation_error_records_the_failed_generation(self) -> None:
        class BrokenClient(FakeClient):
            def stream(self, prompt, config):
                raise TimeoutError("backend timed out")
        state = State()
        log = RecordingLog()
        worker = ConversationWorker({}, {"neutral": {}}, state, log, BrokenClient(), RecordingVoice())
        worker.start()
        worker.submit("Explain rain")
        worker.close()
        error = next(payload for name, payload in log.events if name == "conversation_error")
        self.assertEqual(error, {"generation_id": 1, "error": "backend timed out"})
        debug_error = next(row for row in state.debug_snapshot()["events"] if row["event"] == "conversation_error")
        self.assertEqual(debug_error["generation_id"], 1)

    def test_stream_failure_identifies_wait_for_headers(self) -> None:
        def fail(*args, **kwargs):
            raise TimeoutError("timed out")
        with self.assertRaisesRegex(RuntimeError, "response headers.*TimeoutError.*timed out"):
            list(OllamaClient(opener=fail).stream("Prompt", {}))

    def test_stream_failure_identifies_body_and_closes_response(self) -> None:
        class BrokenResponse:
            closed = False
            def __iter__(self):
                raise TimeoutError("timed out")
            def close(self):
                self.closed = True
        response = BrokenResponse()
        with self.assertRaisesRegex(RuntimeError, "response stream.*TimeoutError.*timed out"):
            list(OllamaClient(opener=lambda *args, **kwargs: response).stream("Prompt", {}))
        self.assertTrue(response.closed)

    def test_first_playback_derives_generation_scoped_conversation_latency(self) -> None:
        state = State()
        voice = RecordingVoice()
        log = RecordingLog()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            log,
            FakeClient(),
            voice,
            performances=PERFORMANCES,
        )

        with patch(
            "brain.llm.time.perf_counter",
            side_effect=[11.0, 11.1, 11.2, 12.0],
        ):
            worker.start()
            worker.submit_with_timing(
                "Tell me something",
                {
                    "speech_ended_at": 9.0,
                    "utterance_finalized_at": 9.45,
                    "transcription_started_at": 9.5,
                    "transcription_finished_at": 10.0,
                    "latency_timing_valid": True,
                    "endpoint_wait_ms": 450.0,
                    "transcription_queue_ms": 50.0,
                    "transcription_ms": 500.0,
                    "speech_to_transcript_ms": 1000.0,
                    "utterance_seconds": 1.0,
                    "transcription_rtf": 0.5,
                },
            )
            worker.close()

        initial = state.debug_snapshot()["values"]
        self.assertEqual(initial["latency_generation_id"], 1)
        self.assertEqual(initial["endpoint_wait_ms"], 450.0)
        self.assertIsNone(initial["tts_first_audio_ms"])

        worker.handle_synthesis_timing(
            {
                "generation_id": 1,
                "worker_wait_ms": 25.0,
                "synthesis_ms": 1475.0,
            }
        )
        worker.handle_delivery(
            "clause_started",
            {
                "generation_id": 1,
                "text": "First, then second.",
                "playback_delivery_started_at": 13.5,
            },
        )

        values = state.debug_snapshot()["values"]
        self.assertEqual(values["tts_first_audio_ms"], 1500.0)
        self.assertEqual(values["speech_end_to_playback_ms"], 4500.0)
        latency = next(payload for name, payload in log.events if name == "turn_latency")
        self.assertEqual(
            latency,
            {
                "generation_id": 1,
                "latency_timing_valid": True,
                "playback_marker": "pre_delivery_callback",
                "endpoint_wait_ms": 450.0,
                "transcription_queue_ms": 50.0,
                "transcription_ms": 500.0,
                "speech_to_transcript_ms": 1000.0,
                "utterance_seconds": 1.0,
                "transcription_rtf": 0.5,
                "llm_first_clause_ms": 1000.0,
                "tts_worker_wait_ms": 25.0,
                "tts_first_synthesis_ms": 1475.0,
                "tts_first_audio_ms": 1500.0,
                "speech_end_to_playback_ms": 4500.0,
            },
        )

    def test_cancelled_generation_cannot_publish_delayed_playback_latency(self) -> None:
        state = State()
        log = RecordingLog()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            log,
            FakeClient(),
            RecordingVoice(),
            performances=PERFORMANCES,
        )

        with patch("brain.llm.time.perf_counter", side_effect=[11.0, 12.0]):
            worker.start()
            worker.submit_with_timing(
                "Tell me something",
                {
                    "speech_ended_at": 9.0,
                    "latency_timing_valid": True,
                    "endpoint_wait_ms": 450.0,
                    "transcription_queue_ms": 50.0,
                    "transcription_ms": 500.0,
                    "speech_to_transcript_ms": 1000.0,
                    "utterance_seconds": 1.0,
                    "transcription_rtf": 0.5,
                },
            )
            worker.close()

        self.assertTrue(worker.cancel_generation(1, "test"))
        worker.handle_delivery(
            "clause_started",
            {
                "generation_id": 1,
                "text": "First, then second.",
                "playback_delivery_started_at": 13.5,
            },
        )

        values = state.debug_snapshot()["values"]
        self.assertIsNone(values["tts_first_audio_ms"])
        self.assertIsNone(values["speech_end_to_playback_ms"])
        self.assertNotIn("turn_latency", [name for name, _payload in log.events])

    def test_split_clauses_keeps_short_comma_phrase_together(self) -> None:
        self.assertEqual(
            list(split_clauses(["First, then", " second.", " Last"], PERFORMANCES)),
            [
                SpeechClause("First, then second.", PerformanceCue()),
                SpeechClause("Last", PerformanceCue()),
            ],
        )

    def test_split_clauses_keeps_real_phrase_boundaries_together(self) -> None:
        self.assertEqual(
            list(
                split_clauses(
                    [
                        "and blue light is scattered more than other colors because it travels as shorter,",
                        " smaller waves. It's like a big, natural color show!",
                    ],
                    PERFORMANCES,
                )
            ),
            [
                SpeechClause(
                    "and blue light is scattered more than other colors because it travels as shorter, smaller waves.",
                    PerformanceCue(),
                ),
                SpeechClause("It's like a big, natural color show!", PerformanceCue()),
            ],
        )

    def test_split_clauses_uses_comma_fallback_for_long_streaming_sentence(self) -> None:
        prefix = "A" * 70
        middle = "B" * 70
        chunks = [f"{prefix}, {middle}, and this eventually finishes."]

        self.assertEqual(
            list(split_clauses(chunks, PERFORMANCES)),
            [
                SpeechClause(f"{prefix},", PerformanceCue()),
                SpeechClause(f"{middle}, and this eventually finishes.", PerformanceCue()),
            ],
        )

    def test_split_clauses_emergency_splits_punctuation_free_text(self) -> None:
        words = ["abcdefghij"] * 25
        clauses = list(split_clauses([" ".join(words)], PERFORMANCES))

        self.assertGreater(len(clauses), 1)
        self.assertTrue(all(len(clause.text) <= 180 for clause in clauses[:-1]))
        self.assertEqual(" ".join(clause.text for clause in clauses), " ".join(words))

    def test_tagged_sentences_become_structured_clauses(self) -> None:
        clauses = list(
            split_clauses(
                [
                    "[[vess:thought",
                    "ful]] Think first. ",
                    "[[vess:playful]] Then joke!",
                ],
                PERFORMANCES,
            )
        )

        self.assertEqual(
            clauses,
            [
                SpeechClause("Think first.", PerformanceCue("thoughtful", 0.55)),
                SpeechClause("Then joke!", PerformanceCue("playful", 0.65)),
            ],
        )

    def test_unknown_reserved_tag_is_stripped_and_neutral(self) -> None:
        self.assertEqual(
            list(split_clauses(["[[vess:chaos]] Hello."], PERFORMANCES)),
            [SpeechClause("Hello.", PerformanceCue())],
        )

    def test_untagged_sentence_is_neutral(self) -> None:
        self.assertEqual(
            list(split_clauses(["Hello."], PERFORMANCES)),
            [SpeechClause("Hello.", PerformanceCue())],
        )

    def test_markdown_asterisks_are_never_sent_to_speech(self) -> None:
        self.assertEqual(
            list(split_clauses(["[[vess:playful]] Got it! *My eyes shift.*"])),
            [
                SpeechClause("Got it!", PerformanceCue()),
                SpeechClause("My eyes shift.", PerformanceCue()),
            ],
        )

    def test_untagged_sentences_inherit_latest_cue_across_boundaries(self) -> None:
        long_prefix = "A" * 70
        long_middle = "B" * 70
        clauses = list(
            split_clauses(
                [
                    f"[[vess:playful]] {long_prefix}, {long_middle}, and finish. Next sentence."
                ],
                PERFORMANCES,
            )
        )

        self.assertEqual(clauses[0].performance.expression, "playful")
        self.assertEqual(clauses[1].performance.expression, "playful")
        self.assertEqual(clauses[-1].performance.expression, "playful")

    def test_optional_event_is_validated_and_limited_per_response(self) -> None:
        clauses = list(split_clauses([
            "[[vess:amused|chuckle]] That's good. "
            "[[vess:playful|laugh]] Very good."
        ], PERFORMANCES))
        self.assertEqual(clauses, [
            SpeechClause("That's good.", PerformanceCue("amused", 0.5, "chuckle")),
            SpeechClause("Very good.", PerformanceCue("playful", 0.65)),
        ])

    def test_disallowed_event_keeps_valid_visual_expression(self) -> None:
        self.assertEqual(
            list(split_clauses(
                ["[[vess:thoughtful|laugh]] Maybe."],
                PERFORMANCES,
            )),
            [SpeechClause("Maybe.", PerformanceCue("thoughtful", 0.55))],
        )

    def test_fragmented_event_marker_never_leaks_metadata(self) -> None:
        self.assertEqual(
            list(split_clauses(
                ["[[vess:amu", "sed|chuckle]] That's good."],
                PERFORMANCES,
            )),
            [SpeechClause("That's good.", PerformanceCue("amused", 0.5, "chuckle"))],
        )

    def test_event_is_not_repeated_across_comma_split_clauses(self) -> None:
        prefix = "A" * 70
        middle = "B" * 70
        clauses = list(split_clauses(
            [f"[[vess:amused|chuckle]] {prefix}, {middle}, and finish."],
            PERFORMANCES,
        ))
        self.assertEqual(clauses[0].performance.event, "chuckle")
        self.assertTrue(all(clause.performance.event is None for clause in clauses[1:]))

    def test_inherited_expression_does_not_repeat_event_across_sentences(self) -> None:
        clauses = list(split_clauses(
            ["[[vess:amused|chuckle]] That's good. Still funny."],
            PERFORMANCES,
        ))

        self.assertEqual(
            clauses,
            [
                SpeechClause("That's good.", PerformanceCue("amused", 0.5, "chuckle")),
                SpeechClause("Still funny.", PerformanceCue("amused", 0.5)),
            ],
        )

    def test_prompt_puts_grounded_identity_and_history_before_current_request(self) -> None:
        config = {
            "personas": {"friendly": "Warm and casual."},
            "memory": {"short_term_minutes": 10, "short_term_turns": 8},
        }
        moods = {
            "neutral": {"prompt": ""},
            "annoyed": {"prompt": "You're mildly irritated."},
        }
        state = State(persona="friendly", mood="annoyed", person_present=True)
        append_conversation_turn(
            state,
            "How was your day?",
            "Pretty quiet so far.",
            timestamp=time.time(),
            max_age_seconds=600.0,
            max_turns=8,
        )

        prompt = build_prompt(config, moods, state, "Why?", performances=PERFORMANCES)

        self.assertLess(prompt.index("You are Vess"), prompt.index("Current state:"))
        self.assertIn("human body", prompt.lower())
        self.assertIn("do not invent", prompt.lower())
        self.assertIn(
            "Never claim you changed state or used a tool unless a verified result",
            prompt,
        )
        self.assertIn("Mood: annoyed. You're mildly irritated.", prompt)
        self.assertIn("Recent conversation:", prompt)
        self.assertIn("User: How was your day?", prompt)
        self.assertIn("Vess: Pretty quiet so far.", prompt)
        self.assertLess(
            prompt.index("User: How was your day?"),
            prompt.index("Current request:\nWhy?"),
        )
        for label in PERFORMANCES:
            self.assertIn(f"[[vess:{label}]]", prompt)
        self.assertIn("Response format:", prompt)

    def test_prompt_requests_direct_wording_and_optional_events(self) -> None:
        prompt = build_prompt(
            {"personas": {"friendly": "Warm."}},
            {"sad": {"prompt": "You're deflated."}},
            State(mood="sad"),
            "I had a rough day",
            performances=PERFORMANCES,
        )
        self.assertIn("Use contractions and direct, specific phrasing", prompt)
        self.assertIn("Do not add empty enthusiasm", prompt)
        self.assertIn("at most one optional event", prompt)
        self.assertIn(
            "Keep the same delivery across consecutive sentences unless the emotional meaning clearly changes",
            prompt,
        )
        self.assertIn("[[vess:amused|chuckle]]", prompt)
        self.assertIn("Mood: sad", prompt)

    def test_prompt_makes_short_reply_requests_one_sentence(self) -> None:
        for request in (
            "Actually, stop. Give me the short version.",
            "Stop, give me the short answer.",
        ):
            with self.subTest(request=request):
                prompt = build_prompt(
                    {"personas": {"friendly": "Warm."}},
                    {"neutral": {}},
                    State(),
                    request,
                    performances=PERFORMANCES,
                )

                self.assertIn("Answer in exactly one short sentence", prompt)
                self.assertIn("Use no more than 12 spoken words", prompt)

    def test_prompt_reserves_appended_events_for_semantically_natural_moments(self) -> None:
        prompt = build_prompt(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            State(),
            "Good morning",
            performances=PERFORMANCES,
        )

        self.assertIn("event plays after that sentence", prompt)
        self.assertIn("Do not use one for a greeting, consolation, or disagreement", prompt)

    def test_prompt_prioritizes_the_cause_in_factual_explanations(self) -> None:
        prompt = build_prompt(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            State(),
            "Why does the sky change color?",
            performances=PERFORMANCES,
        )

        self.assertIn("For factual questions, state the accurate cause or mechanism first", prompt)

    def test_prompt_keeps_spoken_replies_in_english(self) -> None:
        prompt = build_prompt(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            State(),
            "This is getting frustrating",
            performances=PERFORMANCES,
        )

        self.assertIn("Respond only in English", prompt)

    def test_prompt_marks_interrupted_history_without_treating_partial_clause_as_heard(self) -> None:
        config = {
            "personas": {"friendly": "Warm and casual."},
            "memory": {"short_term_minutes": 10, "short_term_turns": 8},
        }
        state = State()
        append_conversation_turn(
            state,
            "Explain rainbows",
            "Light enters the droplet.",
            timestamp=time.time(),
            max_age_seconds=600.0,
            max_turns=8,
            status="interrupted",
            interrupted_clause="Then it bends and separates into colors.",
        )

        prompt = build_prompt(
            config,
            {"neutral": {"prompt": ""}},
            state,
            "Continue",
            performances=PERFORMANCES,
        )

        self.assertIn("User: Explain rainbows", prompt)
        self.assertIn("Vess (interrupted): Light enters the droplet.", prompt)
        self.assertIn(
            "Vess had started another clause but was interrupted; do not assume the user heard all of it.",
            prompt,
        )
        self.assertNotIn("Then it bends and separates into colors.", prompt)

    def test_prompt_omits_expired_history(self) -> None:
        config = {
            "personas": {"friendly": "Warm and casual."},
            "memory": {"short_term_minutes": 1, "short_term_turns": 8},
        }
        state = State()
        append_conversation_turn(
            state,
            "ancient question",
            "ancient answer",
            timestamp=1.0,
            max_age_seconds=10_000_000_000.0,
            max_turns=8,
        )

        prompt = build_prompt(
            config,
            {"neutral": {"prompt": ""}},
            state,
            "Hello",
            performances=PERFORMANCES,
        )

        self.assertNotIn("Recent conversation:", prompt)
        self.assertNotIn("ancient question", prompt)
        self.assertIn("Current request:\nHello", prompt)

    def test_stream_uses_local_generate_json_lines(self) -> None:
        requests = []

        def open_request(request, *, timeout):
            requests.append((request, timeout))
            return FakeResponse([b'{"response":"Hello"}\n', b'{"response":"."}\n'])

        client = OllamaClient(opener=open_request)
        chunks = list(client.stream("Prompt", {"llm": {"num_predict": 80}}))

        self.assertEqual(chunks, ["Hello", "."])
        self.assertTrue(requests[0][0].full_url.endswith("/api/generate"))
        self.assertEqual(json.loads(requests[0][0].data)["options"], {
            "num_ctx": 4096,
            "num_predict": 80,
        })

    def test_generated_text_is_not_memory_until_physical_delivery_receipts_arrive(self) -> None:
        state = State()
        voice = RecordingVoice()
        log = RecordingLog()
        worker = ConversationWorker(
            {
                "personas": {"friendly": "Warm."},
                "memory": {"short_term_minutes": 10, "short_term_turns": 8},
            },
            {"neutral": {}},
            state,
            log,
            FakeClient(),
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("Tell me something")
        worker.close()

        self.assertEqual(state.conversation_turns, [])
        generation_id, text = voice.generated[0]
        worker.handle_delivery(
            "clause_started",
            {"generation_id": generation_id, "text": text},
        )
        worker.handle_delivery(
            "clause_completed",
            {"generation_id": generation_id, "text": text},
        )
        worker.handle_delivery(
            "generation_playback_drained",
            {"generation_id": generation_id},
        )

        self.assertEqual(
            [(turn.user, turn.assistant) for turn in state.conversation_turns],
            [("Tell me something", "First, then second.")],
        )

    def test_conversation_streams_clean_clauses_remembers_turn_and_logs_valid_mood_change(self) -> None:
        state = State()
        voice = RecordingVoice()
        log = RecordingLog()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}, "annoyed": {"decay": 400}},
            state,
            log,
            FakeClient(),
            voice,
            performances=PERFORMANCES,
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("Tell me something")
        worker.close()

        self.assertEqual(voice.clauses, [("First, then second.", "thoughtful")])
        self.assertEqual(
            [(turn.user, turn.assistant) for turn in state.conversation_turns],
            [("Tell me something", "First, then second.")],
        )
        self.assertEqual(state.mood, "annoyed")
        self.assertGreater(state.mood_until, 0.0)
        self.assertFalse(state.thinking)
        self.assertEqual(
            log.events,
            [
                ("mood_changed", {"from": "neutral", "to": "annoyed"}),
                (
                    "conversation_turn",
                    {
                        "user": "Tell me something",
                        "assistant": "First, then second.",
                    },
                ),
            ],
        )
        self.assertNotIn("[[vess:", state.conversation_turns[0].assistant)
        events = state.debug_snapshot()["events"]
        self.assertEqual(
            [event["event"] for event in events],
            [
                "llm_started",
                "turn_plan_started",
                "turn_plan_completed",
                "mood_changed",
                "llm_first_clause",
                "llm_complete",
            ],
        )
        first_clause = next(event for event in events if event["event"] == "llm_first_clause")
        self.assertIn("latency_ms", first_clause)
        self.assertEqual(first_clause["performance"], "thoughtful")
        self.assertGreaterEqual(first_clause["latency_ms"], 0.0)

    def test_short_version_request_stops_after_first_complete_sentence(self) -> None:
        class VerboseClient(FakeClient):
            def stream(self, prompt, config):
                return [
                    "[[vess:neutral]] Blue light scatters more strongly in the atmosphere. "
                    "[[vess:neutral]] Red light scatters less. "
                    "[[vess:neutral]] That is why the sky looks blue."
                ]

        state = State()
        voice = RecordingVoice()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            RecordingLog(),
            VerboseClient(),
            voice,
            performances=PERFORMANCES,
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("Actually, stop. Give me the short version.")
        worker.close()

        self.assertEqual(
            voice.clauses,
            [("Blue light scatters more strongly in the atmosphere.", "neutral")],
        )
        self.assertEqual(
            [turn.assistant for turn in state.conversation_turns],
            ["Blue light scatters more strongly in the atmosphere."],
        )

    def test_short_reply_after_interruption_skips_turn_planning(self) -> None:
        class CountingClient(FakeClient):
            def __init__(self) -> None:
                self.plan_requests: list[str] = []

            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                self.plan_requests.append(transcript)
                return super().plan_turn(transcript, turns, mood_names, catalog, config)

        state = State()
        append_conversation_turn(
            state,
            "Explain why the sky looks blue.",
            "The sky looks blue because sunlight scatters",
            timestamp=time.time(),
            max_age_seconds=600.0,
            max_turns=8,
            status="interrupted",
            interrupted_clause="through the atmosphere.",
        )
        voice = RecordingVoice()
        client = CountingClient()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            RecordingLog(),
            client,
            voice,
            performances=PERFORMANCES,
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("stop, give me the short answer")
        worker.close()

        self.assertEqual(client.plan_requests, [])
        self.assertIn(
            "turn_plan_skipped",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_short_question_without_interruption_still_uses_turn_planning(self) -> None:
        class CountingClient(FakeClient):
            def __init__(self) -> None:
                self.plan_requests: list[str] = []

            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                self.plan_requests.append(transcript)
                return super().plan_turn(transcript, turns, mood_names, catalog, config)

        state = State()
        voice = RecordingVoice()
        client = CountingClient()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            RecordingLog(),
            client,
            voice,
            performances=PERFORMANCES,
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("Give me the short answer: why is the sky blue?")
        worker.close()

        self.assertEqual(
            client.plan_requests,
            ["Give me the short answer: why is the sky blue?"],
        )

    def test_clear_emotional_self_report_skips_turn_planning(self) -> None:
        class CountingClient(FakeClient):
            def __init__(self) -> None:
                self.plan_requests: list[str] = []
                self.prompt = ""

            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                self.plan_requests.append(transcript)
                return super().plan_turn(transcript, turns, mood_names, catalog, config)

            def stream(self, prompt: str, config: dict) -> list[str]:
                self.prompt = prompt
                return [
                    "[[vess:playful]] Glad to hear that! "
                    "[[vess:neutral]] I hope your day is as sunny as your smile."
                ]

        state = State()
        voice = RecordingVoice()
        client = CountingClient()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {
                "neutral": {},
                "happy": {"decay": 300},
                "sad": {"decay": 600},
                "annoyed": {"decay": 400},
                "curious": {"decay": 180},
            },
            state,
            RecordingLog(),
            client,
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("I'm doing great")
        worker.close()

        self.assertEqual(client.plan_requests, [])
        self.assertEqual(state.mood, "happy")
        self.assertIn("Mood: happy", client.prompt)
        self.assertIn("one grounded sentence", client.prompt)
        self.assertEqual(voice.clauses, [("Glad to hear that!", "playful")])
        skipped = next(
            event
            for event in state.debug_snapshot()["events"]
            if event["event"] == "turn_plan_skipped"
        )
        self.assertEqual(skipped["reason"], "clear_emotional_self_report")
        self.assertEqual(skipped["mood"], "happy")
        self.assertEqual(state.debug_snapshot()["values"]["turn_plan_ms"], 0.0)

    def test_negated_emotional_self_report_still_uses_turn_planning(self) -> None:
        class CountingClient(FakeClient):
            def __init__(self) -> None:
                self.plan_requests: list[str] = []

            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                self.plan_requests.append(transcript)
                return super().plan_turn(transcript, turns, mood_names, catalog, config)

        state = State()
        voice = RecordingVoice()
        client = CountingClient()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}, "happy": {}, "annoyed": {"decay": 400}},
            state,
            RecordingLog(),
            client,
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("I'm not doing great")
        worker.close()

        self.assertEqual(client.plan_requests, ["I'm not doing great"])

    def test_clear_social_turns_skip_planning_and_preserve_current_mood(self) -> None:
        class CountingClient(FakeClient):
            def __init__(self) -> None:
                self.plan_requests: list[str] = []

            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                self.plan_requests.append(transcript)
                return super().plan_turn(transcript, turns, mood_names, catalog, config)

        cases = (
            "hello",
            "thanks",
            "sounds good",
            "how are you feeling?",
        )
        for request in cases:
            with self.subTest(request=request):
                state = State()
                state.mood = "sad"
                voice = RecordingVoice()
                client = CountingClient()
                worker = ConversationWorker(
                    {"personas": {"friendly": "Warm."}},
                    {"neutral": {}, "sad": {"decay": 600}},
                    state,
                    RecordingLog(),
                    client,
                    voice,
                    performances=PERFORMANCES,
                )

                worker.start()
                worker.submit(request)
                worker.close()

                self.assertEqual(client.plan_requests, [])
                self.assertEqual(state.mood, "sad")
                skipped = next(
                    event
                    for event in state.debug_snapshot()["events"]
                    if event["event"] == "turn_plan_skipped"
                )
                self.assertEqual(skipped["reason"], "simple_social_turn")
                self.assertEqual(state.debug_snapshot()["values"]["turn_plan_ms"], 0.0)

    def test_exact_gratitude_uses_local_reflex_without_calling_the_model(self) -> None:
        class RejectingClient(FakeClient):
            def plan_turn(self, *args, **kwargs):
                self.fail("gratitude should not call the planner")

            def stream(self, *args, **kwargs):
                self.fail("gratitude should not call response generation")

            @staticmethod
            def fail(message: str) -> None:
                raise AssertionError(message)

        state = State(mood="happy")
        voice = RecordingVoice()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}, "happy": {"decay": 300}},
            state,
            RecordingLog(),
            RejectingClient(),
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("thank you")
        worker.close()

        self.assertEqual(state.mood, "happy")
        self.assertEqual(voice.clauses, [("You're welcome!", "neutral")])
        events = state.debug_snapshot()["events"]
        reflex = next(event for event in events if event["event"] == "social_reflex_answered")
        self.assertEqual(reflex["category"], "gratitude")
        self.assertIn("llm_complete", [event["event"] for event in events])

    def test_exact_confirmation_uses_short_local_reply_without_repeating_context(self) -> None:
        class RejectingClient(FakeClient):
            def plan_turn(self, *args, **kwargs):
                raise AssertionError("confirmation should not call the planner")

            def stream(self, *args, **kwargs):
                raise AssertionError("confirmation should not call response generation")

        state = State()
        voice = RecordingVoice()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            RecordingLog(),
            RejectingClient(),
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("exactly right")
        worker.close()

        self.assertEqual(voice.clauses, [("Good.", "neutral")])
        reflex = next(
            event
            for event in state.debug_snapshot()["events"]
            if event["event"] == "social_reflex_answered"
        )
        self.assertEqual(reflex["category"], "acknowledgement")

    def test_trailing_customer_service_filler_is_not_spoken(self) -> None:
        class FillerClient(FakeClient):
            def stream(self, prompt: str, config: dict) -> list[str]:
                return [
                    "[[vess:thoughtful]] The atmosphere scatters blue light. "
                    "[[vess:neutral]] Let me know if you need anything else."
                ]

        state = State()
        voice = RecordingVoice()
        worker = ConversationWorker(
            {},
            {"neutral": {}},
            state,
            RecordingLog(),
            FillerClient(),
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("Why is the sky blue?")
        worker.close()

        self.assertEqual(
            voice.clauses,
            [("The atmosphere scatters blue light.", "thoughtful")],
        )
        suppressed = next(
            event
            for event in state.debug_snapshot()["events"]
            if event["event"] == "stock_closer_suppressed"
        )
        self.assertEqual(
            suppressed["text"],
            "Let me know if you need anything else.",
        )

    def test_customer_service_phrase_is_kept_when_it_is_the_only_reply(self) -> None:
        class FillerOnlyClient(FakeClient):
            def stream(self, prompt: str, config: dict) -> list[str]:
                return ["Let me know if you need anything else."]

        state = State()
        voice = RecordingVoice()
        worker = ConversationWorker(
            {},
            {"neutral": {}},
            state,
            RecordingLog(),
            FillerOnlyClient(),
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("What should you say?")
        worker.close()

        self.assertEqual(
            voice.clauses,
            [("Let me know if you need anything else.", "neutral")],
        )
        self.assertNotIn(
            "stock_closer_suppressed",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_customer_service_phrase_is_kept_when_more_content_follows(self) -> None:
        class MiddleFillerClient(FakeClient):
            def stream(self, prompt: str, config: dict) -> list[str]:
                return [
                    "First answer. Let me know if you need anything else. "
                    "Here is one more detail."
                ]

        state = State()
        voice = RecordingVoice()
        worker = ConversationWorker(
            {},
            {"neutral": {}},
            state,
            RecordingLog(),
            MiddleFillerClient(),
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("Tell me two things.")
        worker.close()

        self.assertEqual(
            voice.clauses,
            [
                ("First answer.", "neutral"),
                ("Let me know if you need anything else.", "neutral"),
                ("Here is one more detail.", "neutral"),
            ],
        )
        self.assertNotIn(
            "stock_closer_suppressed",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_social_words_do_not_bypass_planning_for_other_intents(self) -> None:
        class CountingClient(FakeClient):
            def __init__(self) -> None:
                self.plan_requests: list[str] = []

            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                self.plan_requests.append(transcript)
                return super().plan_turn(transcript, turns, mood_names, catalog, config)

        cases = (
            "Who is Ada Lovelace?",
            "Thanks, search for Ada Lovelace.",
            "How are you, and what time is it?",
            "Sounds good, but make your eyes chartreuse.",
        )
        for request in cases:
            with self.subTest(request=request):
                state = State()
                voice = RecordingVoice()
                client = CountingClient()
                worker = ConversationWorker(
                    {"personas": {"friendly": "Warm."}},
                    {"neutral": {}, "annoyed": {"decay": 400}},
                    state,
                    RecordingLog(),
                    client,
                    voice,
                    performances=PERFORMANCES,
                )

                worker.start()
                worker.submit(request)
                worker.close()

                self.assertEqual(client.plan_requests, [request])
                self.assertNotIn(
                    "turn_plan_skipped",
                    [event["event"] for event in state.debug_snapshot()["events"]],
                )

    def test_social_gratitude_does_not_bypass_pending_tool_context(self) -> None:
        class CountingClient(FakeClient):
            def __init__(self) -> None:
                self.plan_requests: list[str] = []

            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                self.plan_requests.append(transcript)
                return super().plan_turn(transcript, turns, mood_names, catalog, config)

        config = {
            "personas": {"friendly": "Warm."},
            "commands": {"colors": {"blue": [10, 20, 30]}},
        }
        state = State()
        append_conversation_turn(
            state,
            "Make your eyes chartreuse.",
            "I didn't catch the setting clearly. Try saying the appearance and value again.",
            timestamp=time.time(),
            max_age_seconds=600.0,
            max_turns=8,
        )
        client = CountingClient()
        voice = RecordingVoice()
        worker = ConversationWorker(
            config,
            {"neutral": {}, "annoyed": {"decay": 400}},
            state,
            RecordingLog(),
            client,
            voice,
            performances=PERFORMANCES,
            command_registry=CommandRegistry(config, state),
        )

        worker.start()
        worker.submit("thanks")
        worker.close()

        self.assertEqual(client.plan_requests, ["thanks"])
        self.assertNotIn(
            "turn_plan_skipped",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_current_utterance_mood_reaches_prompt_and_voice_before_reply(self) -> None:
        state = State()

        class PromptRecordingClient(FakeClient):
            def __init__(self) -> None:
                self.prompt = ""

            def stream(self, prompt: str, config: dict) -> list[str]:
                self.prompt = prompt
                return super().stream(prompt, config)

        class MoodRecordingVoice(RecordingVoice):
            def __init__(self) -> None:
                super().__init__()
                self.moods: list[str] = []

            def enqueue(
                self,
                text: str,
                generation_id: int | None = None,
                performance: PerformanceCue | None = None,
            ) -> None:
                with state.locked():
                    self.moods.append(state.mood)
                super().enqueue(text, generation_id, performance)

        client = PromptRecordingClient()
        voice = MoodRecordingVoice()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}, "annoyed": {"decay": 400}},
            state,
            RecordingLog(),
            client,
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("That was frustrating")
        worker.close()

        self.assertIn("Mood: annoyed", client.prompt)
        self.assertEqual(voice.moods, ["annoyed"])

    def test_annoyed_barge_in_adds_one_sigh_to_the_first_clause(self) -> None:
        class TwoClauseClient(FakeClient):
            def stream(self, prompt: str, config: dict) -> list[str]:
                return [
                    "[[vess:thoughtful]] First annoyed sentence. "
                    "[[vess:thoughtful]] Second annoyed sentence."
                ]

        state = State()
        voice = RecordingVoice()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}, "annoyed": {"decay": 400}},
            state,
            RecordingLog(),
            TwoClauseClient(),
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit_with_timing(
            "Actually, stop and answer me.",
            {"barge_in_committed": True},
        )
        worker.close()

        self.assertEqual(state.mood, "annoyed")
        self.assertEqual(len(voice.cues), 2)
        self.assertEqual(voice.cues[0].event, "sigh")
        self.assertTrue(all(cue.event is None for cue in voice.cues[1:]))

    def test_planner_failure_streams_normal_fallback_response(self) -> None:
        class PlanningFailureClient(FakeClient):
            def __init__(self) -> None:
                self.stream_requests = 0

            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                raise TimeoutError("planner timed out")

            def stream(self, prompt, config):
                self.stream_requests += 1
                return super().stream(prompt, config)

        state = State()
        voice = RecordingVoice()
        client = PlanningFailureClient()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            RecordingLog(),
            client,
            voice,
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("Tell me something")
        worker.close()

        self.assertEqual(client.stream_requests, 1)
        self.assertEqual(
            voice.clauses,
            [("First, then second.", "thoughtful")],
        )
        with state.locked():
            self.assertFalse(state.thinking)
        names = [event["event"] for event in state.debug_snapshot()["events"]]
        self.assertIn("turn_plan_error", names)
        self.assertIn("turn_plan_fallback", names)
        self.assertNotIn(
            "command_executed",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_cjk_first_clause_is_never_sent_to_english_tts(self) -> None:
        class ChineseReplyClient(FakeClient):
            def stream(self, prompt, config):
                return ["我能理解这种感觉。"]

        state = State()
        voice = RecordingVoice()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            RecordingLog(),
            ChineseReplyClient(),
            voice,
            performances=PERFORMANCES,
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("This is getting frustrating")
        worker.close()

        self.assertEqual(voice.clauses, [("Sorry, that came out wrong.", "neutral")])
        self.assertEqual(
            [turn.assistant for turn in state.conversation_turns],
            ["Sorry, that came out wrong."],
        )
        self.assertIn(
            "non_english_clause_rejected",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_cjk_later_clause_is_dropped_after_valid_english_speech(self) -> None:
        class MixedReplyClient(FakeClient):
            def stream(self, prompt, config):
                return ["That's fantastic! Share the喜悦吧！"]

        state = State()
        voice = RecordingVoice()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}},
            state,
            RecordingLog(),
            MixedReplyClient(),
            voice,
            performances=PERFORMANCES,
        )
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("I just got amazing news")
        worker.close()

        self.assertEqual(voice.clauses, [("That's fantastic!", "neutral")])
        self.assertEqual(
            [turn.assistant for turn in state.conversation_turns],
            ["That's fantastic!"],
        )
        self.assertIn(
            "non_english_clause_rejected",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_planner_object_without_mood_keeps_current_mood(self) -> None:
        plan = _decode_turn_plan({"tool_intent": False}, {"neutral", "sad"}, "sad")

        self.assertEqual(plan, TurnPlan("sad", False, None))

    def test_planner_object_with_mood_overrides_current_mood(self) -> None:
        plan = _decode_turn_plan(
            {"mood": "sad", "tool_intent": False},
            {"neutral", "sad"},
            "neutral",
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
                "tool_call": {
                    "name": "set_color_hex",
                    "arguments": {"hex": "#40E0D0"},
                },
            },
            {"neutral"},
            "neutral",
        )

        self.assertEqual(plan.mood, "neutral")
        self.assertTrue(plan.tool_intent)
        self.assertEqual(plan.tool_call["name"], "set_color_hex")

    def test_planner_object_without_tool_intent_is_rejected(self) -> None:
        self.assertIsNone(
            _decode_turn_plan({"mood": "neutral"}, {"neutral"}, "neutral")
        )

    def test_planner_object_with_unknown_key_is_rejected(self) -> None:
        self.assertIsNone(
            _decode_turn_plan(
                {"tool_intent": False, "notes": "hello"},
                {"neutral"},
                "neutral",
            )
        )

    def test_planner_unrecognized_mood_is_rejected(self) -> None:
        self.assertIsNone(
            _decode_turn_plan(
                {"mood": "elated", "tool_intent": False},
                {"neutral"},
                "neutral",
            )
        )

    def test_planner_tolerates_a_current_mood_no_longer_configured(self) -> None:
        # A hand-edited moods.json can retire a mood that is still live in
        # State. Python supplied this value, so it is carried rather than
        # failing the turn; _apply_planned_mood ignores unknown names.
        plan = _decode_turn_plan({"tool_intent": False}, {"neutral"}, "retired_mood")

        self.assertEqual(plan, TurnPlan("retired_mood", False, None))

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

    def _run_turn_with_planner(self, planner, mood: str):
        class PlannerClient(FakeClient):
            def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
                return planner()

        state = State()
        with state.locked():
            state.mood = mood
        log = RecordingLog()
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}, "annoyed": {"decay": 400}},
            state,
            log,
            PlannerClient(),
            RecordingVoice(),
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("Explain how a bytecode interpreter dispatches")
        worker.close()
        return state, log

    def test_planner_timeout_leaves_mood_unchanged(self) -> None:
        def raising():
            raise TimeoutError("planner timed out")

        state, log = self._run_turn_with_planner(raising, "annoyed")

        self.assertEqual(state.mood, "annoyed")
        self.assertEqual([name for name, _ in log.events].count("mood_changed"), 0)

    def test_planner_rejection_leaves_mood_unchanged(self) -> None:
        state, log = self._run_turn_with_planner(lambda: None, "annoyed")

        self.assertEqual(state.mood, "annoyed")
        self.assertEqual([name for name, _ in log.events].count("mood_changed"), 0)

    def test_restated_unchanged_mood_emits_no_mood_changed_event(self) -> None:
        state, log = self._run_turn_with_planner(
            lambda: TurnPlan("annoyed", False, None), "annoyed"
        )

        self.assertEqual(state.mood, "annoyed")
        self.assertEqual([name for name, _ in log.events].count("mood_changed"), 0)

    def test_planner_receives_the_current_mood(self) -> None:
        seen: list[str] = []

        class MoodCapturingClient(FakeClient):
            def plan_turn(
                self, transcript, turns, mood_names, catalog, config, *, current_mood=""
            ) -> TurnPlan:
                seen.append(current_mood)
                return TurnPlan(current_mood, False, None)

        state = State()
        with state.locked():
            state.mood = "annoyed"
        worker = ConversationWorker(
            {"personas": {"friendly": "Warm."}},
            {"neutral": {}, "annoyed": {"decay": 400}},
            state,
            RecordingLog(),
            MoodCapturingClient(),
            RecordingVoice(),
            performances=PERFORMANCES,
        )

        worker.start()
        worker.submit("Explain how a bytecode interpreter dispatches")
        worker.close()

        self.assertEqual(seen, ["annoyed"])

    @staticmethod
    def _planner_client(response_text: str):
        """Return a client plus the payloads it sent, without a live Ollama."""
        payloads: list[dict] = []

        class PlannerBody:
            def read(self) -> bytes:
                return json.dumps({"response": response_text}).encode("utf-8")

            def close(self) -> None:
                pass

        def opener(request, timeout=None):
            payloads.append(json.loads(request.data.decode("utf-8")))
            return PlannerBody()

        return OllamaClient(opener=opener), payloads

    def test_planner_prompt_states_the_current_mood(self) -> None:
        client, payloads = self._planner_client('{"tool_intent": false}')

        client.plan_turn(
            "ordinary question",
            [],
            {"neutral", "annoyed"},
            {},
            {},
            current_mood="annoyed",
        )

        prompt = payloads[0]["prompt"]
        self.assertIn("The current mood is annoyed", prompt)
        # The worked example is what actually keeps a 7B emitting tool_intent
        # while leaving mood out; a measured run without it was rejected.
        self.assertIn('{"tool_intent": false}', prompt)

    def test_planner_payload_caps_output_tokens(self) -> None:
        client, payloads = self._planner_client('{"tool_intent": false}')

        client.plan_turn(
            "ordinary question",
            [],
            {"neutral"},
            {},
            {"llm": {"num_predict": 80}},
            current_mood="neutral",
        )

        self.assertLess(payloads[0]["options"]["num_predict"], 80)

    def test_planner_mood_absent_from_response_keeps_current_mood(self) -> None:
        client, _ = self._planner_client('{"tool_intent": false}')

        plan = client.plan_turn(
            "ordinary question",
            [],
            {"neutral", "annoyed"},
            {},
            {},
            current_mood="annoyed",
        )

        self.assertEqual(plan, TurnPlan("annoyed", False, None))

    def test_planner_requires_the_current_mood_to_be_supplied(self) -> None:
        client, _ = self._planner_client('{"tool_intent": false}')

        with self.assertRaises(TypeError):
            client.plan_turn("ordinary question", [], {"neutral"}, {}, {})


class FakeResponse:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __iter__(self):
        return iter(self._lines)

    def close(self) -> None:
        pass


class FakeClient:
    def stream(self, prompt: str, config: dict) -> list[str]:
        return ["[[vess:thoughtful]] First, then second."]

    def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs) -> TurnPlan:
        mood = "annoyed" if "annoyed" in mood_names else next(iter(mood_names))
        return TurnPlan(mood, False, None)


class RecordingVoice:
    def __init__(self) -> None:
        self.clauses: list[tuple[str, str]] = []
        self.cues: list[PerformanceCue] = []
        self.generated: list[tuple[int, str]] = []
        self.finished_generations: list[int] = []
        self.delivery_callback = None

    def begin_generation(self, generation_id: int) -> None:
        return None

    def enqueue(
        self,
        text: str,
        generation_id: int | None = None,
        performance: PerformanceCue | None = None,
    ) -> None:
        cue = performance or PerformanceCue()
        self.clauses.append((text, cue.expression))
        self.cues.append(cue)
        if generation_id is not None:
            self.generated.append((generation_id, text))
            if self.delivery_callback is not None:
                self.delivery_callback(
                    "clause_started",
                    {"generation_id": generation_id, "text": text},
                )
                self.delivery_callback(
                    "clause_completed",
                    {"generation_id": generation_id, "text": text},
                )

    def finish_generation(self, generation_id: int) -> None:
        self.finished_generations.append(generation_id)
        if self.delivery_callback is not None:
            self.delivery_callback(
                "generation_playback_drained",
                {"generation_id": generation_id},
            )

    def enqueue_acknowledgement(self, generation_id: int | None = None) -> None:
        self.clauses.append(("Yeah?", "neutral"))


class RecordingLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, object]]] = []

    def append(self, event_type: str, payload: dict[str, object]) -> None:
        self.events.append((event_type, payload))


if __name__ == "__main__":
    unittest.main()
