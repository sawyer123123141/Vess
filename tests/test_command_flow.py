"""Generation-safe tool routing through the existing conversation lifecycle."""

import threading
import time
import unittest

from brain.commands import CommandRegistry
from brain.llm import ConversationWorker, TurnPlan
from brain.memory import append_conversation_turn
from state import State


CONFIG = {
    "personas": {"friendly": "Warm."},
    "memory": {"short_term_minutes": 10, "short_term_turns": 8},
    "commands": {"colors": {"blue": [10, 20, 30], "red": [200, 40, 30]}},
}


class CommandFlowTests(unittest.TestCase):
    def test_ordinary_conversation_uses_one_no_tool_plan_then_streams(self) -> None:
        state = State()
        client = RecordingClient(plan=TurnPlan("neutral", False, None))
        voice = DeliveringVoice()
        worker = _worker(state, client, voice)
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("why is the sky blue?")
        worker.close()

        self.assertEqual([request[0] for request in client.plan_requests], ["why is the sky blue?"])
        self.assertEqual(client.stream_requests, 1)
        self.assertEqual([text for _, text in voice.clauses], ["Normal answer."])
        with state.locked():
            self.assertIsNone(state.color)

    def test_unresolved_appearance_request_cannot_fall_through_to_chat(self) -> None:
        state = State()
        client = RecordingClient(plan=TurnPlan("neutral", False, None))
        voice = DeliveringVoice()
        worker = _worker(state, client, voice)
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("I want your eye color to be chartreuse")
        worker.close()

        self.assertEqual(client.stream_requests, 0)
        self.assertEqual(
            [text for _, text in voice.clauses],
            [
                "I didn't catch the setting clearly. "
                "Try saying the appearance and value again."
            ],
        )
        with state.locked():
            self.assertIsNone(state.color)

    def test_explicit_command_bypasses_planner_and_uses_delivered_lifecycle(self) -> None:
        state = State()
        log = RecordingLog()
        client = RecordingClient(plan=TurnPlan("neutral", False, None))
        voice = DeliveringVoice()
        worker = _worker(state, client, voice, log=log)
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("turn blue")
        worker.close()

        with state.locked():
            self.assertEqual(state.color, (10, 20, 30))
        self.assertEqual(client.plan_requests, [])
        self.assertEqual(client.stream_requests, 0)
        self.assertEqual([text for _, text in voice.clauses], ["Blue."])
        self.assertEqual(
            [(turn.user, turn.assistant) for turn in state.conversation_turns],
            [("turn blue", "Blue.")],
        )
        self.assertIn(
            (
                "command_executed",
                {"name": "set_color", "arguments": {"name": "blue"}},
            ),
            log.events,
        )
        self.assertIn(
            "command_matched",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )

    def test_stop_talking_modifier_executes_command_without_speech(self) -> None:
        state = State()
        log = RecordingLog()
        client = RecordingClient(plan=TurnPlan("neutral", False, None))
        voice = DeliveringVoice()
        worker = _worker(state, client, voice, log=log)
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit(
            "Actually stop talking and make your eye color turquoise again."
        )
        worker.close()

        with state.locked():
            self.assertEqual(state.color, (64, 224, 208))
        self.assertEqual(client.plan_requests, [])
        self.assertEqual(client.stream_requests, 0)
        self.assertEqual(voice.clauses, [])
        self.assertEqual(voice.finished_generations, [1])
        self.assertIn(
            (
                "command_executed",
                {"name": "set_color_hex", "arguments": {"hex": "#40E0D0"}},
            ),
            log.events,
        )
        names = [event["event"] for event in state.debug_snapshot()["events"]]
        self.assertIn("silent_command_completed", names)
        self.assertNotIn("llm_first_clause", names)

    def test_relative_brightness_command_still_bypasses_planner(self) -> None:
        state = State()
        client = RecordingClient(plan=TurnPlan("neutral", False, None))
        voice = DeliveringVoice()
        worker = _worker(state, client, voice)
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("make it even brighter")
        worker.close()

        with state.locked():
            self.assertEqual(state.brightness, 0.85)
        self.assertEqual(client.plan_requests, [])
        self.assertEqual(client.stream_requests, 0)
        self.assertEqual([text for _, text in voice.clauses], ["Brighter."])

    def test_contextual_correction_executes_validated_tool_once(self) -> None:
        state = State()
        append_conversation_turn(
            state,
            "I want your iCloud to be torque always.",
            "Could you clarify what color you meant?",
            timestamp=time.time(),
            max_age_seconds=600.0,
            max_turns=8,
        )
        client = RecordingClient(
            plan=TurnPlan(
                "neutral",
                True,
                {
                    "name": "set_color_hex",
                    "arguments": {"hex": "#40E0D0"},
                },
            )
        )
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
        self.assertEqual(client.plan_requests, [])
        matched = next(
            event
            for event in state.debug_snapshot()["events"]
            if event["event"] == "command_matched"
        )
        self.assertTrue(matched["contextual"])
        self.assertEqual(
            [
                event
                for event in log.events
                if event[0] == "command_executed"
            ],
            [
                (
                    "command_executed",
                    {
                        "name": "set_color_hex",
                        "arguments": {"hex": "#40E0D0"},
                    },
                )
            ],
        )

    def test_planned_unknown_command_reports_failure_without_chat(self) -> None:
        state = State()
        client = RecordingClient(
            plan=TurnPlan(
                "neutral",
                True,
                {"name": "open_app", "arguments": {"name": "browser"}},
            )
        )
        voice = DeliveringVoice()
        worker = _worker(state, client, voice)
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("open the browser")
        worker.close()

        self.assertEqual(client.stream_requests, 0)
        self.assertEqual(
            [text for _, text in voice.clauses],
            ["I didn't catch the setting clearly. Try saying the appearance and value again."],
        )
        with state.locked():
            self.assertIsNone(state.color)
        names = [event["event"] for event in state.debug_snapshot()["events"]]
        self.assertIn("command_selection_rejected", names)
        self.assertIn("command_not_executed", names)
        self.assertNotIn("command_executed", names)

    def test_planner_error_falls_back_to_normal_chat(self) -> None:
        state = State()
        client = RecordingClient(plan_error=TimeoutError("planner unavailable"))
        voice = DeliveringVoice()
        worker = _worker(state, client, voice)
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("tell me something")
        worker.close()

        self.assertEqual(client.stream_requests, 1)
        self.assertEqual(
            [text for _, text in voice.clauses],
            ["Normal answer."],
        )
        names = [event["event"] for event in state.debug_snapshot()["events"]]
        self.assertIn("turn_plan_error", names)
        self.assertIn("turn_plan_fallback", names)
        self.assertNotIn("command_executed", names)
        with state.locked():
            self.assertFalse(state.thinking)

    def test_planner_error_does_not_turn_appearance_action_into_chat(self) -> None:
        state = State()
        client = RecordingClient(plan_error=TimeoutError("planner unavailable"))
        voice = DeliveringVoice()
        worker = _worker(state, client, voice)
        voice.delivery_callback = worker.handle_delivery

        worker.start()
        worker.submit("I want your eye color to be chartreuse")
        worker.close()

        self.assertEqual(client.stream_requests, 0)
        self.assertEqual(
            [text for _, text in voice.clauses],
            [
                "I didn't catch the setting clearly. "
                "Try saying the appearance and value again."
            ],
        )
        names = [event["event"] for event in state.debug_snapshot()["events"]]
        self.assertIn("turn_plan_error", names)
        self.assertIn("command_not_executed", names)
        self.assertNotIn("turn_plan_fallback", names)
    def test_superseded_plan_never_executes_stale_command(self) -> None:
        state = State()
        client = BlockingPlannerClient()
        voice = DeliveringVoice()
        log = RecordingLog()
        worker = _worker(state, client, voice, log=log)
        voice.delivery_callback = worker.handle_delivery
        worker.start()

        worker.submit("I said turquoise.")
        self.assertTrue(client.plan_started.wait(timeout=0.5))
        worker.submit("what time is it?")
        client.release_plan.set()
        worker.close()

        with state.locked():
            self.assertIsNone(state.color)
        self.assertEqual([text for _, text in voice.clauses], ["Fresh answer."])
        self.assertEqual(client.stream_requests, 1)
        self.assertNotIn(
            "command_executed",
            [event_type for event_type, _ in log.events],
        )
        self.assertIn(
            "stale_response_cancelled",
            [event["event"] for event in state.debug_snapshot()["events"]],
        )


def _worker(state, client, voice, *, log=None):
    return ConversationWorker(
        CONFIG,
        {"neutral": {}, "annoyed": {"decay": 400}},
        state,
        log or RecordingLog(),
        client,
        voice,
        command_registry=CommandRegistry(CONFIG, state),
    )


class RecordingClient:
    def __init__(self, *, plan=None, plan_error=None) -> None:
        self.plan = plan
        self.plan_error = plan_error
        self.plan_requests = []
        self.stream_requests = 0

    def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
        self.plan_requests.append(
            (transcript, list(turns), set(mood_names), dict(catalog))
        )
        if self.plan_error is not None:
            raise self.plan_error
        return self.plan

    def stream(self, prompt, config):
        self.stream_requests += 1
        yield "Normal answer."


class BlockingPlannerClient:
    def __init__(self) -> None:
        self.plan_started = threading.Event()
        self.release_plan = threading.Event()
        self.stream_requests = 0

    def plan_turn(self, transcript, turns, mood_names, catalog, config, **kwargs):
        if transcript == "I said turquoise.":
            self.plan_started.set()
            self.release_plan.wait(timeout=1.0)
            return TurnPlan(
                "neutral",
                True,
                {
                    "name": "set_color_hex",
                    "arguments": {"hex": "#40E0D0"},
                },
            )
        return TurnPlan("neutral", False, None)

    def stream(self, prompt, config):
        self.stream_requests += 1
        yield "Fresh answer."


class DeliveringVoice:
    def __init__(self) -> None:
        self.clauses = []
        self.finished_generations = []
        self.delivery_callback = None

    def begin_generation(self, generation_id: int) -> None:
        pass

    def enqueue(self, text: str, generation_id: int | None = None, **kwargs) -> None:
        assert generation_id is not None
        self.clauses.append((generation_id, text))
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
        pass


class RecordingLog:
    def __init__(self) -> None:
        self.events = []

    def append(self, event_type: str, payload: dict[str, object]) -> None:
        self.events.append((event_type, payload))


if __name__ == "__main__":
    unittest.main()
