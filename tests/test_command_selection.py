"""Strict local-model turn planning contract."""

import json
import unittest

from brain.llm import OllamaClient, TurnPlan
from state import ConversationTurn


CONFIG = {"llm": {"model": "qwen2.5:7b", "keep_alive": -1}}
CATALOG = {
    "set_color": {
        "arguments": {
            "name": {"type": "string", "values": ["blue", "red", "orange"]}
        }
    },
    "set_color_hex": {
        "arguments": {
            "hex": {"type": "string", "pattern": "^#[0-9A-Fa-f]{6}$"}
        }
    },
}


class TurnPlanningTests(unittest.TestCase):
    def test_planner_includes_history_and_returns_contextual_tool(self) -> None:
        client, requests = recording_client(
            {
                "mood": "neutral",
                "tool_intent": True,
                "tool_call": {
                    "name": "set_color_hex",
                    "arguments": {"hex": "#40E0D0"},
                },
            }
        )
        turns = [
            ConversationTurn(
                1.0,
                "I want your iCloud to be torque always.",
                "Could you clarify what color you meant?",
            )
        ]

        result = client.plan_turn(
            "I said turquoise.",
            turns,
            {"neutral", "annoyed"},
            CATALOG,
            CONFIG,
            current_mood="neutral",
        )

        self.assertEqual(
            result,
            TurnPlan(
                "neutral",
                True,
                {
                    "name": "set_color_hex",
                    "arguments": {"hex": "#40E0D0"},
                },
            ),
        )
        payload = json.loads(requests[0][0].data)
        prompt = payload["prompt"]
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["format"], "json")
        self.assertEqual(payload["options"]["temperature"], 0.0)
        self.assertEqual(payload["options"]["seed"], 0)
        self.assertIn("answer supplies the missing argument", prompt)
        self.assertIn("speech recognition", prompt.lower())
        self.assertIn("No, Orin", prompt)
        self.assertIn(json.dumps(CATALOG, sort_keys=True), prompt)
        self.assertIn("User: I want your iCloud to be torque always.", prompt)
        self.assertIn("Vess: Could you clarify what color you meant?", prompt)
        self.assertIn("Current request:\nI said turquoise.", prompt)
        self.assertNotIn("open_app", prompt)
        self.assertEqual(requests[0][1], 5.0)

    def test_planner_marks_interrupted_history_without_inventing_delivery(self) -> None:
        client, requests = recording_client(
            {"mood": "neutral", "tool_intent": False, "tool_call": None}
        )
        turns = [
            ConversationTurn(
                1.0,
                "Make your eyes blue",
                "I can do",
                status="interrupted",
                interrupted_clause="I can do that.",
            )
        ]

        client.plan_turn("Actually, red.", turns, {"neutral"}, CATALOG, CONFIG, current_mood="neutral")

        prompt = json.loads(requests[0][0].data)["prompt"]
        self.assertIn("Vess (interrupted): I can do", prompt)
        self.assertIn("do not assume the user heard all of it", prompt)
        self.assertNotIn("I can do that.", prompt)

    def test_planner_accepts_valid_no_tool_plan(self) -> None:
        client, _ = recording_client(
            {"mood": "annoyed", "tool_intent": False, "tool_call": None}
        )

        self.assertEqual(
            client.plan_turn(
                "That was frustrating",
                [],
                {"neutral", "annoyed"},
                {},
                CONFIG,
                current_mood="neutral",
            ),
            TurnPlan("annoyed", False, None),
        )

    def test_planner_rejects_inconsistent_or_unknown_shapes(self) -> None:
        invalid = [
            {"mood": "neutral", "tool_intent": False, "tool_call": {}},
            {"mood": "neutral", "tool_intent": True, "tool_call": None},
            {"mood": "unknown", "tool_intent": False, "tool_call": None},
            {"mood": "neutral", "tool_intent": 1, "tool_call": None},
            {
                "mood": "neutral",
                "tool_intent": False,
                "tool_call": None,
                "extra": 1,
            },
            {
                "mood": "neutral",
                "tool_intent": True,
                "tool_call": {"name": "set_color"},
            },
        ]
        for response in invalid:
            with self.subTest(response=response):
                client, _ = recording_client(response)
                self.assertIsNone(
                    client.plan_turn("hello", [], {"neutral"}, CATALOG, CONFIG, current_mood="neutral")
                )

    def test_planner_malformed_json_fails_closed(self) -> None:
        client = OllamaClient(
            opener=lambda request, *, timeout: ReadResponse(
                {"response": "not json"}
            )
        )

        self.assertIsNone(
            client.plan_turn("hello", [], {"neutral"}, CATALOG, CONFIG, current_mood="neutral")
        )

    def test_planner_does_not_validate_command_authority(self) -> None:
        plan = {
            "mood": "neutral",
            "tool_intent": True,
            "tool_call": {
                "name": "imaginary_command",
                "arguments": {"path": "anything"},
            },
        }
        client, _ = recording_client(plan)

        self.assertEqual(
            client.plan_turn("do it", [], {"neutral"}, CATALOG, CONFIG, current_mood="neutral"),
            TurnPlan(
                "neutral",
                True,
                {
                    "name": "imaginary_command",
                    "arguments": {"path": "anything"},
                },
            ),
        )


def recording_client(response_body: object):
    requests = []

    def opener(request, *, timeout):
        requests.append((request, timeout))
        return ReadResponse({"response": json.dumps(response_body)})

    return OllamaClient(opener=opener), requests


class ReadResponse:
    def __init__(self, body: dict[str, object]) -> None:
        self._body = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        pass


if __name__ == "__main__":
    unittest.main()
