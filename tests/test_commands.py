"""Closed command registry safety and execution contract."""

import unittest

from brain.commands import CommandCall, CommandRegistry
from state import ConversationTurn, State


class CommandRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = State()
        self.registry = CommandRegistry(
            {
                "commands": {
                    "colors": {
                        "blue": [10, 20, 30],
                        "red": [200, 40, 30],
                        "orange": [255, 170, 80],
                    }
                }
            },
            self.state,
        )

    def test_catalog_exposes_only_executable_appearance_commands(self) -> None:
        self.assertEqual(
            self.registry.catalog(),
            {
                "set_color": {
                    "arguments": {
                        "name": {
                            "type": "string",
                            "values": ["blue", "red", "orange"],
                        }
                    }
                },
                "reset_color": {"arguments": {}},
                "set_color_hex": {
                    "arguments": {
                        "hex": {
                            "type": "string",
                            "pattern": "^#[0-9A-Fa-f]{6}$",
                        }
                    }
                },
                "adjust_brightness": {
                    "arguments": {
                        "direction": {
                            "type": "string",
                            "values": ["up", "down"],
                        }
                    }
                },
                "set_pupil_size": {
                    "arguments": {
                        "size": {
                            "type": "string",
                            "values": ["small", "normal", "large"],
                        }
                    }
                },
            },
        )

    def test_explicit_appearance_commands_are_matched_without_a_model(self) -> None:
        cases = {
            "change your eye color to red": CommandCall(
                "set_color", {"name": "red"}
            ),
            "I want orange eyes, not turquoise": CommandCall(
                "set_color", {"name": "orange"}
            ),
            "reset your eye color": CommandCall("reset_color", {}),
            "set your eye color to hex FF00AA": CommandCall(
                "set_color_hex", {"hex": "#FF00AA"}
            ),
            "Get your eye color to hexFF00AA": CommandCall(
                "set_color_hex", {"hex": "#FF00AA"}
            ),
            "make it even brighter": CommandCall(
                "adjust_brightness", {"direction": "up"}
            ),
            "make your eyes dimmer": CommandCall(
                "adjust_brightness", {"direction": "down"}
            ),
            "make your pupils bigger": CommandCall(
                "set_pupil_size", {"size": "large"}
            ),
            "make your pupils smaller": CommandCall(
                "set_pupil_size", {"size": "small"}
            ),
            "set pupil size to normal": CommandCall(
                "set_pupil_size", {"size": "normal"}
            ),
        }
        for utterance, expected in cases.items():
            with self.subTest(utterance=utterance):
                self.assertEqual(self.registry.match_explicit(utterance), expected)

        for utterance in (
            "red is my favorite color",
            "why are your pupils bigger?",
            "the room looks brighter",
        ):
            with self.subTest(utterance=utterance):
                self.assertIsNone(self.registry.match_explicit(utterance))

    def test_common_unconfigured_colors_are_resolved_locally(self) -> None:
        self.assertEqual(
            self.registry.match_explicit(
                "I want your eye color to be turquoise"
            ),
            CommandCall("set_color_hex", {"hex": "#40E0D0"}),
        )
        self.assertEqual(
            self.registry.match_explicit("make your eyes neon pink"),
            CommandCall("set_color_hex", {"hex": "#FF69B4"}),
        )

    def test_short_color_corrections_require_recent_appearance_context(self) -> None:
        turns = [
            ConversationTurn(
                1.0,
                "I want your eye color to be turquoise.",
                "Turquoise sounds nice.",
            )
        ]

        self.assertEqual(
            self.registry.match_contextual("No orange.", turns),
            CommandCall("set_color", {"name": "orange"}),
        )
        self.assertEqual(
            self.registry.match_contextual(
                "I said eye color, I want your eye color to be turquoise.",
                turns,
            ),
            CommandCall("set_color_hex", {"hex": "#40E0D0"}),
        )
        self.assertEqual(
            self.registry.match_contextual("No, Orin.", turns),
            CommandCall("set_color", {"name": "orange"}),
        )
        self.assertIsNone(self.registry.match_contextual("No, Orin.", []))
        self.assertIsNone(
            self.registry.match_contextual(
                "No, Orin.",
                [ConversationTurn(1.0, "Tell me a joke.", "Okay.")],
            )
        )

    def test_unresolved_appearance_actions_are_identified_without_catching_chat(self) -> None:
        turns = [
            ConversationTurn(
                1.0,
                "Set your eye color.",
                "I didn't catch the setting clearly.",
            )
        ]

        self.assertTrue(
            self.registry.is_unresolved_appearance_request(
                "I want your eye color to be chartreuse", []
            )
        )
        self.assertTrue(
            self.registry.is_unresolved_appearance_request("color", turns)
        )
        self.assertTrue(
            self.registry.is_unresolved_appearance_request("Make your.", turns)
        )
        self.assertFalse(
            self.registry.is_unresolved_appearance_request("make me laugh", [])
        )
        self.assertFalse(
            self.registry.is_unresolved_appearance_request(
                "orange is my favorite color", []
            )
        )

    def test_color_in_ordinary_chat_does_not_create_appearance_context(self) -> None:
        turns = [
            ConversationTurn(
                1.0,
                "Explain why the sky looks blue during the day in two sentences.",
                "Short wavelengths scatter more strongly in the atmosphere.",
                status="interrupted",
                interrupted_clause="The sky appears blue because...",
            )
        ]

        correction = "I said stop, give me the short version"

        self.assertIsNone(self.registry.match_contextual(correction, turns))
        self.assertFalse(
            self.registry.is_unresolved_appearance_request(correction, turns)
        )

    def test_validate_accepts_only_exact_allowlisted_call_shape(self) -> None:
        self.assertEqual(
            self.registry.validate(
                {"name": "set_color", "arguments": {"name": "blue"}}
            ),
            CommandCall("set_color", {"name": "blue"}),
        )

        rejected = (
            {"name": "open_app", "arguments": {"name": "browser"}},
            {"name": "set_color", "arguments": {"name": "green"}},
            {"name": "set_color", "arguments": {"name": [10, 20, 30]}},
            {"name": "set_color", "arguments": {"name": "blue", "extra": "x"}},
            {"name": "set_color", "arguments": "blue"},
            {"name": "set_color", "arguments": {"name": "blue"}, "extra": True},
            {"name": "adjust_brightness", "arguments": {"direction": "sideways"}},
            {"name": "set_pupil_size", "arguments": {"size": "huge"}},
            {"name": "set_color_hex", "arguments": {"hex": "not-a-color"}},
            ["set_color", "blue"],
            None,
        )
        for payload in rejected:
            with self.subTest(payload=payload):
                self.assertIsNone(self.registry.validate(payload))

    def test_execute_maps_validated_color_name_to_human_authored_rgb(self) -> None:
        result = self.registry.execute(CommandCall("set_color", {"name": "blue"}))

        with self.state.locked():
            self.assertEqual(self.state.color, (10, 20, 30))
        self.assertEqual(result.spoken_response, "Blue.")
        self.assertEqual(
            result.event_payload,
            {"name": "set_color", "arguments": {"name": "blue"}},
        )

    def test_validate_and_execute_accepts_only_six_digit_hex_colors(self) -> None:
        self.assertEqual(
            self.registry.validate(
                {"name": "set_color_hex", "arguments": {"hex": "#ff00aa"}}
            ),
            CommandCall("set_color_hex", {"hex": "#FF00AA"}),
        )
        for value in ("FF00AA", "#F0A", "#GG00AA", "#FF00AA00", 123456):
            with self.subTest(value=value):
                self.assertIsNone(
                    self.registry.validate(
                        {"name": "set_color_hex", "arguments": {"hex": value}}
                    )
                )

        result = self.registry.execute(
            CommandCall("set_color_hex", {"hex": "#12ABEF"})
        )

        with self.state.locked():
            self.assertEqual(self.state.color, (0x12, 0xAB, 0xEF))
        self.assertEqual(result.spoken_response, "Hex 12ABEF.")

    def test_execute_updates_brightness_and_pupil_size_with_bounded_values(self) -> None:
        self.registry.execute(CommandCall("adjust_brightness", {"direction": "up"}))
        self.registry.execute(CommandCall("adjust_brightness", {"direction": "up"}))
        self.registry.execute(CommandCall("adjust_brightness", {"direction": "up"}))
        self.registry.execute(CommandCall("set_pupil_size", {"size": "large"}))

        with self.state.locked():
            self.assertEqual(self.state.brightness, 1.0)
            self.assertEqual(self.state.pupil_scale, 1.35)
        values = self.state.debug_snapshot()["values"]
        self.assertEqual(values["brightness"], 1.0)
        self.assertEqual(values["pupil_scale"], 1.35)

    def test_execute_rejects_unvalidated_calls_instead_of_trusting_callers(self) -> None:
        with self.assertRaises(ValueError):
            self.registry.execute(CommandCall("set_color", {"name": "green"}))
        with self.assertRaises(ValueError):
            self.registry.execute(CommandCall("open_app", {"name": "browser"}))

        with self.state.locked():
            self.assertIsNone(self.state.color)

    def test_bad_palette_fails_at_construction_instead_of_exposing_bad_rgb(self) -> None:
        for value in ([1, 2], [0, 0, 999], [0, "1", 2], "#0000ff"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    CommandRegistry(
                        {"commands": {"colors": {"blue": value}}},
                        State(),
                    )


if __name__ == "__main__":
    unittest.main()
