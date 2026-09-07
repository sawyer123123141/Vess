"""Validated mood and sentence-level vocal sampling profiles."""

import math
import unittest
from dataclasses import FrozenInstanceError

from performance import PerformanceCue, load_performance_definitions
from voice_style import NEUTRAL_VOCAL_STYLE, VocalStyle, VoiceStyleResolver


MOODS = {
    "neutral": {"voice": {}},
    "sad": {
        "voice": {
            "temperature": 0.60,
            "top_p": 0.85,
            "top_k": 450,
            "repetition_penalty": 1.25,
        }
    },
}


class VoiceStyleResolverTests(unittest.TestCase):
    def test_neutral_missing_fields_match_turbo_defaults(self) -> None:
        resolver = VoiceStyleResolver(
            MOODS,
            load_performance_definitions({"neutral": {}}),
        )
        self.assertEqual(
            resolver.resolve("neutral", PerformanceCue()),
            NEUTRAL_VOCAL_STYLE,
        )

    def test_performance_deltas_are_scaled_over_mood_base(self) -> None:
        performances = load_performance_definitions({
            "neutral": {},
            "sympathetic": {
                "intensity": 0.5,
                "voice": {
                    "temperature_delta": -0.16,
                    "top_p_delta": -0.08,
                    "top_k_delta": -450,
                    "repetition_penalty_delta": 0.04,
                },
            },
        })
        resolver = VoiceStyleResolver(MOODS, performances)
        self.assertEqual(
            resolver.resolve("sad", PerformanceCue("sympathetic", 0.5)),
            VocalStyle(0.52, 0.81, 225, 1.27),
        )

    def test_standard_chatterbox_controls_use_mood_specific_bases_and_bounded_delivery(self) -> None:
        moods = {
            "neutral": {"voice": {}},
            "happy": {"voice": {"exaggeration": 0.7, "cfg_weight": 0.3}},
            "sad": {"voice": {"exaggeration": 0.5, "cfg_weight": 0.5}},
            "annoyed": {
                "voice": {
                    "exaggeration": 0.75,
                    "cfg_weight": 0.3,
                    "reference_audio": "assets/voice/vess-annoyed-reference.wav",
                    "interruption_prelude_audio": "assets/voice/vess-annoyed-sigh.wav",
                }
            },
        }
        performances = load_performance_definitions({
            "neutral": {},
            "playful": {
                "voice": {
                    "exaggeration_delta": 0.15,
                    "cfg_weight_delta": -0.1,
                }
            },
            "sympathetic": {
                "voice": {
                    "exaggeration_delta": 0.0,
                    "cfg_weight_delta": 0.0,
                }
            },
        })
        resolver = VoiceStyleResolver(moods, performances)

        happy = resolver.resolve("happy", PerformanceCue("playful", 0.5))
        sad = resolver.resolve("sad", PerformanceCue("sympathetic", 1.0))
        annoyed = resolver.resolve("annoyed", PerformanceCue("thoughtful", 0.55, "sigh"))

        self.assertEqual(happy.exaggeration, 0.775)
        self.assertEqual(happy.cfg_weight, 0.25)
        self.assertEqual(
            happy.chatterbox_generate_kwargs(),
            {"exaggeration": 0.775, "cfg_weight": 0.25},
        )
        self.assertEqual(sad.exaggeration, 0.5)
        self.assertEqual(sad.cfg_weight, 0.5)
        self.assertEqual(annoyed.reference_audio, "assets/voice/vess-annoyed-reference.wav")
        self.assertEqual(
            annoyed.prelude_audio,
            "assets/voice/vess-annoyed-sigh.wav",
        )

    def test_standard_chatterbox_controls_reject_invalid_values_and_cap_theatricality(self) -> None:
        moods = {
            "neutral": {
                "voice": {
                    "exaggeration": True,
                    "cfg_weight": math.nan,
                }
            },
            "happy": {
                "voice": {
                    "exaggeration": 3.0,
                    "cfg_weight": -2.0,
                }
            },
        }
        resolver = VoiceStyleResolver(moods, {})

        self.assertEqual(resolver.resolve("neutral", PerformanceCue()).exaggeration, 0.5)
        self.assertEqual(resolver.resolve("neutral", PerformanceCue()).cfg_weight, 0.5)
        self.assertEqual(resolver.resolve("happy", PerformanceCue()).exaggeration, 0.85)
        self.assertEqual(resolver.resolve("happy", PerformanceCue()).cfg_weight, 0.2)

    def test_invalid_fields_use_defaults_before_extremes_are_clamped(self) -> None:
        moods = {
            "neutral": {
                "voice": {
                    "temperature": math.nan,
                    "top_p": 5,
                    "top_k": -20,
                    "repetition_penalty": math.inf,
                }
            }
        }
        resolver = VoiceStyleResolver(
            moods,
            load_performance_definitions({"neutral": {}}),
        )
        self.assertEqual(
            resolver.resolve("neutral", PerformanceCue()),
            VocalStyle(0.8, 1.0, 100, 1.2),
        )

    def test_boolean_values_are_not_accepted_as_numbers(self) -> None:
        resolver = VoiceStyleResolver(
            {"neutral": {"voice": {"temperature": True, "top_k": False}}},
            load_performance_definitions({"neutral": {}}),
        )
        self.assertEqual(
            resolver.resolve("neutral", PerformanceCue()),
            NEUTRAL_VOCAL_STYLE,
        )

    def test_unknown_mood_uses_neutral_base_and_keeps_valid_performance(self) -> None:
        performances = load_performance_definitions({
            "neutral": {},
            "curious": {
                "intensity": 0.5,
                "voice": {"temperature_delta": 0.1},
            },
        })
        resolver = VoiceStyleResolver(MOODS, performances)
        self.assertEqual(
            resolver.resolve(
                "missing",
                PerformanceCue("curious", 0.5),
            ).temperature,
            0.85,
        )

    def test_malformed_mapping_still_has_a_neutral_profile(self) -> None:
        resolver = VoiceStyleResolver({}, {})
        self.assertEqual(
            resolver.resolve("missing", PerformanceCue()),
            NEUTRAL_VOCAL_STYLE,
        )

    def test_resolved_style_is_immutable(self) -> None:
        style = VoiceStyleResolver(MOODS, {}).resolve("sad", PerformanceCue())
        with self.assertRaises(FrozenInstanceError):
            style.temperature = 0.9  # type: ignore[misc]

    def test_only_expression_allowed_event_becomes_a_turbo_tag(self) -> None:
        performances = load_performance_definitions({
            "neutral": {},
            "amused": {"voice": {"events": ["chuckle"]}},
        })
        resolver = VoiceStyleResolver(MOODS, performances)

        self.assertEqual(
            resolver.resolve(
                "neutral",
                PerformanceCue("amused", 0.5, "chuckle"),
            ).event_tag,
            "[chuckle]",
        )
        self.assertIsNone(
            resolver.resolve(
                "neutral",
                PerformanceCue("amused", 0.5, "laugh"),
            ).event_tag
        )


if __name__ == "__main__":
    unittest.main()
