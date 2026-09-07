"""Closed command definitions, validation, and execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


_CONTROL_VERBS = {"change", "get", "make", "reset", "set", "turn"}
_POLITE_AUXILIARIES = {"can", "could", "will", "would"}
_DESCRIPTIVE_COLOR_WORDS = {
    "cyan", "gold", "golden", "lavender", "lime", "magenta", "navy",
    "pink", "teal", "turquoise", "violet", "yellow",
}
_PUPIL_SCALES = {"small": 0.65, "normal": 1.0, "large": 1.35}
_BRIGHTNESS_STEP = 0.15
_BRIGHTNESS_MIN = 0.25
_BRIGHTNESS_MAX = 1.0


@dataclass(frozen=True)
class CommandCall:
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class CommandResult:
    spoken_response: str
    event_payload: dict[str, object]


class CommandRegistry:
    """Expose only human-declared actions and reject everything else."""

    def __init__(self, config: dict[str, Any], state: Any) -> None:
        colors = config.get("commands", {}).get("colors", {})
        if not isinstance(colors, dict) or not colors:
            raise ValueError("commands.colors must be a non-empty object")

        palette: dict[str, tuple[int, int, int]] = {}
        for raw_name, raw_color in colors.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("command color names must be non-empty strings")
            name = raw_name.strip().lower()
            if name != raw_name or not name.replace("_", "").isalnum():
                raise ValueError("command color names must be normalized identifiers")
            if (
                not isinstance(raw_color, list)
                or len(raw_color) != 3
                or any(type(channel) is not int for channel in raw_color)
                or any(channel < 0 or channel > 255 for channel in raw_color)
            ):
                raise ValueError(f"invalid RGB value for command color {name!r}")
            palette[name] = tuple(raw_color)

        self._colors = palette
        self._state = state

    def catalog(self) -> dict[str, object]:
        """Return the JSON-safe commands the model is actually allowed to select."""
        return {
            "set_color": {
                "arguments": {
                    "name": {
                        "type": "string",
                        "values": list(self._colors),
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
                        "values": list(_PUPIL_SCALES),
                    }
                }
            },
        }

    def match_explicit(self, text: str) -> CommandCall | None:
        """Resolve an unambiguous appearance instruction without an LLM call."""
        tokens = _tokens(text)
        verb_index = _command_verb_index(tokens)
        if verb_index is None:
            return None
        verb = tokens[verb_index]
        tail = tokens[verb_index + 1 :]

        for token in tail:
            joined_hex = token.startswith("hex") and len(token) > 3
            digits = token[3:] if joined_hex else token
            if "hex" not in tail and not joined_hex and f"#{digits}" not in text.lower():
                continue
            hex_color = _canonical_hex(f"#{digits}")
            if hex_color is not None:
                return CommandCall("set_color_hex", {"hex": hex_color})

        colors = [name for name in self._colors if name in tail]
        if len(colors) == 1:
            return CommandCall("set_color", {"name": colors[0]})

        appearance_words = {"color", "colour", "eye", "eyes"}
        if verb == "reset" and appearance_words.intersection(tail):
            return CommandCall("reset_color", {})

        if "brighter" in tail or (
            "brightness" in tail and ("up" in tail or "bright" in tail)
        ):
            return CommandCall("adjust_brightness", {"direction": "up"})
        if "dimmer" in tail or (
            "brightness" in tail and ("down" in tail or "dim" in tail)
        ):
            return CommandCall("adjust_brightness", {"direction": "down"})

        if {"pupil", "pupils"}.intersection(tail):
            if {"small", "smaller"}.intersection(tail):
                return CommandCall("set_pupil_size", {"size": "small"})
            if {"large", "larger", "big", "bigger"}.intersection(tail):
                return CommandCall("set_pupil_size", {"size": "large"})
            if {"normal", "default", "reset"}.intersection(tail):
                return CommandCall("set_pupil_size", {"size": "normal"})
        return None

    def is_candidate(self, text: str) -> bool:
        """Cheaply reject ordinary conversation before any command-model call."""
        if self.match_explicit(text) is not None:
            return True
        tokens = _tokens(text)
        verb_index = _command_verb_index(tokens)
        if verb_index is None:
            return False
        tail = tokens[verb_index + 1 :]
        if any(token in self._colors for token in tail):
            return True
        return bool(
            {"color", "colour", "eye", "eyes"}.intersection(tail)
            or _DESCRIPTIVE_COLOR_WORDS.intersection(tail)
        )

    def validate(self, payload: object) -> CommandCall | None:
        """Accept only exact catalog shapes and allowlisted values."""
        if not isinstance(payload, dict) or set(payload) != {"name", "arguments"}:
            return None
        name = payload.get("name")
        arguments = payload.get("arguments")
        if not isinstance(arguments, dict):
            return None
        if name == "set_color" and set(arguments) == {"name"}:
            color_name = arguments.get("name")
            if isinstance(color_name, str) and color_name in self._colors:
                return CommandCall("set_color", {"name": color_name})
        elif name == "reset_color" and not arguments:
            return CommandCall("reset_color", {})
        elif name == "set_color_hex" and set(arguments) == {"hex"}:
            hex_color = _canonical_hex(arguments.get("hex"))
            if hex_color is not None:
                return CommandCall("set_color_hex", {"hex": hex_color})
        elif name == "adjust_brightness" and set(arguments) == {"direction"}:
            direction = arguments.get("direction")
            if direction in ("up", "down"):
                return CommandCall("adjust_brightness", {"direction": direction})
        elif name == "set_pupil_size" and set(arguments) == {"size"}:
            size = arguments.get("size")
            if isinstance(size, str) and size in _PUPIL_SCALES:
                return CommandCall("set_pupil_size", {"size": size})
        return None

    def execute(self, call: CommandCall) -> CommandResult:
        """Execute one already-declared command, revalidating the public input."""
        validated = self.validate(
            {"name": call.name, "arguments": dict(call.arguments)}
        )
        if validated is None:
            raise ValueError("command call is not allowed by the registry")

        arguments = dict(validated.arguments)
        if validated.name == "set_color":
            color_name = str(arguments["name"])
            with self._state.locked():
                self._state.color = self._colors[color_name]
            spoken_response = f"{color_name.capitalize()}."
        elif validated.name == "set_color_hex":
            hex_color = str(arguments["hex"])
            with self._state.locked():
                self._state.color = tuple(
                    int(hex_color[index : index + 2], 16)
                    for index in (1, 3, 5)
                )
            spoken_response = f"Hex {hex_color[1:]}."
        elif validated.name == "reset_color":
            with self._state.locked():
                self._state.color = None
            spoken_response = "Back to normal."
        elif validated.name == "adjust_brightness":
            direction = str(arguments["direction"])
            change = _BRIGHTNESS_STEP if direction == "up" else -_BRIGHTNESS_STEP
            with self._state.locked():
                self._state.brightness = min(
                    _BRIGHTNESS_MAX,
                    max(_BRIGHTNESS_MIN, round(self._state.brightness + change, 2)),
                )
            spoken_response = "Brighter." if direction == "up" else "Dimmer."
        else:
            size = str(arguments["size"])
            with self._state.locked():
                self._state.pupil_scale = _PUPIL_SCALES[size]
            spoken_response = {
                "small": "Smaller pupils.",
                "normal": "Normal pupils.",
                "large": "Bigger pupils.",
            }[size]

        with self._state.locked():
            debug_values = {
                "eye_color": self._state.color,
                "brightness": self._state.brightness,
                "pupil_scale": self._state.pupil_scale,
            }
        self._state.update_debug(**debug_values)
        return CommandResult(
            spoken_response=spoken_response,
            event_payload={"name": validated.name, "arguments": arguments},
        )


def _command_verb_index(tokens: list[str]) -> int | None:
    """Return an imperative control verb near the front of a command-like utterance."""
    index = 0
    if index < len(tokens) and tokens[index] == "please":
        index += 1

    if index + 1 < len(tokens) and tokens[index : index + 2] == ["i", "want"]:
        return index + 1

    if (
        index + 1 < len(tokens)
        and tokens[index] in _POLITE_AUXILIARIES
        and tokens[index + 1] == "you"
    ):
        index += 2
        if index < len(tokens) and tokens[index] == "please":
            index += 1

    if index < len(tokens) and tokens[index] in _CONTROL_VERBS:
        return index
    return None


def _tokens(value: str) -> list[str]:
    normalized = "".join(
        character.lower() if character.isalnum() or character == "_" else " "
        for character in value
    )
    return normalized.split()


def _canonical_hex(value: object) -> str | None:
    if not isinstance(value, str) or len(value) != 7 or not value.startswith("#"):
        return None
    digits = value[1:]
    if any(character.lower() not in "0123456789abcdef" for character in digits):
        return None
    return f"#{digits.upper()}"
