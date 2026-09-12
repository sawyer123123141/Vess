"""Closed command definitions, validation, and execution."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import time
from typing import Any

from brain.web_search import WikipediaResult


_CONTROL_VERBS = {"change", "get", "make", "reset", "set", "turn"}
_POLITE_AUXILIARIES = {"can", "could", "will", "would"}
_PUPIL_SCALES = {"small": 0.65, "normal": 1.0, "large": 1.35}
_BRIGHTNESS_STEP = 0.15
_BRIGHTNESS_MIN = 0.25
_BRIGHTNESS_MAX = 1.0
_COMMON_COLOR_HEX = {
    "neon pink": "#FF69B4",
    "turquoise": "#40E0D0",
}
_APPEARANCE_WORDS = {
    "brightness",
    "bright",
    "brighter",
    "color",
    "colour",
    "dim",
    "dimmer",
    "eye",
    "eyes",
    "hex",
    "pupil",
    "pupils",
}


@dataclass(frozen=True)
class CommandCall:
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class CommandResult:
    spoken_response: str
    event_payload: dict[str, object]
    succeeded: bool = True


class CommandRegistry:
    """Expose only human-declared actions and reject everything else."""

    def __init__(
        self,
        config: dict[str, Any],
        state: Any,
        *,
        search_client: Any | None = None,
    ) -> None:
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
        self._search_client = search_client

    def catalog(self) -> dict[str, object]:
        """Return the JSON-safe commands the model is actually allowed to select."""
        catalog = {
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
        if self._search_client is not None:
            catalog["lookup_wikipedia"] = {
                "arguments": {
                    "query": {
                        "type": "string",
                        "max_length": 200,
                    }
                }
            }
        return catalog

    def match_explicit(self, text: str) -> CommandCall | None:
        """Resolve an unambiguous appearance instruction without an LLM call."""
        query = _explicit_wikipedia_query(text)
        if self._search_client is not None and query is not None:
            return CommandCall("lookup_wikipedia", {"query": query})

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

        color_call = self._match_color(tail)
        if color_call is not None:
            return color_call

        if verb == "reset" and {"color", "colour", "eye", "eyes"}.intersection(tail):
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

    def match_contextual(self, text: str, turns: Any) -> CommandCall | None:
        """Resolve a short correction only when recent dialogue expects an argument."""
        tokens = _tokens(text)
        if not _is_correction(tokens):
            return None
        if (
            self._search_client is not None
            and self._has_active_wikipedia_context(turns)
        ):
            query = _contextual_wikipedia_query(text, turns)
            if query is not None:
                return CommandCall("lookup_wikipedia", {"query": query})
        if self._has_recent_appearance_context(turns):
            return self._match_color(tokens, allow_fuzzy=True)
        return None

    def is_unresolved_appearance_request(self, text: str, turns: Any) -> bool:
        """Identify appearance actions that must fail closed instead of entering chat."""
        if self.match_explicit(text) is not None:
            return False
        if self.match_contextual(text, turns) is not None:
            return False

        tokens = _tokens(text)
        if not tokens:
            return False
        verb_index = _command_verb_index(tokens)
        normalized = " ".join(tokens)
        has_appearance_value = bool(
            _APPEARANCE_WORDS.intersection(tokens)
            or any(name in tokens for name in self._colors)
            or any(name in normalized for name in _COMMON_COLOR_HEX)
        )
        if verb_index is not None and has_appearance_value:
            return True

        if not self._has_recent_appearance_context(turns):
            return False
        if _is_correction(tokens):
            return True
        return len(tokens) <= 3 and (
            verb_index is not None or bool(_APPEARANCE_WORDS.intersection(tokens))
        )

    def has_pending_context(self, turns: Any) -> bool:
        """Return whether recent dialogue is still waiting for a tool argument."""
        recent = list(turns)
        if not recent:
            return False
        assistant_tokens = set(
            _tokens(str(getattr(recent[-1], "assistant", "")))
        )
        if {
            "setting",
            "appearance",
            "value",
        }.issubset(assistant_tokens):
            return True
        return "clarify" in assistant_tokens and bool(
            _APPEARANCE_WORDS.intersection(assistant_tokens)
        )

    def _match_color(
        self,
        tokens: list[str],
        *,
        allow_fuzzy: bool = False,
    ) -> CommandCall | None:
        configured = [name for name in self._colors if name in tokens]
        if len(configured) == 1:
            return CommandCall("set_color", {"name": configured[0]})
        if configured:
            return None

        normalized = " ".join(tokens)
        common = [name for name in _COMMON_COLOR_HEX if name in normalized]
        if len(common) == 1:
            return CommandCall(
                "set_color_hex",
                {"hex": _COMMON_COLOR_HEX[common[0]]},
            )
        if common or not allow_fuzzy:
            return None

        scored: list[tuple[float, str]] = []
        for token in tokens:
            for name in self._colors:
                scored.append((SequenceMatcher(None, token, name).ratio(), name))
        scored.sort(reverse=True)
        if not scored or scored[0][0] < 0.58:
            return None
        runner_up = next(
            (score for score, name in scored[1:] if name != scored[0][1]),
            0.0,
        )
        if scored[0][0] - runner_up < 0.15:
            return None
        return CommandCall("set_color", {"name": scored[0][1]})

    def _has_recent_appearance_context(self, turns: Any) -> bool:
        recent = list(turns)[-3:]
        for turn in reversed(recent):
            tokens = _tokens(str(getattr(turn, "user", "")))
            normalized = " ".join(tokens)
            if _APPEARANCE_WORDS.intersection(tokens):
                return True
            assistant_tokens = _tokens(str(getattr(turn, "assistant", "")))
            if "clarify" in assistant_tokens and _APPEARANCE_WORDS.intersection(
                assistant_tokens
            ):
                return True
            has_color = bool(
                any(name in tokens for name in self._colors)
                or any(name in normalized for name in _COMMON_COLOR_HEX)
            )
            verb_index = _command_verb_index(tokens)
            if (
                has_color
                and verb_index is not None
                and tokens[verb_index] in _CONTROL_VERBS
            ):
                return True
        return False

    def _has_active_wikipedia_context(self, turns: Any) -> bool:
        """Keep a lookup active through a short correction-only exchange."""
        for turn in reversed(list(turns)[-4:]):
            user = str(getattr(turn, "user", ""))
            assistant = str(getattr(turn, "assistant", ""))
            user_tokens = _tokens(user)
            if "wikipedia" in user_tokens and bool(
                {"find", "look", "search"}.intersection(user_tokens)
            ):
                return True
            if assistant.lstrip().lower().startswith("wikipedia describes "):
                return True
            if (
                _is_correction(user_tokens)
                or getattr(turn, "status", "") == "interrupted"
            ):
                continue
            return False
        return False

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
        elif (
            name == "lookup_wikipedia"
            and self._search_client is not None
            and set(arguments) == {"query"}
        ):
            query = _canonical_query(arguments.get("query"))
            if query is not None:
                return CommandCall("lookup_wikipedia", {"query": query})
        return None

    def execution_mode(self, call: CommandCall) -> str:
        """Keep read-only network waits outside the atomic state-commit lock."""
        return "interruptible" if call.name == "lookup_wikipedia" else "atomic"

    def execute(self, call: CommandCall) -> CommandResult:
        """Execute one already-declared command, revalidating the public input."""
        validated = self.validate(
            {"name": call.name, "arguments": dict(call.arguments)}
        )
        if validated is None:
            raise ValueError("command call is not allowed by the registry")

        arguments = dict(validated.arguments)
        if validated.name == "lookup_wikipedia":
            return self._lookup_wikipedia(str(arguments["query"]))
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

    def _lookup_wikipedia(self, query: str) -> CommandResult:
        started_at = time.perf_counter()
        try:
            result = self._search_client.lookup(query)
        except Exception as error:
            return CommandResult(
                spoken_response="I couldn't reach Wikipedia right now.",
                event_payload={
                    "name": "lookup_wikipedia",
                    "arguments": {"query": query},
                    "status": "error",
                    "error": type(error).__name__,
                    "duration_ms": round(
                        (time.perf_counter() - started_at) * 1000.0,
                        1,
                    ),
                },
                succeeded=False,
            )
        if result is None:
            return CommandResult(
                spoken_response="I couldn't find a Wikipedia result for that.",
                event_payload={
                    "name": "lookup_wikipedia",
                    "arguments": {"query": query},
                    "status": "no_result",
                    "duration_ms": round(
                        (time.perf_counter() - started_at) * 1000.0,
                        1,
                    ),
                },
                succeeded=False,
            )

        if not isinstance(result, WikipediaResult):
            return CommandResult(
                spoken_response="I couldn't use that Wikipedia result safely.",
                event_payload={
                    "name": "lookup_wikipedia",
                    "arguments": {"query": query},
                    "status": "invalid_result",
                    "duration_ms": round(
                        (time.perf_counter() - started_at) * 1000.0,
                        1,
                    ),
                },
                succeeded=False,
            )
        if result.excerpt:
            spoken = (
                f"Wikipedia describes {result.title} as "
                f"{result.excerpt.rstrip(' .')}."
            )
        else:
            spoken = f"Wikipedia's closest result is {result.title}."
        return CommandResult(
            spoken_response=spoken,
            event_payload={
                "name": "lookup_wikipedia",
                "arguments": {"query": query},
                "status": "success",
                "duration_ms": round(
                    (time.perf_counter() - started_at) * 1000.0,
                    1,
                ),
                "source_title": result.title,
                "source_url": result.url,
            },
        )


def _command_verb_index(tokens: list[str]) -> int | None:
    """Return an imperative control verb near the front of a command-like utterance."""
    index = 0
    if index < len(tokens) and tokens[index] == "please":
        index += 1

    if index < len(tokens) and tokens[index] == "actually":
        index += 1

    if tokens[index : index + 3] == ["stop", "talking", "and"]:
        index += 3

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


def _is_correction(tokens: list[str]) -> bool:
    return bool(tokens) and (
        tokens[0] in {"no", "actually"}
        or "meant" in tokens
        or "said" in tokens
    )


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


def _canonical_query(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    query = " ".join(value.split()).strip(" .?!")
    if (
        not query
        or len(query) > 200
        or any(ord(character) < 32 for character in query)
    ):
        return None
    return query


def _explicit_wikipedia_query(text: str) -> str | None:
    polite = r"(?:please\s+|(?:can|could|would|will)\s+you\s+)?"
    patterns = (
        rf"^{polite}search\s+(?:on\s+)?wikipedia\s+for\s+(.+)$",
        rf"^{polite}search\s+for\s+(.+?)\s+on\s+wikipedia$",
        rf"^{polite}look\s+up\s+(.+?)\s+on\s+wikipedia$",
        rf"^{polite}find\s+(.+?)\s+on\s+wikipedia$",
    )
    normalized = " ".join(text.strip().split()).rstrip(" .?!")
    for pattern in patterns:
        match = re.fullmatch(pattern, normalized, flags=re.IGNORECASE)
        if match is not None:
            return _canonical_query(match.group(1))
    return None


def _contextual_wikipedia_query(text: str, turns: Any) -> str | None:
    terms = _correction_terms(text)
    if terms is None:
        return None

    if len(terms) == 1:
        prior_terms = _latest_correction_terms(turns)
        if prior_terms is not None:
            corrected = terms[0]
            scored = [
                (
                    SequenceMatcher(None, corrected.lower(), word.lower()).ratio(),
                    index,
                )
                for index, word in enumerate(prior_terms)
            ]
            score, index = max(scored, default=(0.0, 0))
            if score >= 0.58:
                prior_terms[index] = corrected
                terms = prior_terms

    return _prefix_correction_query(" ".join(terms))


def _latest_correction_terms(turns: Any) -> list[str] | None:
    for turn in reversed(list(turns)[-4:]):
        user = str(getattr(turn, "user", ""))
        user_tokens = _tokens(user)
        if _is_correction(user_tokens):
            terms = _correction_terms(user)
            if terms is not None and len(terms) >= 2:
                return terms
            continue
        if getattr(turn, "status", "") != "interrupted":
            break
    return None


def _correction_terms(text: str) -> list[str] | None:
    words = "".join(
        character if character.isalnum() or character == "_" else " "
        for character in text
    ).split()
    while words and words[0].lower() == "no":
        words.pop(0)

    lowered = [word.lower() for word in words]
    prefixes = (
        ("i", "meant"),
        ("i", "said"),
        ("i", "mean"),
        ("i", "m", "an"),
        ("i", "m", "a"),
        ("i", "m"),
        ("im",),
        ("i", "am"),
        ("actually",),
    )
    for prefix in prefixes:
        if tuple(lowered[: len(prefix)]) == prefix:
            words = words[len(prefix) :]
            break

    terms: list[str] = []
    index = 0
    while index < len(words):
        if len(words[index]) == 1 and words[index].isalpha():
            end = index
            while (
                end < len(words)
                and len(words[end]) == 1
                and words[end].isalpha()
            ):
                end += 1
            if end - index >= 2:
                terms.append("".join(words[index:end]).lower())
                index = end
                continue
        terms.append(words[index])
        index += 1

    if not terms or len(terms) > 8:
        return None
    if {term.lower() for term in terms}.issubset({"it", "that", "this"}):
        return None
    return terms


def _prefix_correction_query(query: str) -> str:
    words = query.split()
    last = words[-1]
    if len(last) >= 5 and last.isalpha():
        words[-1] = f"{last[:-1]}*"
    return " ".join(words)
