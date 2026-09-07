"""Validated immutable vocal delivery profiles for local TTS."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from performance import PerformanceCue, TURBO_EVENT_NAMES


@dataclass(frozen=True)
class VocalStyle:
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 1000
    repetition_penalty: float = 1.2
    event_tag: str | None = None
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    reference_audio: str | None = None
    prelude_audio: str | None = None

    def generate_kwargs(self) -> dict[str, float | int]:
        """Return the sampling controls supported by Chatterbox Turbo."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
        }

    def chatterbox_generate_kwargs(self) -> dict[str, float]:
        """Return the explicit delivery controls supported by standard Chatterbox."""
        return {
            "exaggeration": self.exaggeration,
            "cfg_weight": self.cfg_weight,
        }


@dataclass(frozen=True)
class _VoiceDelta:
    temperature: float = 0.0
    top_p: float = 0.0
    top_k: int = 0
    repetition_penalty: float = 0.0
    exaggeration: float = 0.0
    cfg_weight: float = 0.0
    allowed_events: tuple[str, ...] = ()


NEUTRAL_VOCAL_STYLE = VocalStyle()
_ZERO_DELTA = _VoiceDelta()


class VoiceStyleResolver:
    """Resolve one bounded style from persistent mood and transient delivery."""

    def __init__(
        self,
        moods: Mapping[str, object],
        performances: Mapping[str, object],
    ) -> None:
        self._moods = _validated_mood_profiles(moods)
        self._performances = _validated_performance_profiles(performances)

    def resolve(self, mood: str, performance: PerformanceCue) -> VocalStyle:
        base = self._moods.get(
            mood,
            self._moods.get("neutral", NEUTRAL_VOCAL_STYLE),
        )
        delta = self._performances.get(performance.expression, _ZERO_DELTA)
        intensity = _clamp(_finite(performance.intensity, 0.0), 0.0, 1.0)
        requested_event = (
            " ".join(performance.event.strip().lower().split())
            if isinstance(performance.event, str)
            else None
        )
        event_tag = (
            f"[{requested_event}]"
            if requested_event in delta.allowed_events
            else None
        )
        return VocalStyle(
            temperature=round(_clamp(
                base.temperature + delta.temperature * intensity,
                0.45,
                1.15,
            ), 6),
            top_p=round(
                _clamp(base.top_p + delta.top_p * intensity, 0.75, 1.0),
                6,
            ),
            top_k=int(round(_clamp(base.top_k + delta.top_k * intensity, 100, 1000))),
            repetition_penalty=round(_clamp(
                base.repetition_penalty + delta.repetition_penalty * intensity,
                1.05,
                1.5,
            ), 6),
            event_tag=event_tag,
            exaggeration=round(_clamp(
                base.exaggeration + delta.exaggeration * intensity,
                0.35,
                0.85,
            ), 6),
            cfg_weight=round(_clamp(
                base.cfg_weight + delta.cfg_weight * intensity,
                0.2,
                0.7,
            ), 6),
            reference_audio=base.reference_audio,
            prelude_audio=(
                base.prelude_audio
                if requested_event == "sigh"
                else None
            ),
        )


def turbo_event_names() -> frozenset[str]:
    """Return the fixed event vocabulary supported by Chatterbox Turbo."""
    return TURBO_EVENT_NAMES


def is_turbo_event_tag(value: str | None) -> bool:
    """Accept only a normalized bracketed Turbo event tag."""
    if not isinstance(value, str) or len(value) < 3:
        return False
    return (
        value.startswith("[")
        and value.endswith("]")
        and value[1:-1] in TURBO_EVENT_NAMES
    )


def _validated_mood_profiles(
    moods: Mapping[str, object],
) -> dict[str, VocalStyle]:
    profiles: dict[str, VocalStyle] = {}
    for name, raw_entry in moods.items():
        entry = raw_entry if isinstance(raw_entry, Mapping) else {}
        raw_voice = entry.get("voice", {})
        voice = raw_voice if isinstance(raw_voice, Mapping) else {}
        profiles[str(name)] = VocalStyle(
            temperature=_clamp(
                _finite(voice.get("temperature"), NEUTRAL_VOCAL_STYLE.temperature),
                0.45,
                1.15,
            ),
            top_p=_clamp(
                _finite(voice.get("top_p"), NEUTRAL_VOCAL_STYLE.top_p),
                0.75,
                1.0,
            ),
            top_k=int(round(_clamp(
                _finite(voice.get("top_k"), NEUTRAL_VOCAL_STYLE.top_k),
                100,
                1000,
            ))),
            repetition_penalty=_clamp(
                _finite(
                    voice.get("repetition_penalty"),
                    NEUTRAL_VOCAL_STYLE.repetition_penalty,
                ),
                1.05,
                1.5,
            ),
            exaggeration=_clamp(
                _finite(voice.get("exaggeration"), NEUTRAL_VOCAL_STYLE.exaggeration),
                0.35,
                0.85,
            ),
            cfg_weight=_clamp(
                _finite(voice.get("cfg_weight"), NEUTRAL_VOCAL_STYLE.cfg_weight),
                0.2,
                0.7,
            ),
            reference_audio=_optional_text(voice.get("reference_audio")),
            prelude_audio=_optional_text(voice.get("interruption_prelude_audio")),
        )
    profiles.setdefault("neutral", NEUTRAL_VOCAL_STYLE)
    return profiles


def _validated_performance_profiles(
    performances: Mapping[str, object],
) -> dict[str, _VoiceDelta]:
    profiles: dict[str, _VoiceDelta] = {}
    for name, raw_entry in performances.items():
        entry = raw_entry if isinstance(raw_entry, Mapping) else {}
        raw_voice = entry.get("voice", {})
        voice = raw_voice if isinstance(raw_voice, Mapping) else {}
        profiles[str(name)] = _VoiceDelta(
            temperature=_finite(voice.get("temperature_delta"), 0.0),
            top_p=_finite(voice.get("top_p_delta"), 0.0),
            top_k=int(round(_finite(voice.get("top_k_delta"), 0.0))),
            repetition_penalty=_finite(
                voice.get("repetition_penalty_delta"),
                0.0,
            ),
            exaggeration=_finite(voice.get("exaggeration_delta"), 0.0),
            cfg_weight=_finite(voice.get("cfg_weight_delta"), 0.0),
            allowed_events=_validated_events(voice.get("events", ())),
        )
    return profiles


def _validated_events(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    events: list[str] = []
    for raw_event in value:
        if not isinstance(raw_event, str):
            continue
        event = " ".join(raw_event.strip().lower().split())
        if event in TURBO_EVENT_NAMES and event not in events:
            events.append(event)
    return tuple(events)


def _finite(value: object, default: float) -> float:
    if isinstance(value, bool):
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    clean = value.strip()
    return clean or None


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)
