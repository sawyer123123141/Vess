"""Optional lazy standard Chatterbox adapter with explicit delivery controls."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from output.tts.base import SynthesisCancelled, SynthesisResult
from performance import PerformanceCue
from voice_style import NEUTRAL_VOCAL_STYLE, VocalStyle


_ROOT = Path(__file__).resolve().parents[2]


class ChatterboxEngine:
    """Load standard Chatterbox only when synthesis is first requested."""

    def __init__(self, config: dict[str, Any]) -> None:
        chatterbox = config.get("voice", {}).get("chatterbox", {})
        self._device = str(chatterbox.get("device", "cuda"))
        reference = str(chatterbox.get("reference_audio", "")).strip()
        if not reference:
            raise ValueError(
                "voice.chatterbox.reference_audio is required for the chatterbox engine"
            )
        reference_path = Path(reference).expanduser()
        if not reference_path.is_absolute():
            reference_path = _ROOT / reference_path
        self._reference_audio = str(reference_path.resolve())
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from chatterbox.tts import ChatterboxTTS
            except ImportError as error:
                raise RuntimeError(
                    "TTS engine 'chatterbox' requires the optional chatterbox-tts package"
                ) from error

            self._model = ChatterboxTTS.from_pretrained(device=self._device)
            self._model.prepare_conditionals(
                self._reference_audio,
                exaggeration=NEUTRAL_VOCAL_STYLE.exaggeration,
            )
        return self._model

    def synthesize(
        self,
        text: str,
        performance: PerformanceCue,
        *,
        style: VocalStyle | None = None,
    ) -> SynthesisResult:
        model = self._get_model()
        resolved = style or NEUTRAL_VOCAL_STYLE
        return self._result(
            model,
            model.generate(text, **resolved.chatterbox_generate_kwargs()),
        )

    def synthesize_cancellable(
        self,
        text: str,
        performance: PerformanceCue,
        should_cancel: Callable[[], bool],
        *,
        style: VocalStyle | None = None,
    ) -> SynthesisResult:
        """Abort obsolete standard-Chatterbox work at safe model boundaries."""
        self._raise_if_cancelled(should_cancel)
        model = self._get_model()
        transformer = getattr(getattr(model, "t3", None), "tfmr", None)
        hook_handle = None
        restored_methods: list[tuple[object, str, object]] = []

        if transformer is not None and hasattr(transformer, "register_forward_pre_hook"):
            def cancel_before_transformer(_module: object, _inputs: object) -> None:
                self._raise_if_cancelled(should_cancel)

            hook_handle = transformer.register_forward_pre_hook(cancel_before_transformer)

        s3gen = getattr(model, "s3gen", None)
        if s3gen is not None:
            for method_name in ("flow_inference", "hift_inference"):
                original = getattr(s3gen, method_name, None)
                if not callable(original):
                    continue

                def checked_stage(
                    *args: object,
                    _original: Callable[..., object] = original,
                    **kwargs: object,
                ) -> object:
                    self._raise_if_cancelled(should_cancel)
                    return _original(*args, **kwargs)

                setattr(s3gen, method_name, checked_stage)
                restored_methods.append((s3gen, method_name, original))

        try:
            resolved = style or NEUTRAL_VOCAL_STYLE
            waveform = model.generate(text, **resolved.chatterbox_generate_kwargs())
            self._raise_if_cancelled(should_cancel)
        finally:
            if hook_handle is not None:
                hook_handle.remove()
            for owner, method_name, original in restored_methods:
                setattr(owner, method_name, original)

        return self._result(model, waveform)

    @staticmethod
    def _raise_if_cancelled(should_cancel: Callable[[], bool]) -> None:
        if should_cancel():
            raise SynthesisCancelled("synthesis cancelled")

    @staticmethod
    def _result(model: Any, waveform: object) -> SynthesisResult:
        if hasattr(waveform, "detach"):
            waveform = waveform.detach().cpu().numpy()
        audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
        return SynthesisResult(audio, int(model.sr))
