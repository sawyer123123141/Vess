"""Optional lazy standard Chatterbox adapter with explicit delivery controls."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
import wave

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
        self._t3_dtype = str(chatterbox.get("t3_dtype", "float32")).strip().lower()
        if self._t3_dtype not in {"float32", "bfloat16"}:
            raise ValueError(
                "voice.chatterbox.t3_dtype must be 'float32' or 'bfloat16'"
            )
        if self._t3_dtype == "bfloat16" and not self._device.startswith("cuda"):
            raise ValueError(
                "voice.chatterbox.t3_dtype 'bfloat16' is supported only on CUDA"
            )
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
        self._conditionals_by_reference: dict[str, object] = {}
        self._prelude_cache: dict[str, tuple[np.ndarray, int]] = {}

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
            self._configure_t3_dtype(self._model)
            self._conditionals_by_reference[self._reference_audio] = self._model.conds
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
        self._select_reference(model, resolved.reference_audio)
        result = self._result(
            model,
            model.generate(text, **resolved.chatterbox_generate_kwargs()),
        )
        return self._prepend_prelude(result, resolved.prelude_audio)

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
        resolved = style or NEUTRAL_VOCAL_STYLE
        self._select_reference(model, resolved.reference_audio)
        self._raise_if_cancelled(should_cancel)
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
            waveform = model.generate(text, **resolved.chatterbox_generate_kwargs())
            self._raise_if_cancelled(should_cancel)
        finally:
            if hook_handle is not None:
                hook_handle.remove()
            for owner, method_name, original in restored_methods:
                setattr(owner, method_name, original)

        return self._prepend_prelude(
            self._result(model, waveform),
            resolved.prelude_audio,
        )

    def _configure_t3_dtype(self, model: Any) -> None:
        if self._t3_dtype == "float32":
            return

        import torch

        dtype = torch.bfloat16
        model.t3.to(dtype=dtype)
        model.conds.t3 = model.conds.t3.to(device=self._device, dtype=dtype)
        original_inference = model.t3.inference

        def inference_with_t3_dtype(*args: object, **kwargs: object) -> object:
            condition = kwargs.get("t3_cond")
            if condition is not None:
                condition = condition.to(device=self._device, dtype=dtype)
                kwargs["t3_cond"] = condition
                model.conds.t3 = condition
            return original_inference(*args, **kwargs)

        model.t3.inference = inference_with_t3_dtype
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _select_reference(self, model: Any, reference: str | None) -> None:
        path = self._resolve_path(reference) if reference else self._reference_audio
        conditionals = self._conditionals_by_reference.get(path)
        if conditionals is None:
            model.prepare_conditionals(
                path,
                exaggeration=NEUTRAL_VOCAL_STYLE.exaggeration,
            )
            conditionals = model.conds
            self._conditionals_by_reference[path] = conditionals
        model.conds = conditionals

    def _prepend_prelude(
        self,
        result: SynthesisResult,
        prelude: str | None,
    ) -> SynthesisResult:
        if not prelude:
            return result
        path = self._resolve_path(prelude)
        cached = self._prelude_cache.get(path)
        if cached is None:
            cached = self._read_pcm16_mono(path)
            self._prelude_cache[path] = cached
        audio, sample_rate = cached
        if sample_rate != result.sample_rate:
            raise ValueError(
                "standard Chatterbox prelude sample rate must match synthesized audio"
            )
        return SynthesisResult(
            np.concatenate((audio, result.audio)).astype(np.float32, copy=False),
            result.sample_rate,
        )

    @staticmethod
    def _resolve_path(path: str) -> str:
        resolved = Path(path).expanduser()
        if not resolved.is_absolute():
            resolved = _ROOT / resolved
        return str(resolved.resolve())

    @staticmethod
    def _read_pcm16_mono(path: str) -> tuple[np.ndarray, int]:
        with wave.open(path, "rb") as source:
            if source.getnchannels() != 1 or source.getsampwidth() != 2:
                raise ValueError("standard Chatterbox prelude must be mono PCM16 WAV")
            sample_rate = source.getframerate()
            frames = source.readframes(source.getnframes())
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        return audio, sample_rate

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
