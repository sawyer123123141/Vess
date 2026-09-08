"""Structural tests for the lazy standard Chatterbox adapter."""

import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from performance import PerformanceCue
from voice_style import VocalStyle


class FakeTensor:
    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.array([[0.1, -0.2]], dtype=np.float64)


class FakeHookHandle:
    def __init__(self, transformer):
        self.transformer = transformer

    def remove(self):
        self.transformer.hook = None


class FakeTransformer:
    def __init__(self):
        self.hook = None
        self.steps = 0

    def register_forward_pre_hook(self, hook):
        self.hook = hook
        return FakeHookHandle(self)

    def step(self):
        self.steps += 1
        if self.hook is not None:
            self.hook(self, ())


class FakeCondition:
    def __init__(self, reference):
        self.reference = reference
        self.to_calls = []
        self.dtype = None

    def to(self, *, device=None, dtype=None):
        self.to_calls.append((device, dtype))
        self.dtype = dtype
        return self


class FakeT3:
    def __init__(self):
        self.tfmr = FakeTransformer()
        self.to_calls = []
        self.inference_conditions = []

    def to(self, *, dtype=None):
        self.to_calls.append(dtype)
        return self

    def inference(self, *, t3_cond):
        self.inference_conditions.append(t3_cond)


class FakeS3Gen:
    def __init__(self):
        self.flow_calls = 0
        self.hift_calls = 0

    def flow_inference(self):
        self.flow_calls += 1

    def hift_inference(self):
        self.hift_calls += 1


class FakeModel:
    sr = 24_000

    def __init__(self):
        self.device = "cuda"
        self.t3 = FakeT3()
        self.s3gen = FakeS3Gen()
        self.conditioning_calls = []
        self.conds = None
        self.calls = []
        self.call_references = []

    def prepare_conditionals(self, path, exaggeration=0.5):
        self.conditioning_calls.append((path, exaggeration))
        self.conds = SimpleNamespace(t3=FakeCondition(path))

    def generate(self, text, **kwargs):
        self.calls.append((text, kwargs))
        self.call_references.append(self.conds.t3.reference)
        if kwargs.get("exaggeration", 0.5) != 0.5:
            self.conds.t3 = FakeCondition(self.conds.t3.reference)
        self.t3.inference(t3_cond=self.conds.t3)
        for _ in range(10):
            self.t3.tfmr.step()
        self.s3gen.flow_inference()
        self.s3gen.hift_inference()
        return FakeTensor()


class FakeChatterboxTTS:
    loads = []
    model = FakeModel()

    @classmethod
    def reset(cls):
        cls.loads.clear()
        cls.model = FakeModel()

    @classmethod
    def from_pretrained(cls, *, device):
        cls.loads.append(device)
        return cls.model


def fake_modules():
    package = types.ModuleType("chatterbox")
    package.__path__ = []
    standard = types.ModuleType("chatterbox.tts")
    standard.ChatterboxTTS = FakeChatterboxTTS
    return {"chatterbox": package, "chatterbox.tts": standard}


class ChatterboxEngineTests(unittest.TestCase):
    def setUp(self):
        FakeChatterboxTTS.reset()

    def make_engine(self, **overrides):
        from output.tts.chatterbox import ChatterboxEngine

        chatterbox = {
            "device": "cuda",
            "reference_audio": "vess-reference.wav",
        }
        chatterbox.update(overrides)
        return ChatterboxEngine({"voice": {"chatterbox": chatterbox}})

    def test_requires_a_reference_to_avoid_unapproved_builtin_voice(self):
        from output.tts.chatterbox import ChatterboxEngine

        with self.assertRaisesRegex(ValueError, "reference_audio"):
            ChatterboxEngine({"voice": {}})

    def test_rejects_unknown_t3_dtype(self):
        with self.assertRaisesRegex(ValueError, "t3_dtype"):
            self.make_engine(t3_dtype="int8")

    def test_rejects_bfloat16_without_cuda(self):
        with self.assertRaisesRegex(ValueError, "only on CUDA"):
            self.make_engine(device="cpu", t3_dtype="bfloat16")

    def test_bfloat16_converts_t3_weights_and_each_active_condition(self):
        with patch.dict(sys.modules, fake_modules()):
            engine = self.make_engine(t3_dtype="bfloat16")
            engine.synthesize(
                "first",
                PerformanceCue(),
                style=VocalStyle(exaggeration=0.7),
            )

        model = FakeChatterboxTTS.model
        self.assertEqual([str(dtype) for dtype in model.t3.to_calls], ["torch.bfloat16"])
        self.assertEqual(str(model.conds.t3.dtype), "torch.bfloat16")
        self.assertEqual(
            [str(dtype) for _, dtype in model.conds.t3.to_calls],
            ["torch.bfloat16"],
        )
        self.assertIs(model.t3.inference_conditions[-1], model.conds.t3)

    def test_first_synthesis_loads_conditions_once_and_uses_explicit_controls(self):
        with patch.dict(sys.modules, fake_modules()):
            engine = self.make_engine()
            self.assertIsNone(engine._model)
            style = VocalStyle(exaggeration=0.7, cfg_weight=0.3)
            first = engine.synthesize("first", PerformanceCue(), style=style)
            engine.synthesize("second", PerformanceCue(), style=style)

        self.assertEqual(FakeChatterboxTTS.loads, ["cuda"])
        self.assertEqual(
            FakeChatterboxTTS.model.conditioning_calls,
            [(str((Path(__file__).resolve().parents[1] / "vess-reference.wav")), 0.5)],
        )
        self.assertEqual(
            FakeChatterboxTTS.model.calls,
            [
                ("first", {"exaggeration": 0.7, "cfg_weight": 0.3}),
                ("second", {"exaggeration": 0.7, "cfg_weight": 0.3}),
            ],
        )
        self.assertEqual(first.sample_rate, 24_000)
        self.assertEqual(first.audio.dtype, np.float32)
        self.assertEqual(first.audio.ndim, 1)

    def test_mood_reference_is_conditioned_once_and_reused_when_switching(self):
        with patch.dict(sys.modules, fake_modules()):
            engine = self.make_engine()
            alternate = VocalStyle(reference_audio="annoyed-reference.wav")
            engine.synthesize("annoyed", PerformanceCue(), style=alternate)
            engine.synthesize("neutral", PerformanceCue(), style=VocalStyle())
            engine.synthesize("annoyed again", PerformanceCue(), style=alternate)

        root = Path(__file__).resolve().parents[1]
        default = str(root / "vess-reference.wav")
        annoyed = str(root / "annoyed-reference.wav")
        self.assertEqual(
            FakeChatterboxTTS.model.conditioning_calls,
            [(default, 0.5), (annoyed, 0.5)],
        )
        self.assertEqual(
            FakeChatterboxTTS.model.call_references,
            [annoyed, default, annoyed],
        )

    def test_fixed_prelude_audio_is_prepended_without_resynthesis(self):
        with tempfile.TemporaryDirectory() as directory:
            prelude = Path(directory) / "sigh.wav"
            with wave.open(str(prelude), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(24_000)
                wav.writeframes(np.array([8192, 0], dtype="<i2").tobytes())

            with patch.dict(sys.modules, fake_modules()):
                result = self.make_engine().synthesize(
                    "annoyed",
                    PerformanceCue(),
                    style=VocalStyle(prelude_audio=str(prelude)),
                )

        np.testing.assert_allclose(result.audio, [0.25, 0.0, 0.1, -0.2], atol=1e-4)

    def test_cancellable_synthesis_stops_inside_token_generation_and_restores_hook(self):
        with patch.dict(sys.modules, fake_modules()):
            engine = self.make_engine()
            checks = 0

            def should_cancel():
                nonlocal checks
                checks += 1
                return checks >= 3

            with self.assertRaisesRegex(RuntimeError, "cancel"):
                engine.synthesize_cancellable(
                    "obsolete",
                    PerformanceCue(),
                    should_cancel,
                )

        self.assertLess(FakeChatterboxTTS.model.t3.tfmr.steps, 10)
        self.assertIsNone(FakeChatterboxTTS.model.t3.tfmr.hook)

    def test_cancellable_synthesis_checks_decoder_boundaries_and_restores_methods(self):
        with patch.dict(sys.modules, fake_modules()):
            engine = self.make_engine()
            checks = 0

            def should_cancel():
                nonlocal checks
                checks += 1
                return checks >= 12

            with self.assertRaisesRegex(RuntimeError, "cancel"):
                engine.synthesize_cancellable(
                    "obsolete",
                    PerformanceCue(),
                    should_cancel,
                )

        model = FakeChatterboxTTS.model
        self.assertEqual(model.t3.tfmr.steps, 10)
        self.assertEqual(model.s3gen.flow_calls, 0)
        self.assertEqual(model.s3gen.hift_calls, 0)
        self.assertIs(model.s3gen.flow_inference.__func__, FakeS3Gen.flow_inference)
        self.assertIs(model.s3gen.hift_inference.__func__, FakeS3Gen.hift_inference)

    def test_missing_dependency_has_clear_engine_error(self):
        engine = self.make_engine()
        with patch.dict(sys.modules, {"chatterbox": None, "chatterbox.tts": None}):
            with self.assertRaisesRegex(RuntimeError, "chatterbox.*chatterbox-tts"):
                engine.synthesize("hello", PerformanceCue())


if __name__ == "__main__":
    unittest.main()
