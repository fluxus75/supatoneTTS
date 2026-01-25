"""Tests for TTS adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.exceptions import InvalidLanguageError, InvalidVoiceError
from src.model.adapters.base import BaseTTSAdapter
from src.model.adapters.supertonic import SupertonicAdapter
from src.model.adapters.qwen3 import Qwen3Adapter
from src.model.interfaces import (
    ModelCapabilities,
    ModelType,
    SynthesisOutput,
    SynthesisParams,
    VoiceConfig,
)


class DummyAdapter(BaseTTSAdapter):
    """Adapter stub for BaseTTSAdapter tests."""

    def __init__(self, capabilities: ModelCapabilities) -> None:
        super().__init__()
        self._capabilities_override = capabilities
        self.load_calls = 0
        self.unload_calls = 0
        self.synthesize_calls = 0

    def _build_capabilities(self) -> ModelCapabilities:
        return self._capabilities_override

    def _do_load(self) -> None:
        self.load_calls += 1

    def _do_unload(self) -> None:
        self.unload_calls += 1

    def _do_synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        self.synthesize_calls += 1
        audio = np.zeros(4, dtype=np.float32)
        return SynthesisOutput(audio_data=audio, sample_rate=22050, duration_seconds=0.1)

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        return (VoiceConfig(voice_id="F1", display_name="F1"),)


class TestBaseTTSAdapter:
    """Tests for BaseTTSAdapter."""

    def test_load_calls_do_load_once(self) -> None:
        """load should be idempotent and set loaded flag."""
        caps = ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=22050,
        )
        adapter = DummyAdapter(capabilities=caps)

        adapter.load()
        adapter.load()

        assert adapter.is_loaded is True
        assert adapter.load_calls == 1

    def test_unload_calls_do_unload(self) -> None:
        """unload should call _do_unload and clear loaded flag."""
        caps = ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=22050,
        )
        adapter = DummyAdapter(capabilities=caps)

        adapter.load()
        adapter.unload()

        assert adapter.is_loaded is False
        assert adapter.unload_calls == 1

    def test_synthesize_requires_loaded(self) -> None:
        """synthesize should fail if adapter not loaded."""
        caps = ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=22050,
        )
        adapter = DummyAdapter(capabilities=caps)
        params = SynthesisParams(
            text="hello",
            language="en",
            voice=VoiceConfig(voice_id="F1", display_name="F1"),
        )

        with pytest.raises(RuntimeError):
            adapter.synthesize(params)

    def test_validate_params_rejects_language(self) -> None:
        """_validate_params should reject unsupported languages."""
        caps = ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=22050,
        )
        adapter = DummyAdapter(capabilities=caps)
        adapter.load()
        params = SynthesisParams(
            text="hello",
            language="ko",
            voice=VoiceConfig(voice_id="F1", display_name="F1"),
        )

        with pytest.raises(InvalidLanguageError):
            adapter.synthesize(params)

    def test_validate_params_rejects_voice(self) -> None:
        """_validate_params should reject unsupported voices."""
        caps = ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=22050,
        )
        adapter = DummyAdapter(capabilities=caps)
        adapter.load()
        params = SynthesisParams(
            text="hello",
            language="en",
            voice=VoiceConfig(voice_id="M1", display_name="M1"),
        )

        with pytest.raises(InvalidVoiceError):
            adapter.synthesize(params)

    def test_validate_params_allows_voice_cloning(self, temp_dir: Path) -> None:
        """Voice cloning allows custom voice IDs with reference audio."""
        caps = ModelCapabilities(
            model_type=ModelType.QWEN3,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=True,
            requires_gpu=True,
            sample_rate=24000,
        )
        adapter = DummyAdapter(capabilities=caps)
        adapter.load()
        params = SynthesisParams(
            text="hello",
            language="en",
            voice=VoiceConfig(
                voice_id="Custom",
                display_name="Custom",
                reference_audio_path=temp_dir / "ref.wav",
            ),
        )

        result = adapter.synthesize(params)
        assert isinstance(result, SynthesisOutput)


class TestSupertonicAdapter:
    """Tests for SupertonicAdapter."""

    def test_build_capabilities_reads_voice_styles(self, temp_dir: Path, monkeypatch: Any) -> None:
        """Capabilities should include available voice IDs."""
        voice_styles = temp_dir / "voice_styles"
        voice_styles.mkdir()
        (voice_styles / "F1.json").write_text("{}")

        settings = MagicMock()
        settings.voice_styles_path = voice_styles
        settings.model_path = temp_dir / "model"

        monkeypatch.setattr("src.model.adapters.supertonic.get_settings", lambda: settings)

        adapter = SupertonicAdapter()
        caps = adapter.capabilities

        assert "F1" in caps.supported_voices

    def test_synthesize_normalizes_audio(self, temp_dir: Path, monkeypatch: Any) -> None:
        """Synthesize should normalize audio and return expected metadata."""
        voice_styles = temp_dir / "voice_styles"
        voice_styles.mkdir()
        (voice_styles / "F1.json").write_text("{}")

        settings = MagicMock()
        settings.voice_styles_path = voice_styles
        settings.model_path = temp_dir / "model"

        monkeypatch.setattr("src.model.adapters.supertonic.get_settings", lambda: settings)

        recorded: dict[str, Any] = {}

        def fake_tts(*, text: str, lang: str, style: Any, total_step: int, speed: float) -> tuple[np.ndarray, float]:
            recorded.update({"text": text, "lang": lang, "style": style, "total_step": total_step, "speed": speed})
            audio = np.array([[0.1, -0.2, 0.3, -0.4]], dtype=np.float32)
            duration = 4 / 44100
            return audio, duration

        def fake_load_tts(_: str) -> Any:
            return fake_tts

        def fake_load_style(_: list[str]) -> Any:
            return "style"

        monkeypatch.setattr("src.model.adapters.supertonic.load_text_to_speech", fake_load_tts)
        monkeypatch.setattr("src.model.adapters.supertonic.load_voice_style", fake_load_style)

        adapter = SupertonicAdapter()
        adapter.load()

        params = SynthesisParams(
            text="hello",
            language="en",
            voice=VoiceConfig(voice_id="F1", display_name="F1"),
            speed=1.0,
            quality_steps=5,
        )
        result = adapter.synthesize(params)

        assert result.sample_rate == 44100
        assert result.duration_seconds == pytest.approx(4 / 44100)
        assert np.max(np.abs(result.audio_data)) == pytest.approx(0.9)
        assert recorded["speed"] == pytest.approx(1.05)

    def test_get_voices_returns_loaded_voice_styles(self, temp_dir: Path, monkeypatch: Any) -> None:
        """get_voices returns VoiceConfig entries for loaded styles."""
        voice_styles = temp_dir / "voice_styles"
        voice_styles.mkdir()
        (voice_styles / "F1.json").write_text("{}")

        settings = MagicMock()
        settings.voice_styles_path = voice_styles
        settings.model_path = temp_dir / "model"

        monkeypatch.setattr("src.model.adapters.supertonic.get_settings", lambda: settings)
        monkeypatch.setattr("src.model.adapters.supertonic.load_text_to_speech", lambda _: lambda **__: (np.zeros((1, 1), dtype=np.float32), 1 / 44100))
        monkeypatch.setattr("src.model.adapters.supertonic.load_voice_style", lambda _: "style")

        adapter = SupertonicAdapter()
        adapter.load()

        voices = adapter.get_voices()
        assert [voice.voice_id for voice in voices] == ["F1"]


class TestQwen3Adapter:
    """Tests for Qwen3Adapter."""

    def test_capabilities(self) -> None:
        """Capabilities include Qwen3-specific defaults."""
        adapter = Qwen3Adapter()
        caps = adapter.capabilities

        assert caps.model_type == ModelType.QWEN3
        assert caps.requires_gpu is True
        assert caps.supports_voice_cloning is True
        assert caps.sample_rate == 24000

    def test_synthesize_returns_expected_output(self, monkeypatch: Any) -> None:
        """Synthesize returns normalized output using voice cloning."""
        import sys
        from pathlib import Path

        class DummyTorch:
            class Tensor:
                pass

            @staticmethod
            def no_grad():
                class _Ctx:
                    def __enter__(self):
                        return None

                    def __exit__(self, exc_type, exc, tb):
                        return False

                return _Ctx()

        monkeypatch.setitem(sys.modules, "torch", DummyTorch())

        settings = MagicMock()
        settings.force_cpu = True
        settings.cuda_device = 0
        settings.qwen3_model_name = "dummy"
        settings.qwen3_model_path = Path("assets/qwen3_weights/12hz-base")

        monkeypatch.setattr("src.model.adapters.qwen3.get_settings", lambda: settings)

        adapter = Qwen3Adapter()

        def fake_do_load() -> None:
            adapter._model = object()
            adapter._processor = object()
            # Mock actual voices (0.6B model has no builtin speakers)
            adapter._actual_voices = ()

        monkeypatch.setattr(adapter, "_do_load", fake_do_load)
        # Mock voice cloning since builtin voices are not available
        monkeypatch.setattr(adapter, "_synthesize_with_clone", lambda _: np.zeros(24000, dtype=np.float32))

        adapter.load()

        # Test voice cloning mode (model doesn't have builtin speakers)
        params = SynthesisParams(
            text="hello",
            language="en",
            voice=VoiceConfig(
                voice_id="custom_voice",
                display_name="Custom Voice",
                reference_audio_path=Path("test_audio.wav"),
                reference_text="test",
            ),
        )
        result = adapter.synthesize(params)

        assert result.sample_rate == 24000
        assert result.duration_seconds == 1.0
        assert len(result.audio_data) == 24000

    def test_do_load_uses_local_loader(self, monkeypatch: Any) -> None:
        """Adapter loads model and processor via local loader."""
        import importlib.machinery
        import sys
        from types import ModuleType

        class DummyCuda:
            @staticmethod
            def is_available() -> bool:
                return False

        dummy_torch = ModuleType("torch")
        dummy_torch.cuda = DummyCuda()
        dummy_torch.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None)
        monkeypatch.setitem(sys.modules, "torch", dummy_torch)

        dummy_transformers = ModuleType("transformers")
        dummy_transformers.__spec__ = importlib.machinery.ModuleSpec(
            "transformers", loader=None
        )
        monkeypatch.setitem(sys.modules, "transformers", dummy_transformers)

        loader_module = ModuleType("assets.qwen3.loader")

        class DummyLoader:
            def __init__(self, path: Path) -> None:
                self.path = path

            def load_model(self, device: str) -> dict[str, object]:
                return {"device": device, "path": self.path}

            def load_processor(self) -> str:
                return "processor"

        loader_module.LocalQwen3TTSLoader = DummyLoader
        monkeypatch.setitem(sys.modules, "assets.qwen3.loader", loader_module)

        settings = MagicMock()
        settings.force_cpu = True
        settings.cuda_device = 0
        settings.qwen3_model_path = Path("assets/qwen3_weights/12hz-base")

        monkeypatch.setattr("src.model.adapters.qwen3.get_settings", lambda: settings)

        adapter = Qwen3Adapter()
        adapter._do_load()

        assert adapter._processor == "processor"
        assert adapter._model["path"] == settings.qwen3_model_path
