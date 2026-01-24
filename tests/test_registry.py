"""Tests for the model registry."""

from __future__ import annotations

import numpy as np
import pytest

from src.exceptions import ModelError
from src.model.adapters.base import BaseTTSAdapter
from src.model.interfaces import ModelCapabilities, ModelType, SynthesisOutput, SynthesisParams, VoiceConfig
from src.model.registry import ModelRegistry


class DummyAdapter(BaseTTSAdapter):
    """Adapter stub for registry tests."""

    def __init__(self, model_type: ModelType) -> None:
        super().__init__()
        self._model_type = model_type
        self.load_calls = 0
        self.unload_calls = 0

    def _build_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            model_type=self._model_type,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=22050,
        )

    def _do_load(self) -> None:
        self.load_calls += 1

    def _do_unload(self) -> None:
        self.unload_calls += 1

    def _do_synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        audio = np.zeros(1, dtype=np.float32)
        return SynthesisOutput(audio_data=audio, sample_rate=22050, duration_seconds=0.0)

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        return (VoiceConfig(voice_id="F1", display_name="F1"),)


@pytest.fixture(autouse=True)
def reset_registry_singleton() -> None:
    """Reset registry singleton between tests."""
    ModelRegistry._instance = None


def _build_registry() -> ModelRegistry:
    registry = ModelRegistry()
    registry.set_adapters(
        {
            ModelType.SUPERTONIC: DummyAdapter(ModelType.SUPERTONIC),
            ModelType.QWEN3: DummyAdapter(ModelType.QWEN3),
        }
    )
    return registry


class TestModelRegistrySingleton:
    """Tests for ModelRegistry singleton."""

    def test_singleton_returns_same_instance(self) -> None:
        """Registry should behave like singleton."""
        reg1 = ModelRegistry()
        reg2 = ModelRegistry()
        assert reg1 is reg2


class TestModelRegistryAdapters:
    """Tests for registry adapter handling."""

    def test_get_adapter_missing_model_raises(self) -> None:
        """Unknown models raise ModelError."""
        registry = ModelRegistry()
        registry.set_adapters(
            {
                ModelType.SUPERTONIC: DummyAdapter(ModelType.SUPERTONIC),
            }
        )

        with pytest.raises(ModelError):
            registry.get_adapter(ModelType.QWEN3)

    def test_activate_model_loads_adapter(self) -> None:
        """Activate should load model and mark active."""
        registry = _build_registry()

        adapter = registry.activate_model(ModelType.SUPERTONIC, exclusive=False)

        assert registry.active_model == ModelType.SUPERTONIC
        assert adapter.is_loaded is True
        assert adapter.load_calls == 1

    def test_exclusive_mode_unloads_previous(self) -> None:
        """Exclusive mode unloads previous active model."""
        registry = _build_registry()

        supertonic = registry.activate_model(ModelType.SUPERTONIC, exclusive=True)
        qwen = registry.activate_model(ModelType.QWEN3, exclusive=True)

        assert supertonic.is_loaded is False
        assert supertonic.unload_calls == 1
        assert qwen.is_loaded is True

    def test_deactivate_model_unloads(self) -> None:
        """Deactivate should unload the model if loaded."""
        registry = _build_registry()

        adapter = registry.activate_model(ModelType.SUPERTONIC, exclusive=True)
        registry.deactivate_model(ModelType.SUPERTONIC)

        assert adapter.is_loaded is False
        assert adapter.unload_calls == 1
