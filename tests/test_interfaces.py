"""Tests for TTS model interfaces."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from src.model.interfaces import (
    ModelCapabilities,
    ModelType,
    SynthesisOutput,
    SynthesisParams,
    TTSModelProtocol,
    VoiceConfig,
)


class DummyModel:
    """Minimal implementation for protocol checks."""

    def __init__(self) -> None:
        self._loaded = True

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=44100,
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        audio = np.zeros(4, dtype=np.float32)
        return SynthesisOutput(audio_data=audio, sample_rate=44100, duration_seconds=0.1)

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        return (VoiceConfig(voice_id="F1", display_name="F1"),)


class TestModelType:
    """Tests for ModelType enum."""

    def test_has_expected_values(self) -> None:
        """ModelType defines required model identifiers."""
        assert ModelType.SUPERTONIC.value == "supertonic"
        assert ModelType.QWEN3.value == "qwen3"


class TestModelCapabilities:
    """Tests for ModelCapabilities dataclass."""

    def test_is_frozen(self) -> None:
        """ModelCapabilities is immutable."""
        caps = ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=("en",),
            supported_voices=("F1",),
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=44100,
        )
        with pytest.raises(FrozenInstanceError):
            caps.sample_rate = 22050  # type: ignore[misc]


class TestVoiceConfig:
    """Tests for VoiceConfig defaults."""

    def test_optional_fields_default_to_none(self) -> None:
        """VoiceConfig optional attributes default to None."""
        voice = VoiceConfig(voice_id="F1", display_name="F1")
        assert voice.reference_audio_path is None
        assert voice.reference_text is None
        assert voice.voice_description is None


class TestTTSModelProtocol:
    """Tests for TTSModelProtocol runtime check."""

    def test_runtime_checkable(self) -> None:
        """Protocol supports isinstance checks."""
        dummy = DummyModel()
        assert isinstance(dummy, TTSModelProtocol)
