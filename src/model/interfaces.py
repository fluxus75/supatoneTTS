"""TTS model interface definitions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


class ModelType(str, Enum):
    """Supported TTS model types."""

    SUPERTONIC = "supertonic"
    QWEN3 = "qwen3"


@dataclass(frozen=True)
class ModelCapabilities:
    """Model capability metadata."""

    model_type: ModelType
    supported_languages: tuple[str, ...]
    supported_voices: tuple[str, ...]
    supports_voice_cloning: bool
    requires_gpu: bool
    sample_rate: int
    max_text_length: int = 5000


@dataclass(frozen=True)
class VoiceConfig:
    """Voice configuration details."""

    voice_id: str
    display_name: str
    reference_audio_path: Path | None = None
    reference_text: str | None = None
    voice_description: str | None = None


@dataclass(frozen=True)
class SynthesisParams:
    """Parameters for a synthesis request."""

    text: str
    language: str
    voice: VoiceConfig
    speed: float = 1.0
    quality_steps: int = 5


@dataclass(frozen=True)
class SynthesisOutput:
    """Output payload from a synthesis request."""

    audio_data: NDArray[np.float32]
    sample_rate: int
    duration_seconds: float


@runtime_checkable
class TTSModelProtocol(Protocol):
    """Protocol all TTS adapters must implement."""

    @property
    def capabilities(self) -> ModelCapabilities:
        """Return model capabilities."""
        ...

    @property
    def is_loaded(self) -> bool:
        """Return whether the model is loaded."""
        ...

    def load(self) -> None:
        """Load model resources."""
        ...

    def unload(self) -> None:
        """Unload model resources."""
        ...

    def synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        """Synthesize audio from text."""
        ...

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        """Return available voices."""
        ...
