"""Base adapter for TTS models."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from src.exceptions import InvalidLanguageError, InvalidVoiceError
from src.model.interfaces import (
    ModelCapabilities,
    SynthesisOutput,
    SynthesisParams,
    VoiceConfig,
)

logger = logging.getLogger(__name__)


class BaseTTSAdapter(ABC):
    """Abstract base class for TTS adapters."""

    def __init__(self) -> None:
        self._loaded = False
        self._capabilities: ModelCapabilities | None = None

    @property
    def capabilities(self) -> ModelCapabilities:
        """Return model capability metadata."""
        if self._capabilities is None:
            self._capabilities = self._build_capabilities()
        return self._capabilities

    @property
    def is_loaded(self) -> bool:
        """Return whether the model is loaded."""
        return self._loaded

    def load(self) -> None:
        """Load model resources if not already loaded."""
        if self._loaded:
            logger.debug("%s already loaded", self.__class__.__name__)
            return

        logger.info("Loading %s...", self.__class__.__name__)
        self._do_load()
        self._loaded = True
        logger.info("%s loaded successfully", self.__class__.__name__)

    def unload(self) -> None:
        """Unload model resources if loaded."""
        if not self._loaded:
            return

        logger.info("Unloading %s...", self.__class__.__name__)
        self._do_unload()
        self._loaded = False
        logger.info("%s unloaded", self.__class__.__name__)

    def synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        """Synthesize audio from text."""
        if not self._loaded:
            raise RuntimeError(f"{self.__class__.__name__} not loaded")

        self._validate_params(params)
        return self._do_synthesize(params)

    def _validate_params(self, params: SynthesisParams) -> None:
        """Validate synthesis parameters against capabilities."""
        capabilities = self.capabilities

        if params.language not in capabilities.supported_languages:
            raise InvalidLanguageError(
                language=params.language,
                available_languages=list(capabilities.supported_languages),
            )

        if params.voice.voice_id not in capabilities.supported_voices:
            if not (
                capabilities.supports_voice_cloning
                and params.voice.reference_audio_path is not None
            ):
                raise InvalidVoiceError(
                    voice=params.voice.voice_id,
                    available_voices=list(capabilities.supported_voices),
                )

    @abstractmethod
    def _build_capabilities(self) -> ModelCapabilities:
        """Build capability metadata for the model."""
        ...

    @abstractmethod
    def _do_load(self) -> None:
        """Load model resources."""
        ...

    @abstractmethod
    def _do_unload(self) -> None:
        """Unload model resources."""
        ...

    @abstractmethod
    def _do_synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        """Synthesize audio using the underlying model."""
        ...

    @abstractmethod
    def get_voices(self) -> tuple[VoiceConfig, ...]:
        """Return available voice configurations."""
        ...
