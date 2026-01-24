"""TTS synthesis engine using direct ONNX inference.

This module provides the TTSEngine class for text-to-speech synthesis,
using the v2.0.0 direct ONNX approach with additional features like
validation, file output, and API schema integration.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.api.schemas import SynthesizeRequest
from src.config import get_settings
from src.exceptions import (
    InvalidLanguageError,
    InvalidVoiceError,
    ModelError,
    TextTooLongError,
)
from src.model.interfaces import ModelType, SynthesisParams, VoiceConfig
from src.model.registry import get_model_registry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SynthesisOptions:
    """Immutable options for TTS synthesis.

    Attributes:
        voice: Voice style name (e.g., "F1", "M1").
        speed: Speech speed multiplier (0.5-2.0, default 1.0).
        total_steps: Quality level for synthesis (2-15, default 5).
            Higher values produce better quality but take longer.
        language: Language code (model-specific). Default is "ko".
    """

    voice: str = "F1"
    speed: float = 1.0
    total_steps: int = 5
    language: str = "ko"

    def __post_init__(self) -> None:
        """Validate options after initialization."""
        if not 0.5 <= self.speed <= 2.0:
            object.__setattr__(self, "speed", max(0.5, min(2.0, self.speed)))
        if not 2 <= self.total_steps <= 15:
            object.__setattr__(self, "total_steps", max(2, min(15, self.total_steps)))


@dataclass(frozen=True)
class SynthesisResult:
    """Immutable result of TTS synthesis.

    Attributes:
        audio_data: Raw audio samples as float32 numpy array, shape (samples,).
        sample_rate: Audio sample rate in Hz (typically 44100).
        duration_seconds: Audio duration in seconds.
        file_path: Path to saved audio file, if saved to disk.
    """

    audio_data: NDArray[np.float32]
    sample_rate: int
    duration_seconds: float
    file_path: Path | None = None


class TTSEngine:
    """TTS synthesis engine providing synthesis capabilities.

    This class wraps the v2.0.0 direct ONNX TTS and provides:
    - Text validation (length limits)
    - Voice style validation
    - Synthesis to numpy arrays
    - Synthesis to WAV files
    - Integration with API request schemas

    Usage:
        engine = get_tts_engine()
        result = engine.synthesize("Hello, world!", SynthesisOptions(voice="F1"))
        print(f"Generated {result.duration_seconds:.2f}s of audio")
    """

    def __init__(self) -> None:
        """Initialize the TTS engine."""
        self._registry = get_model_registry()
        self._settings = get_settings()

    def _validate_text(self, text: str) -> str:
        """Validate and normalize input text.

        Args:
            text: Input text to validate.

        Returns:
            Normalized text (stripped whitespace).

        Raises:
            TextTooLongError: If text exceeds maximum length.
        """
        text = text.strip()
        max_length = self._settings.max_text_length

        if len(text) > max_length:
            raise TextTooLongError(length=len(text), max_length=max_length)

        return text

    def synthesize(
        self,
        text: str,
        options: SynthesisOptions | None = None,
        model: ModelType | str | None = None,
    ) -> SynthesisResult:
        """Synthesize text to audio.

        Args:
            text: Text to synthesize.
            options: Synthesis options (voice, speed, quality, language).
                    Uses defaults if not provided.
            model: Model selection override.

        Returns:
            SynthesisResult containing audio data and metadata.

        Raises:
            ModelError: If model activation or synthesis fails.
            TextTooLongError: If text exceeds maximum length.
            InvalidVoiceError: If voice style is not available.
            InvalidLanguageError: If language is not supported.
        """
        options = options or SynthesisOptions()
        text = self._validate_text(text)

        try:
            if model is None:
                model_type = ModelType(self._settings.default_model)
            elif isinstance(model, str):
                model_type = ModelType(model)
            else:
                model_type = model

            adapter = self._registry.activate_model(model_type)

            voice_config = VoiceConfig(
                voice_id=options.voice,
                display_name=options.voice,
            )
            params = SynthesisParams(
                text=text,
                language=options.language,
                voice=voice_config,
                speed=options.speed,
                quality_steps=options.total_steps,
            )
            output = adapter.synthesize(params)

            return SynthesisResult(
                audio_data=output.audio_data.astype(np.float32),
                sample_rate=output.sample_rate,
                duration_seconds=output.duration_seconds,
                file_path=None,
            )

        except (InvalidVoiceError, InvalidLanguageError, TextTooLongError, ModelError):
            raise
        except Exception as exc:
            raise ModelError(f"Synthesis failed: {exc}") from exc

    def synthesize_to_file(
        self,
        text: str,
        output_path: Path | str,
        options: SynthesisOptions | None = None,
    ) -> SynthesisResult:
        """Synthesize text and save to WAV file.

        Args:
            text: Text to synthesize.
            output_path: Path for output WAV file.
            options: Synthesis options.

        Returns:
            SynthesisResult with file_path set.

        Raises:
            ModelError: If model is not loaded or saving fails.
            TextTooLongError: If text exceeds maximum length.
            InvalidVoiceError: If voice style is not available.
        """
        import soundfile as sf

        result = self.synthesize(text, options)
        output_path = Path(output_path)

        # Ensure parent directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            sf.write(str(output_path), result.audio_data, result.sample_rate)
            logger.info(f"Saved audio to {output_path}")

            return SynthesisResult(
                audio_data=result.audio_data,
                sample_rate=result.sample_rate,
                duration_seconds=result.duration_seconds,
                file_path=output_path,
            )

        except Exception as e:
            raise ModelError(f"Failed to save audio: {e}") from e

    def synthesize_from_request(
        self, request: SynthesizeRequest
    ) -> SynthesisResult:
        """Synthesize from API request schema.

        Args:
            request: SynthesizeRequest from API endpoint.

        Returns:
            SynthesisResult containing synthesized audio.
        """
        options = SynthesisOptions(
            voice=request.voice,
            speed=request.speed,
            total_steps=request.total_steps,
            language=request.language,
        )

        return self.synthesize(request.text, options, model=request.model.value)

    def synthesize_to_output_dir(
        self,
        text: str,
        options: SynthesisOptions | None = None,
        filename: str | None = None,
    ) -> SynthesisResult:
        """Synthesize and save to the configured output directory.

        Args:
            text: Text to synthesize.
            options: Synthesis options.
            filename: Optional filename (without extension).
                     Auto-generates UUID-based name if not provided.

        Returns:
            SynthesisResult with file_path set.
        """
        if filename is None:
            filename = f"tts_{uuid.uuid4().hex[:8]}"

        output_path = self._settings.output_dir / f"{filename}.wav"

        return self.synthesize_to_file(text, output_path, options)


# Module-level singleton instance
_engine: TTSEngine | None = None


def get_tts_engine() -> TTSEngine:
    """Get the singleton TTSEngine instance.

    Returns:
        The global TTSEngine instance.
    """
    global _engine
    if _engine is None:
        _engine = TTSEngine()
    return _engine
