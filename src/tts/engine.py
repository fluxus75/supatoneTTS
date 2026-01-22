"""TTS synthesis engine wrapping supertonic.

This module provides the TTSEngine class for text-to-speech synthesis,
wrapping the supertonic TTS library with additional features like
validation, file output, and API schema integration.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from src.api.schemas import SynthesizeRequest
from src.config import get_settings
from src.exceptions import InvalidVoiceError, ModelError, TextTooLongError
from src.model.loader import get_model_loader

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SynthesisOptions:
    """Immutable options for TTS synthesis.

    Attributes:
        voice: Voice style name (e.g., "F1", "M1").
        speed: Speech speed multiplier (0.5-2.0, default 1.0).
        total_steps: Quality level for synthesis (2-15, default 5).
            Higher values produce better quality but take longer.
    """

    voice: str = "F1"
    speed: float = 1.0
    total_steps: int = 5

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

    This class wraps the supertonic TTS library and provides:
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
        self._loader = get_model_loader()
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

    def _validate_voice(self, voice: str) -> str:
        """Validate voice style name.

        Args:
            voice: Voice style name to validate.

        Returns:
            Normalized voice name (uppercase).

        Raises:
            InvalidVoiceError: If voice is not available.
        """
        voice = voice.upper()
        available = self._loader.available_voices

        if voice not in available:
            raise InvalidVoiceError(voice=voice, available_voices=available)

        return voice

    def synthesize(self, text: str, options: SynthesisOptions | None = None) -> SynthesisResult:
        """Synthesize text to audio.

        Args:
            text: Text to synthesize.
            options: Synthesis options (voice, speed, quality).
                    Uses defaults if not provided.

        Returns:
            SynthesisResult containing audio data and metadata.

        Raises:
            ModelError: If model is not loaded.
            TextTooLongError: If text exceeds maximum length.
            InvalidVoiceError: If voice style is not available.
        """
        if not self._loader.is_loaded:
            raise ModelError("TTS model not loaded. Call loader.load() first.")

        options = options or SynthesisOptions()

        # Validate inputs
        text = self._validate_text(text)
        voice = self._validate_voice(options.voice)

        logger.debug(
            f"Synthesizing text ({len(text)} chars) with voice={voice}, "
            f"speed={options.speed}, steps={options.total_steps}"
        )

        start_time = time.perf_counter()

        try:
            tts = self._loader.get_tts()
            style = tts.get_voice_style(voice)

            audio, _timestamps = tts.synthesize(
                text=text,
                voice_style=style,
                total_steps=options.total_steps,
                speed=options.speed,
            )

            # Audio from supertonic is shape (1, samples), flatten to (samples,)
            if audio.ndim == 2:
                audio = audio.squeeze(0)

            duration = len(audio) / tts.sample_rate
            elapsed = time.perf_counter() - start_time

            logger.info(
                f"Synthesized {duration:.2f}s audio in {elapsed:.2f}s "
                f"(RTF: {elapsed/duration:.2f}x)"
            )

            return SynthesisResult(
                audio_data=audio.astype(np.float32),
                sample_rate=tts.sample_rate,
                duration_seconds=duration,
                file_path=None,
            )

        except (InvalidVoiceError, TextTooLongError, ModelError):
            raise
        except Exception as e:
            raise ModelError(f"Synthesis failed: {e}") from e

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
        result = self.synthesize(text, options)
        output_path = Path(output_path)

        # Ensure parent directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            tts = self._loader.get_tts()
            # supertonic expects shape (1, samples) for save_audio
            audio_2d = result.audio_data.reshape(1, -1)
            tts.save_audio(audio_2d, str(output_path))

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

        Raises:
            ModelError: If model is not loaded.
            TextTooLongError: If text exceeds maximum length.
            InvalidVoiceError: If voice style is not available.
        """
        options = SynthesisOptions(
            voice=request.voice,
            speed=request.speed,
            total_steps=5,  # Default quality
        )

        return self.synthesize(request.text, options)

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
