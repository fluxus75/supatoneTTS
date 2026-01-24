"""Thread-safe singleton model loader for TTS using direct ONNX inference.

This module provides a singleton ModelLoader class that manages the lifecycle
of the TTS model instance using the v2.0.0 direct ONNX approach.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.config import get_settings
from src.exceptions import ModelError

if TYPE_CHECKING:
    from src.model.onnx_tts import Style, TextToSpeech

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SystemValidation:
    """Immutable validation result for system requirements.

    Attributes:
        ffmpeg_available: Whether ffmpeg is found in PATH.
        model_path_exists: Whether the model directory exists.
        onnx_files_exist: Whether required ONNX files are present.
        available_voices: Tuple of available voice style names.
        errors: Tuple of validation error messages.
    """

    ffmpeg_available: bool
    model_path_exists: bool
    onnx_files_exist: bool
    available_voices: tuple[str, ...]
    errors: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        """Check if all required components are available."""
        return (
            self.model_path_exists
            and self.onnx_files_exist
            and len(self.available_voices) > 0
            and len(self.errors) == 0
        )


class ModelLoader:
    """Thread-safe singleton managing TTS instance with direct ONNX inference.

    This class ensures only one TTS model is loaded at a time and provides
    thread-safe access to the model instance.

    Usage:
        loader = get_model_loader()
        validation = loader.validate_system()
        if validation.is_valid:
            loader.load()
            tts = loader.get_tts()
    """

    _instance: ModelLoader | None = None
    _lock = threading.Lock()

    def __new__(cls) -> ModelLoader:
        """Create singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        """Initialize the model loader."""
        if self._initialized:
            return

        self._tts: TextToSpeech | None = None
        self._voice_styles: dict[str, Style] = {}
        self._model_lock = threading.Lock()
        self._settings = get_settings()
        self._initialized = True

    def validate_system(self) -> SystemValidation:
        """Validate system requirements for TTS operation.

        Checks for:
        - ffmpeg availability (for audio format conversion)
        - Model directory existence
        - Required ONNX model files
        - Voice style files

        Returns:
            SystemValidation with validation results.
        """
        errors: list[str] = []

        # Check ffmpeg
        ffmpeg_available = shutil.which("ffmpeg") is not None
        if not ffmpeg_available:
            errors.append("ffmpeg not found in PATH - required for audio format conversion")

        # Check model path
        model_path = self._settings.model_path
        model_path_exists = model_path.exists()
        if not model_path_exists:
            errors.append(f"Model directory not found: {model_path}")

        # Check ONNX files
        onnx_dir = model_path / "onnx"
        required_files = [
            "duration_predictor.onnx",
            "text_encoder.onnx",
            "vector_estimator.onnx",
            "vocoder.onnx",
            "tts.json",
            "unicode_indexer.json",
        ]

        onnx_files_exist = all((onnx_dir / f).exists() for f in required_files)
        if model_path_exists and not onnx_files_exist:
            missing = [f for f in required_files if not (onnx_dir / f).exists()]
            errors.append(f"Missing ONNX files in {onnx_dir}: {missing}")

        # Check voice styles
        voice_styles_path = self._settings.voice_styles_path
        available_voices: tuple[str, ...] = ()
        if voice_styles_path.exists():
            available_voices = tuple(
                sorted(p.stem for p in voice_styles_path.glob("*.json"))
            )
        if len(available_voices) == 0:
            errors.append(f"No voice styles found in {voice_styles_path}")

        return SystemValidation(
            ffmpeg_available=ffmpeg_available,
            model_path_exists=model_path_exists,
            onnx_files_exist=onnx_files_exist,
            available_voices=available_voices,
            errors=tuple(errors),
        )

    def load(self, auto_download: bool = False) -> None:
        """Load the TTS model using direct ONNX inference.

        Args:
            auto_download: Not used in v2.0.0 approach (kept for API compatibility).

        Raises:
            ModelError: If model loading fails.
        """
        with self._model_lock:
            if self._tts is not None:
                logger.debug("TTS model already loaded")
                return

            try:
                from src.model.onnx_tts import load_text_to_speech, load_voice_style

                model_path = self._settings.model_path
                onnx_dir = model_path / "onnx"
                logger.info(f"Loading TTS model from {onnx_dir}")

                self._tts = load_text_to_speech(str(onnx_dir))

                # Pre-load all voice styles
                voice_styles_path = self._settings.voice_styles_path
                for voice_file in voice_styles_path.glob("*.json"):
                    voice_name = voice_file.stem.upper()
                    style = load_voice_style([str(voice_file)])
                    self._voice_styles[voice_name] = style
                    logger.debug(f"Loaded voice style: {voice_name}")

                logger.info(
                    f"TTS model loaded successfully. "
                    f"Sample rate: {self._tts.sample_rate}, "
                    f"Voices: {list(self._voice_styles.keys())}"
                )

            except FileNotFoundError as e:
                raise ModelError(
                    f"Model files not found at {self._settings.model_path}. "
                    "Ensure model files are downloaded."
                ) from e
            except Exception as e:
                raise ModelError(f"Failed to load TTS model: {e}") from e

    def warm_up(self, languages: list[str] | None = None) -> float:
        """Warm up the model with short multi-language synthesis."""
        if self._tts is None:
            raise ModelError("Model not loaded. Call load() first.")

        if languages is None:
            languages = ["en", "ko"]

        warmup_texts = {
            "en": "Hello world",
            "ko": "안녕하세요",
            "es": "Hola mundo",
            "pt": "Olá mundo",
            "fr": "Bonjour monde",
        }

        logger.info("Warming up TTS model for languages: %s", languages)
        start_time = time.perf_counter()

        style = self.get_voice_style("F1")

        for lang in languages:
            text = warmup_texts.get(lang, "Hello")
            try:
                self._tts(text, lang, style, total_step=2)
                logger.debug("Warmed up language: %s", lang)
            except Exception as e:
                logger.warning("Warmup failed for language %s: %s", lang, e)

        duration = time.perf_counter() - start_time
        logger.info(
            "Warmup completed in %.2fs for %d languages",
            duration,
            len(languages),
        )
        return duration

    def unload(self) -> None:
        """Unload the TTS model and free resources."""
        with self._model_lock:
            if self._tts is not None:
                logger.info("Unloading TTS model")
                self._tts = None
                self._voice_styles.clear()

    def get_tts(self) -> TextToSpeech:
        """Get the loaded TTS instance.

        Returns:
            The TextToSpeech instance.

        Raises:
            ModelError: If model is not loaded.
        """
        if self._tts is None:
            raise ModelError("Model not loaded. Call load() first.")
        return self._tts

    def get_voice_style(self, voice_name: str) -> Style:
        """Get a voice style by name.

        Args:
            voice_name: Name of the voice style (e.g., "F1", "M1").

        Returns:
            The Style object for the requested voice.

        Raises:
            ModelError: If model is not loaded or voice not found.
        """
        if self._tts is None:
            raise ModelError("Model not loaded. Call load() first.")

        voice_name = voice_name.upper()
        if voice_name not in self._voice_styles:
            raise ModelError(
                f"Voice style '{voice_name}' not found. "
                f"Available: {list(self._voice_styles.keys())}"
            )
        return self._voice_styles[voice_name]

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._tts is not None

    @property
    def sample_rate(self) -> int:
        """Get the model's sample rate.

        Returns:
            Sample rate in Hz (e.g., 44100).

        Raises:
            ModelError: If model is not loaded.
        """
        if self._tts is None:
            raise ModelError("Model not loaded. Call load() first.")
        return self._tts.sample_rate

    @property
    def available_voices(self) -> list[str]:
        """Get list of available voice styles.

        Returns:
            List of voice style names.

        Raises:
            ModelError: If model is not loaded.
        """
        if self._tts is None:
            raise ModelError("Model not loaded. Call load() first.")
        return list(self._voice_styles.keys())


def get_model_loader() -> ModelLoader:
    """Get the singleton ModelLoader instance.

    Returns:
        The global ModelLoader instance.
    """
    return ModelLoader()
