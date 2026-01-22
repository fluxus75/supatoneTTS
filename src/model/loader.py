"""Thread-safe singleton model loader for supertonic TTS.

This module provides a singleton ModelLoader class that manages the lifecycle
of the supertonic TTS model instance.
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
    from supertonic import TTS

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
    """Thread-safe singleton managing supertonic TTS instance.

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

        self._tts: TTS | None = None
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
        """Load the TTS model.

        Args:
            auto_download: If True, download model from HuggingFace if not found.
                          Default is False for offline operation.

        Raises:
            ModelError: If model loading fails.
        """
        with self._model_lock:
            if self._tts is not None:
                logger.debug("TTS model already loaded")
                return

            try:
                from supertonic import TTS

                model_path = self._settings.model_path
                logger.info(f"Loading TTS model from {model_path}")

                self._tts = TTS(
                    model_dir=str(model_path),
                    auto_download=auto_download,
                )

                logger.info(
                    f"TTS model loaded successfully. "
                    f"Sample rate: {self._tts.sample_rate}, "
                    f"Voices: {self._tts.voice_style_names}"
                )

            except ImportError as e:
                raise ModelError(
                    "supertonic package not installed. Run: pip install supertonic"
                ) from e
            except FileNotFoundError as e:
                raise ModelError(
                    f"Model files not found at {self._settings.model_path}. "
                    "Ensure model files are downloaded or set auto_download=True."
                ) from e
            except Exception as e:
                raise ModelError(f"Failed to load TTS model: {e}") from e

    def warm_up(self, text: str = "Hello") -> float:
        """Warm up the model with a short synthesis.

        Performs a short synthesis to initialize internal caches and JIT compilation.

        Args:
            text: Short text for warmup synthesis.

        Returns:
            Duration of the warmup synthesis in seconds.

        Raises:
            ModelError: If model is not loaded.
        """
        if self._tts is None:
            raise ModelError("Model not loaded. Call load() first.")

        logger.info("Warming up TTS model...")
        start_time = time.perf_counter()

        try:
            style = self._tts.get_voice_style("F1")
            self._tts.synthesize(text, style, total_steps=2)
        except Exception as e:
            raise ModelError(f"Warmup failed: {e}") from e

        duration = time.perf_counter() - start_time
        logger.info(f"Warmup completed in {duration:.2f}s")
        return duration

    def unload(self) -> None:
        """Unload the TTS model and free resources."""
        with self._model_lock:
            if self._tts is not None:
                logger.info("Unloading TTS model")
                self._tts = None

    def get_tts(self) -> TTS:
        """Get the loaded TTS instance.

        Returns:
            The supertonic TTS instance.

        Raises:
            ModelError: If model is not loaded.
        """
        if self._tts is None:
            raise ModelError("Model not loaded. Call load() first.")
        return self._tts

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
        return self._tts.voice_style_names


def get_model_loader() -> ModelLoader:
    """Get the singleton ModelLoader instance.

    Returns:
        The global ModelLoader instance.
    """
    return ModelLoader()
