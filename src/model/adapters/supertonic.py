"""Supertonic ONNX TTS adapter."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from src.config import get_settings
from src.model.adapters.base import BaseTTSAdapter
from src.model.interfaces import (
    ModelCapabilities,
    ModelType,
    SynthesisOutput,
    SynthesisParams,
    VoiceConfig,
)
if TYPE_CHECKING:
    from src.model.onnx_tts import Style, TextToSpeech

logger = logging.getLogger(__name__)


def load_text_to_speech(model_dir: str) -> "TextToSpeech":
    """Lazy import to avoid heavy dependencies at module import time."""
    from src.model.onnx_tts import load_text_to_speech as _load_text_to_speech

    return _load_text_to_speech(model_dir)


def load_voice_style(paths: list[str]) -> "Style":
    """Lazy import to avoid heavy dependencies at module import time."""
    from src.model.onnx_tts import load_voice_style as _load_voice_style

    return _load_voice_style(paths)


class SupertonicAdapter(BaseTTSAdapter):
    """Adapter for the Supertonic ONNX TTS model."""

    SUPPORTED_LANGUAGES = ("en", "ko", "es", "pt", "fr")
    SAMPLE_RATE = 44100

    def __init__(self) -> None:
        super().__init__()
        self._settings = get_settings()
        self._tts: TextToSpeech | None = None
        self._voice_styles: dict[str, Style] = {}

    def _build_capabilities(self) -> ModelCapabilities:
        voices = self._get_available_voice_ids()
        return ModelCapabilities(
            model_type=ModelType.SUPERTONIC,
            supported_languages=self.SUPPORTED_LANGUAGES,
            supported_voices=voices,
            supports_voice_cloning=False,
            requires_gpu=False,
            sample_rate=self.SAMPLE_RATE,
            max_text_length=5000,
        )

    def _get_available_voice_ids(self) -> tuple[str, ...]:
        voice_styles_path = self._settings.voice_styles_path
        if voice_styles_path.exists():
            voices = tuple(sorted(p.stem.upper() for p in voice_styles_path.glob("*.json")))
            return voices
        return ()

    def _do_load(self) -> None:
        onnx_dir = self._settings.model_path / "onnx"
        self._tts = load_text_to_speech(str(onnx_dir))

        voice_styles_path = self._settings.voice_styles_path
        if not voice_styles_path.exists():
            logger.warning("Voice styles path does not exist: %s", voice_styles_path)
            return

        voice_styles: dict[str, Style] = {}
        for voice_file in voice_styles_path.glob("*.json"):
            voice_name = voice_file.stem.upper()
            style = load_voice_style([str(voice_file)])
            voice_styles[voice_name] = style
            logger.debug("Loaded voice style: %s", voice_name)

        self._voice_styles = voice_styles

    def _do_unload(self) -> None:
        self._tts = None
        self._voice_styles = {}

    def _do_synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        if self._tts is None:
            raise RuntimeError("Model not loaded")

        voice_id = params.voice.voice_id.upper()
        style = self._voice_styles[voice_id]

        speed = params.speed
        if params.language == "en":
            speed *= 1.05

        audio, duration = self._tts(
            text=params.text,
            lang=params.language,
            style=style,
            total_step=params.quality_steps,
            speed=speed,
        )

        if audio.ndim == 2:
            audio = audio.squeeze(0)

        if isinstance(duration, np.ndarray):
            duration = float(duration.item())

        actual_samples = int(duration * self.SAMPLE_RATE)
        audio = audio[:actual_samples]

        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio * (0.9 / peak)

        return SynthesisOutput(
            audio_data=audio.astype(np.float32),
            sample_rate=self.SAMPLE_RATE,
            duration_seconds=duration,
        )

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        return tuple(
            VoiceConfig(
                voice_id=voice_id,
                display_name=voice_id,
            )
            for voice_id in sorted(self._voice_styles.keys())
        )
