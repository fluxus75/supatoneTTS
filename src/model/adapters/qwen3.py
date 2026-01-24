"""Qwen3-TTS PyTorch adapter (optional dependency)."""

from __future__ import annotations

import logging
from typing import Any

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

logger = logging.getLogger(__name__)


class Qwen3Adapter(BaseTTSAdapter):
    """Adapter for Qwen3-TTS (GPU preferred)."""

    SUPPORTED_LANGUAGES = (
        "ko",
        "en",
        "zh",
        "ja",
        "de",
        "fr",
        "ru",
        "pt",
        "es",
        "it",
    )
    SAMPLE_RATE = 24000
    BUILTIN_VOICES = (
        "Ryan",
        "Lucy",
        "Sarah",
        "Oliver",
        "Emma",
        "Alex",
        "Bella",
        "Charlie",
        "Diana",
        "Eric",
    )

    def __init__(self) -> None:
        super().__init__()
        self._settings = get_settings()
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"

    def _build_capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            model_type=ModelType.QWEN3,
            supported_languages=self.SUPPORTED_LANGUAGES,
            supported_voices=self.BUILTIN_VOICES,
            supports_voice_cloning=True,
            requires_gpu=True,
            sample_rate=self.SAMPLE_RATE,
            max_text_length=5000,
        )

    def _do_load(self) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "Qwen3 requires 'transformers' and 'torch'. "
                "Install with: pip install transformers torch"
            ) from exc

        if self._settings.force_cpu:
            self._device = "cpu"
        elif torch.cuda.is_available():
            self._device = f"cuda:{self._settings.cuda_device}"
        else:
            self._device = "cpu"
            logger.warning("CUDA not available, using CPU for Qwen3")

        model_name = self._settings.qwen3_model_name
        logger.info("Loading Qwen3 model: %s on %s", model_name, self._device)

        processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=self._settings.trust_remote_code,
        )
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=self._settings.trust_remote_code,
        )

        if hasattr(model, "to"):
            model = model.to(self._device)

        self._processor = processor
        self._model = model

        logger.info("Qwen3 model loaded on %s", self._device)

    def _do_unload(self) -> None:
        self._model = None
        self._processor = None

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _do_synthesize(self, params: SynthesisParams) -> SynthesisOutput:
        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded")

        import torch

        if params.voice.reference_audio_path:
            audio = self._synthesize_with_clone(params)
        else:
            audio = self._synthesize_builtin(params)

        if isinstance(audio, torch.Tensor):
            audio = audio.cpu().numpy()

        if audio.ndim > 1:
            audio = audio.squeeze()

        duration = len(audio) / self.SAMPLE_RATE

        return SynthesisOutput(
            audio_data=audio.astype(np.float32),
            sample_rate=self.SAMPLE_RATE,
            duration_seconds=duration,
        )

    def _synthesize_builtin(self, params: SynthesisParams) -> Any:
        import torch

        inputs = self._processor(
            text=params.text,
            voice=params.voice.voice_id,
            language=params.language,
            return_tensors="pt",
        )
        if hasattr(inputs, "to"):
            inputs = inputs.to(self._device)

        with torch.no_grad():
            outputs = self._model.generate(**inputs)

        return outputs.audio

    def _synthesize_with_clone(self, params: SynthesisParams) -> Any:
        import torch
        import soundfile as sf

        ref_audio, _ref_sr = sf.read(str(params.voice.reference_audio_path))

        inputs = self._processor(
            text=params.text,
            reference_audio=ref_audio,
            reference_text=params.voice.reference_text,
            language=params.language,
            return_tensors="pt",
        )
        if hasattr(inputs, "to"):
            inputs = inputs.to(self._device)

        with torch.no_grad():
            outputs = self._model.generate(**inputs)

        return outputs.audio

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        return tuple(
            VoiceConfig(
                voice_id=voice,
                display_name=voice,
            )
            for voice in self.BUILTIN_VOICES
        )
