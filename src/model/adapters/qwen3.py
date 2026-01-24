"""Qwen3-TTS PyTorch adapter (optional dependency)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config import get_settings
from src.exceptions import ModelError
from src.model.adapters.base import BaseTTSAdapter
from src.model.interfaces import (
    ModelCapabilities,
    ModelType,
    SynthesisOutput,
    SynthesisParams,
    VoiceConfig,
)

if TYPE_CHECKING:
    from transformers import AutoModel, AutoProcessor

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
        except ImportError as exc:
            raise ImportError(
                "Qwen3 requires 'torch'. Install with: uv add torch"
            ) from exc

        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Qwen3 requires 'transformers'. Install with: uv add transformers"
            ) from exc

        self._device = self._determine_device(torch)
        model_name = self._settings.qwen3_model_name
        model_path = self._settings.qwen3_model_path

        self._processor, self._model = self._load_model(model_path, model_name)

        if hasattr(self._model, "to"):
            self._model = self._model.to(self._device)

        logger.info("Qwen3 model loaded on %s", self._device)

    def _determine_device(self, torch: Any) -> str:
        """Determine the device to use for model inference."""
        if self._settings.force_cpu:
            return "cpu"
        if torch.cuda.is_available():
            return f"cuda:{self._settings.cuda_device}"
        logger.warning("CUDA not available, using CPU for Qwen3")
        return "cpu"

    def _load_model(
        self, local_path: Path, hf_model_name: str
    ) -> tuple[Any, Any]:
        """Load model from local path or HuggingFace with fallback."""
        from transformers import AutoModel, AutoProcessor

        if local_path.exists():
            logger.info("Attempting to load Qwen3 from local path: %s", local_path)
            try:
                return self._load_from_path(str(local_path), local_files_only=True)
            except (OSError, ValueError, RuntimeError) as e:
                # Catch specific exceptions: missing files, corrupt data, model errors
                logger.warning(
                    "Local model at '%s' failed to load (Error: %s). "
                    "Falling back to HuggingFace: %s",
                    local_path,
                    e,
                    hf_model_name,
                )
        else:
            logger.info("Local model path not found: %s. Will try HuggingFace.", local_path)

        return self._load_from_huggingface(hf_model_name)

    def _load_from_path(
        self, path: str, local_files_only: bool = False
    ) -> tuple[Any, Any]:
        """Load processor and model from a path."""
        from transformers import AutoModel, AutoProcessor

        # Qwen3 uses custom architecture (qwen3_tts) which requires trust_remote_code=True
        # This applies to both local and remote models
        trust_code = self._settings.trust_remote_code or local_files_only

        if local_files_only and not self._settings.trust_remote_code:
            logger.warning(
                "Loading Qwen3 model from local path requires trust_remote_code=True "
                "for custom architecture support"
            )

        processor = AutoProcessor.from_pretrained(
            path,
            trust_remote_code=trust_code,
            local_files_only=local_files_only,
        )
        model = AutoModel.from_pretrained(
            path,
            trust_remote_code=trust_code,
            local_files_only=local_files_only,
        )
        return processor, model

    def _load_from_huggingface(self, model_name: str) -> tuple[Any, Any]:
        """Load model from HuggingFace Hub."""
        logger.info("Loading Qwen3 from HuggingFace: %s", model_name)
        try:
            return self._load_from_path(model_name, local_files_only=False)
        except Exception as e:
            raise ModelError(
                f"Failed to load Qwen3 model '{model_name}' from HuggingFace. "
                f"Verify: 1) Network connection, 2) Model name is correct, "
                f"3) HF_TOKEN environment variable set for private models. "
                f"Original error: {e}",
                model_name=model_name,
            ) from e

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
