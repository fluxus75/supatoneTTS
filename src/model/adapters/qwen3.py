"""Qwen3-TTS PyTorch adapter (optional dependency)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.config import get_settings
from src.exceptions import InvalidLanguageError, InvalidVoiceError, ModelError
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
    # Note: Qwen3-TTS-12Hz-0.6B-Base doesn't have builtin speakers
    # Use voice cloning (reference_audio) for custom voices
    BUILTIN_VOICES = ()
    LANGUAGE_NAME_MAP = {
        "ko": "korean",
        "en": "english",
        "zh": "chinese",
        "ja": "japanese",
        "de": "german",
        "fr": "french",
        "ru": "russian",
        "pt": "portuguese",
        "es": "spanish",
        "it": "italian",
    }

    def __init__(self) -> None:
        super().__init__()
        self._settings = get_settings()
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"
        self._actual_voices: tuple[str, ...] | None = None

    def _build_capabilities(self) -> ModelCapabilities:
        # Use actual voices from model config if available, otherwise fallback to builtin
        voices = self._actual_voices if self._actual_voices else self.BUILTIN_VOICES
        return ModelCapabilities(
            model_type=ModelType.QWEN3,
            supported_languages=self.SUPPORTED_LANGUAGES,
            supported_voices=voices,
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
        model_path = self._settings.qwen3_model_path

        try:
            from assets.qwen3.loader import LocalQwen3TTSLoader
        except ImportError as exc:
            raise ImportError(
                "Failed to import Qwen3 loader from assets/qwen3. "
                "Ensure assets/qwen3/loader.py exists."
            ) from exc

        try:
            loader = LocalQwen3TTSLoader(model_path)
            self._model = loader.load_model(device=self._device)
            self._processor = loader.load_processor()

            # Extract actual supported voices from model config
            if hasattr(self._model, "config") and hasattr(self._model.config, "talker_config"):
                talker_config = self._model.config.talker_config
                if hasattr(talker_config, "spk_id") and talker_config.spk_id:
                    # spk_id is a dict with speaker names as keys
                    actual_voices = tuple(sorted(talker_config.spk_id.keys()))
                    self._actual_voices = tuple(v.capitalize() for v in actual_voices)
                    logger.info("Qwen3 supported voices: %s", self._actual_voices)
                else:
                    # Model doesn't have predefined speakers; only voice cloning supported
                    logger.warning(
                        "Qwen3 model does not have builtin speakers. "
                        "Use voice cloning with reference_audio instead."
                    )
                    self._actual_voices = ()  # Empty tuple means no builtin voices

            logger.info("Qwen3 model loaded from local filesystem on %s", self._device)
        except Exception as exc:
            raise ModelError(
                f"Failed to load Qwen3 model from local path '{model_path}'. "
                f"Check: 1) Path exists, 2) Model weights present, "
                f"3) Run setup: python scripts/setup_qwen3.py. "
                f"Error: {exc}",
                model_name="qwen3",
            ) from exc

    def _normalize_voice_id(self, voice_id: str) -> str:
        """Normalize voice_id to match Qwen3 case-sensitive voice names.

        Tries exact match first, then case-insensitive match for actual/builtin voices.
        """
        voices = self._actual_voices if self._actual_voices else self.BUILTIN_VOICES

        if voice_id in voices:
            return voice_id  # Exact match

        # Try case-insensitive match
        normalized = next(
            (v for v in voices if v.lower() == voice_id.lower()),
            None,
        )
        return normalized if normalized else voice_id

    def _validate_params(self, params: SynthesisParams) -> None:
        """Validate synthesis parameters against capabilities."""
        capabilities = self.capabilities

        if params.language not in capabilities.supported_languages:
            raise InvalidLanguageError(
                language=params.language,
                available_languages=list(capabilities.supported_languages),
            )

        voice_id = params.voice.voice_id
        # Try to normalize voice_id for case-insensitive match
        normalized_voice_id = self._normalize_voice_id(voice_id)

        if normalized_voice_id not in capabilities.supported_voices:
            # Not a builtin voice, check if voice cloning is available
            if not (
                capabilities.supports_voice_cloning
                and params.voice.reference_audio_path is not None
            ):
                raise InvalidVoiceError(
                    voice=voice_id,
                    available_voices=list(capabilities.supported_voices),
                )

    def _determine_device(self, torch: Any) -> str:
        """Determine the device to use for model inference."""
        if self._settings.force_cpu:
            return "cpu"
        if torch.cuda.is_available():
            return f"cuda:{self._settings.cuda_device}"
        logger.warning("CUDA not available, using CPU for Qwen3")
        return "cpu"

    def _do_unload(self) -> None:
        self._model = None
        self._processor = None

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _map_language(self, language: str) -> str:
        return self.LANGUAGE_NAME_MAP.get(language, language)

    def _build_assistant_text(self, text: str) -> str:
        return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def _build_ref_text(self, text: str) -> str:
        return f"<|im_start|>assistant\n{text}<|im_end|>\n"

    def _tokenize_texts(self, texts: list[str]) -> list[Any]:
        input_ids = []
        for text in texts:
            inputs = self._processor(text=text, return_tensors="pt", padding=True)
            input_id = inputs["input_ids"].to(self._device)
            input_id = input_id.unsqueeze(0) if input_id.dim() == 1 else input_id
            input_ids.append(input_id)
        return input_ids

    def _decode_audio(self, talker_codes_list: list[Any]) -> Any:
        speech_tokenizer = getattr(self._model, "speech_tokenizer", None)
        if speech_tokenizer is None:
            raise RuntimeError("Speech tokenizer not loaded for Qwen3 model")

        wavs, _sr = speech_tokenizer.decode(
            [{"audio_codes": codes} for codes in talker_codes_list]
        )
        return wavs[0]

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

        input_ids = self._tokenize_texts([self._build_assistant_text(params.text)])
        languages = [self._map_language(params.language)]
        # Normalize voice_id for case-insensitive match (e.g., "ryan" -> "Ryan")
        normalized_voice_id = self._normalize_voice_id(params.voice.voice_id)
        speakers = [normalized_voice_id]

        with torch.no_grad():
            talker_codes_list, _ = self._model.generate(
                input_ids=input_ids,
                languages=languages,
                speakers=speakers,
            )

        return self._decode_audio(talker_codes_list)

    def _synthesize_with_clone(self, params: SynthesisParams) -> Any:
        import torch
        import soundfile as sf

        ref_audio, ref_sr = sf.read(str(params.voice.reference_audio_path))
        if ref_audio.ndim > 1:
            ref_audio = ref_audio.mean(axis=-1)

        x_vector_only_mode = not params.voice.reference_text
        if not x_vector_only_mode and not params.voice.reference_text:
            raise ValueError("reference_text is required for ICL voice cloning")

        speech_tokenizer = getattr(self._model, "speech_tokenizer", None)
        if speech_tokenizer is None:
            raise RuntimeError("Speech tokenizer not loaded for Qwen3 model")

        ref_code = None
        if not x_vector_only_mode:
            enc = speech_tokenizer.encode(ref_audio.astype(float), sr=ref_sr)
            ref_code = enc.audio_codes[0]

        speaker_sr = getattr(self._model, "speaker_encoder_sample_rate", self.SAMPLE_RATE)
        if ref_sr != speaker_sr:
            try:
                import librosa
            except ImportError as exc:
                raise ImportError("librosa is required for voice clone resampling") from exc
            ref_audio = librosa.resample(
                y=ref_audio.astype(float),
                orig_sr=int(ref_sr),
                target_sr=int(speaker_sr),
            )

        speaker_embed = self._model.extract_speaker_embedding(
            audio=ref_audio.astype(float),
            sr=int(speaker_sr),
        )

        voice_clone_prompt = {
            "ref_code": [ref_code],
            "ref_spk_embedding": [speaker_embed],
            "x_vector_only_mode": [x_vector_only_mode],
            "icl_mode": [not x_vector_only_mode],
        }

        input_ids = self._tokenize_texts([self._build_assistant_text(params.text)])
        ref_ids = None
        if params.voice.reference_text and not x_vector_only_mode:
            ref_ids = [
                self._tokenize_texts(
                    [self._build_ref_text(params.voice.reference_text)]
                )[0]
            ]

        languages = [self._map_language(params.language)]

        with torch.no_grad():
            talker_codes_list, _ = self._model.generate(
                input_ids=input_ids,
                ref_ids=ref_ids,
                voice_clone_prompt=voice_clone_prompt,
                languages=languages,
            )

        codes_for_decode = []
        for codes in talker_codes_list:
            if ref_code is not None:
                codes_for_decode.append(torch.cat([ref_code.to(codes.device), codes], dim=0))
            else:
                codes_for_decode.append(codes)

        wavs, _sr = speech_tokenizer.decode(
            [{"audio_codes": codes} for codes in codes_for_decode]
        )

        if ref_code is not None:
            ref_len = int(ref_code.shape[0])
            total_len = int(codes_for_decode[0].shape[0])
            cut = int(ref_len / max(total_len, 1) * wavs[0].shape[0])
            return wavs[0][cut:]

        return wavs[0]

    def get_voices(self) -> tuple[VoiceConfig, ...]:
        """Return available voices for Qwen3 model.

        Note: Qwen3-TTS-12Hz-0.6B-Base doesn't have builtin speakers.
        Use voice cloning with reference_audio for custom voices.
        """
        voices = self._actual_voices if self._actual_voices else self.BUILTIN_VOICES
        return tuple(
            VoiceConfig(
                voice_id=voice,
                display_name=voice,
            )
            for voice in voices
        )
