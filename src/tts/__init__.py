"""TTS synthesis module."""

from src.tts.batch import (
    BatchProgress,
    BatchResult,
    BatchSynthesizer,
    get_batch_synthesizer,
)
from src.tts.engine import (
    SynthesisOptions,
    SynthesisResult,
    TTSEngine,
    get_tts_engine,
)

__all__ = [
    # Engine
    "SynthesisOptions",
    "SynthesisResult",
    "TTSEngine",
    "get_tts_engine",
    # Batch
    "BatchProgress",
    "BatchResult",
    "BatchSynthesizer",
    "get_batch_synthesizer",
]
