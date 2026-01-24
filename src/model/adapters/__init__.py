"""TTS model adapters package."""

from src.model.adapters.base import BaseTTSAdapter
from src.model.adapters.supertonic import SupertonicAdapter

__all__ = ["BaseTTSAdapter", "SupertonicAdapter"]

try:
    from src.model.adapters.qwen3 import Qwen3Adapter

    __all__.append(Qwen3Adapter.__name__)
except ImportError:
    pass
