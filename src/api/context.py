"""Shared application context for API modules."""

from __future__ import annotations

from src.config import get_settings
from src.model.loader import get_model_loader
from src.model.registry import get_model_registry
from src.services.cleanup_scheduler import get_cleanup_scheduler
from src.services.task_manager import TaskManager
from src.tts.batch import get_batch_synthesizer
from src.tts.engine import get_tts_engine
from src.utils import get_audio_converter, get_text_processor

settings = get_settings()
model_loader = get_model_loader()
model_registry = get_model_registry()


tts_engine = get_tts_engine()
batch_synthesizer = get_batch_synthesizer()
audio_converter = get_audio_converter()
text_processor = get_text_processor()

task_manager = TaskManager()
cleanup_scheduler = get_cleanup_scheduler(task_manager)
