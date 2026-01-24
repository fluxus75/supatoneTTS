"""Model registry for managing TTS adapters."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from src.config import get_settings
from src.exceptions import ModelError
from src.model.interfaces import ModelType

if TYPE_CHECKING:
    from src.model.adapters.base import BaseTTSAdapter

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Singleton registry for TTS adapters."""

    _instance: "ModelRegistry | None" = None
    _lock = threading.Lock()

    def __new__(cls) -> "ModelRegistry":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return

        self._adapters: dict[ModelType, BaseTTSAdapter] = {}
        self._active_model: ModelType | None = None
        self._model_lock = threading.Lock()
        self._settings = get_settings()
        self._initialized = True

        self._register_available_adapters()

    @property
    def active_model(self) -> ModelType | None:
        """Return the currently active model type."""
        return self._active_model

    def _register_available_adapters(self) -> None:
        from src.model.adapters.supertonic import SupertonicAdapter

        adapters: dict[ModelType, BaseTTSAdapter] = {
            ModelType.SUPERTONIC: SupertonicAdapter(),
        }

        try:
            from src.model.adapters.qwen3 import Qwen3Adapter

            adapters = {**adapters, ModelType.QWEN3: Qwen3Adapter()}
            logger.info("Registered adapter: Qwen3")
        except ImportError as exc:
            logger.info("Qwen3 adapter not available: %s", exc)

        self._adapters = adapters
        logger.info("Registered adapter: Supertonic")

    def set_adapters(self, adapters: dict[ModelType, BaseTTSAdapter]) -> None:
        """Replace adapters with provided mapping (for tests)."""
        self._adapters = {**adapters}

    def register_adapter(self, model_type: ModelType, adapter: BaseTTSAdapter) -> None:
        """Register a new adapter instance."""
        self._adapters = {**self._adapters, model_type: adapter}

    def get_available_models(self) -> list[ModelType]:
        """Return available model types."""
        return list(self._adapters.keys())

    def get_adapter(self, model_type: ModelType) -> BaseTTSAdapter:
        """Return adapter instance for the model type."""
        if model_type not in self._adapters:
            raise ModelError(
                f"Model '{model_type.value}' not available.",
                model_name=model_type.value,
            )
        return self._adapters[model_type]

    def activate_model(self, model_type: ModelType, exclusive: bool | None = None) -> BaseTTSAdapter:
        """Activate and load a model adapter."""
        exclusive_mode = (
            exclusive
            if exclusive is not None
            else getattr(self._settings, "exclusive_model_loading", True)
        )

        with self._model_lock:
            adapter = self.get_adapter(model_type)
            if (
                exclusive_mode
                and self._active_model is not None
                and self._active_model != model_type
            ):
                self._adapters[self._active_model].unload()

            adapter.load()
            self._active_model = model_type
            return adapter

    def deactivate_model(self, model_type: ModelType) -> None:
        """Deactivate and unload a model adapter."""
        adapter = self.get_adapter(model_type)
        adapter.unload()
        if self._active_model == model_type:
            self._active_model = None


def get_model_registry() -> ModelRegistry:
    """Return the shared model registry instance."""
    return ModelRegistry()
