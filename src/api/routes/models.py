"""Model management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.context import model_registry, settings
from src.api.schemas import ModelInfoResponse, ModelsResponse
from src.model.interfaces import ModelType

router = APIRouter()


@router.get("/api/models", response_model=ModelsResponse)
async def list_models() -> ModelsResponse:
    """List available TTS models."""
    models: list[ModelInfoResponse] = []
    for model_type in model_registry.get_available_models():
        adapter = model_registry.get_adapter(model_type)
        capabilities = adapter.capabilities
        models.append(
            ModelInfoResponse(
                model=model_type.value,
                loaded=adapter.is_loaded,
                requires_gpu=capabilities.requires_gpu,
                supported_languages=list(capabilities.supported_languages),
                supported_voices=list(capabilities.supported_voices),
                supports_voice_cloning=capabilities.supports_voice_cloning,
                sample_rate=capabilities.sample_rate,
            )
        )

    return ModelsResponse(
        models=models,
        active_model=model_registry.active_model.value if model_registry.active_model else None,
        default_model=settings.default_model,
    )


@router.post("/api/models/{model}/load")
async def load_model(model: str) -> dict[str, object]:
    """Load a specific TTS model."""
    try:
        model_type = ModelType(model)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model}")

    adapter = model_registry.activate_model(model_type)
    capabilities = adapter.capabilities

    return {
        "status": "loaded",
        "model": model_type.value,
        "info": ModelInfoResponse(
            model=model_type.value,
            loaded=adapter.is_loaded,
            requires_gpu=capabilities.requires_gpu,
            supported_languages=list(capabilities.supported_languages),
            supported_voices=list(capabilities.supported_voices),
            supports_voice_cloning=capabilities.supports_voice_cloning,
            sample_rate=capabilities.sample_rate,
        ),
    }


@router.post("/api/models/{model}/unload")
async def unload_model(model: str) -> dict[str, object]:
    """Unload a specific TTS model."""
    try:
        model_type = ModelType(model)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model}")

    model_registry.deactivate_model(model_type)

    return {"status": "unloaded", "model": model_type.value}
