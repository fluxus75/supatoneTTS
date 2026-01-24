"""Metadata and health endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query

from src.api.context import model_registry, settings
from src.api.schemas import FormatsResponse, HealthResponse, LanguagesResponse, VoicesResponse
from src.exceptions import ModelError
from src.model.interfaces import ModelType

router = APIRouter()


@router.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check service health and model status."""
    default_model = ModelType(settings.default_model)
    adapter = model_registry.get_adapter(default_model)
    available_voices = [voice.voice_id for voice in adapter.get_voices()]
    return HealthResponse(
        status="healthy" if adapter.is_loaded else "unhealthy",
        model_loaded=adapter.is_loaded,
        available_voices=available_voices[:6],
    )


@router.get("/api/voices", response_model=VoicesResponse)
async def list_voices(
    model: str | None = Query(None, description="Filter by model"),
) -> VoicesResponse:
    """List available voice styles."""
    if model:
        try:
            model_type = ModelType(model)
            adapter = model_registry.get_adapter(model_type)
            voices = [voice.voice_id for voice in adapter.get_voices()]
        except (ValueError, ModelError):
            voices = []
    else:
        default_model = ModelType(settings.default_model)
        adapter = model_registry.get_adapter(default_model)
        voices = [voice.voice_id for voice in adapter.get_voices()]
    return VoicesResponse(voices=voices)


@router.get("/api/languages", response_model=LanguagesResponse)
async def list_languages(
    model: str | None = Query(None, description="Filter by model"),
) -> LanguagesResponse:
    """List supported languages."""
    if model:
        try:
            model_type = ModelType(model)
            adapter = model_registry.get_adapter(model_type)
            languages = list(adapter.capabilities.supported_languages)
        except (ValueError, ModelError):
            languages = []
    else:
        default_model = ModelType(settings.default_model)
        adapter = model_registry.get_adapter(default_model)
        languages = list(adapter.capabilities.supported_languages)
    return LanguagesResponse(languages=languages)


@router.get("/api/formats", response_model=FormatsResponse)
async def list_formats() -> FormatsResponse:
    """List supported audio formats."""
    return FormatsResponse(formats=["wav", "mp3"])
