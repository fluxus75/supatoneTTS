"""Tests for API schemas."""

from __future__ import annotations

from src.api.schemas import ModelInfoResponse, ModelsResponse, SynthesizeRequest, TTSModel


def test_synthesize_request_defaults() -> None:
    """SynthesizeRequest provides backward-compatible defaults."""
    request = SynthesizeRequest(text="hello")

    assert request.model == TTSModel.SUPERTONIC
    assert request.voice == "F1"
    assert request.language == "ko"
    assert request.reference_audio is None
    assert request.reference_text is None
    assert request.voice_description is None


def test_synthesize_request_allows_dynamic_language() -> None:
    """Language is no longer restricted to a fixed Literal set."""
    request = SynthesizeRequest(text="hola", language="es")
    assert request.language == "es"


def test_models_response_roundtrip() -> None:
    """ModelsResponse accepts model info entries."""
    info = ModelInfoResponse(
        model="supertonic",
        loaded=True,
        requires_gpu=False,
        supported_languages=["ko", "en"],
        supported_voices=["F1"],
        supports_voice_cloning=False,
        sample_rate=44100,
    )
    response = ModelsResponse(
        models=[info],
        active_model="supertonic",
        default_model="supertonic",
    )

    assert response.models[0].model == "supertonic"
