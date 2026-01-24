"""Integration tests for multi-model endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client():
    """Create test client for FastAPI app with startup event."""
    with TestClient(app) as test_client:
        yield test_client


def test_list_models(client):
    """Should list available models with default selection."""
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()

    assert "models" in data
    assert data["default_model"] in [model["model"] for model in data["models"]]


def test_list_voices_by_model(client):
    """Should list voices filtered by model."""
    response = client.get("/api/voices?model=supertonic")
    assert response.status_code == 200
    data = response.json()

    assert "voices" in data


def test_list_languages_by_model(client):
    """Should list languages filtered by model."""
    response = client.get("/api/languages?model=supertonic")
    assert response.status_code == 200
    data = response.json()

    assert "languages" in data
    assert "ko" in data["languages"]


def test_load_unknown_model_returns_400(client):
    """Unknown model should return 400."""
    response = client.post("/api/models/unknown/load")
    assert response.status_code == 400


def test_unload_unknown_model_returns_400(client):
    """Unknown model should return 400."""
    response = client.post("/api/models/unknown/unload")
    assert response.status_code == 400


def test_load_and_unload_supertonic(client):
    """Load/unload Supertonic should succeed."""
    response = client.post("/api/models/supertonic/load")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "loaded"
    assert data["model"] == "supertonic"

    response = client.post("/api/models/supertonic/unload")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "unloaded"
    assert data["model"] == "supertonic"


def test_synthesize_with_model_override(client):
    """Synthesize using explicit model selection."""
    response = client.post(
        "/api/models/supertonic/load",
    )
    assert response.status_code == 200

    response = client.post(
        "/api/synthesize",
        json={
            "text": "Hello",
            "voice": "F1",
            "format": "wav",
            "model": "supertonic",
            "split_sentences": False,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "sync"
