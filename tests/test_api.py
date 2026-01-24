"""Integration tests for FastAPI application.

These tests verify the API endpoints work correctly with the full stack.
"""

import base64
from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client():
    """Create test client for FastAPI app with startup event."""
    with TestClient(app) as test_client:
        # Startup event is automatically triggered by TestClient context manager
        yield test_client


class TestHealthAndMetadata:
    """Tests for health check and metadata endpoints."""

    def test_health_check(self, client):
        """Should return healthy status after model load."""
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert len(data["available_voices"]) > 0

    def test_list_voices(self, client):
        """Should list available voices."""
        response = client.get("/api/voices")
        assert response.status_code == 200
        data = response.json()
        assert "voices" in data
        assert len(data["voices"]) >= 6  # M1-M3, F1-F3
        assert data["default_voice"] == "F1"

    def test_list_languages(self, client):
        """Should list supported languages."""
        response = client.get("/api/languages")
        assert response.status_code == 200
        data = response.json()
        assert "languages" in data
        assert "ko" in data["languages"]
        assert "en" in data["languages"]

    def test_list_formats(self, client):
        """Should list supported formats."""
        response = client.get("/api/formats")
        assert response.status_code == 200
        data = response.json()
        assert "formats" in data
        assert "wav" in data["formats"]
        assert "mp3" in data["formats"]


class TestSynthesizeSync:
    """Tests for synchronous synthesis endpoint."""

    def test_synthesize_short_text_sync(self, client):
        """Short text should be processed synchronously."""
        response = client.post(
            "/api/synthesize",
            json={
                "text": "Hello",
                "voice": "F1",
                "format": "wav",
                "split_sentences": False,
            },
        )
        assert response.status_code == 200
        data = response.json()

        # Should be sync response
        assert data["mode"] == "sync"
        assert "audio_base64" in data
        assert "duration_seconds" in data
        assert data["format"] == "wav"

        # Verify base64 is valid
        audio_bytes = base64.b64decode(data["audio_base64"])
        assert len(audio_bytes) > 0

    def test_synthesize_invalid_voice(self, client):
        """Invalid voice should return 400."""
        response = client.post(
            "/api/synthesize",
            json={
                "text": "Hello",
                "voice": "INVALID",
                "format": "wav",
            },
        )
        assert response.status_code == 400


class TestSynthesizeAsync:
    """Tests for asynchronous synthesis endpoint."""

    def test_synthesize_long_text_async(self, client):
        """Long text should be processed asynchronously."""
        long_text = "a" * 150  # >100 characters
        response = client.post(
            "/api/synthesize",
            json={
                "text": long_text,
                "voice": "F1",
                "format": "wav",
            },
        )
        assert response.status_code == 200
        data = response.json()

        # Should be async response
        assert data["mode"] == "async"
        assert "task_id" in data
        assert data["status"] == "pending"

    def test_synthesize_multi_sentence_async(self, client):
        """Multi-sentence text should be processed asynchronously."""
        response = client.post(
            "/api/synthesize",
            json={
                "text": "Hello\nWorld",  # Newline triggers multi-sentence
                "voice": "F1",
                "format": "wav",
                "split_sentences": True,
            },
        )
        assert response.status_code == 200
        data = response.json()

        # Should be async response
        assert data["mode"] == "async"
        assert "task_id" in data


class TestTaskStatus:
    """Tests for task status endpoint."""

    def test_get_task_status_not_found(self, client):
        """Should return 400 for invalid task ID format."""
        response = client.get("/api/status/nonexistent-task-id")
        assert response.status_code == 400  # Invalid UUID format

    def test_get_task_status_valid(self, client):
        """Should return status for valid task."""
        # Create async task first
        create_response = client.post(
            "/api/synthesize",
            json={
                "text": "a" * 150,
                "voice": "F1",
                "format": "wav",
            },
        )
        task_id = create_response.json()["task_id"]

        # Check status
        response = client.get(f"/api/status/{task_id}")
        assert response.status_code == 200
        data = response.json()

        assert data["task_id"] == task_id
        assert "status" in data
        assert "progress" in data


class TestDownload:
    """Tests for download endpoints."""

    def test_download_nonexistent_task(self, client):
        """Should return 400 for invalid task ID format."""
        response = client.get("/api/download/nonexistent-task-id")
        assert response.status_code == 400  # Invalid UUID format

    def test_download_pending_task(self, client):
        """Should return 400 for pending task or 200 if completed quickly."""
        # Create async task
        create_response = client.post(
            "/api/synthesize",
            json={
                "text": "a" * 150,
                "voice": "F1",
                "format": "wav",
            },
        )
        task_id = create_response.json()["task_id"]

        # Try to download immediately
        response = client.get(f"/api/download/{task_id}")
        # Can be 400 (pending), 404 (no file), or 200 (completed quickly in tests)
        assert response.status_code in [200, 400, 404]


class TestFileUpload:
    """Tests for file upload endpoint."""

    def test_upload_text_file(self, client):
        """Should accept text file upload."""
        file_content = b"Hello\nWorld\n"
        files = {"file": ("test.txt", BytesIO(file_content), "text/plain")}

        response = client.post(
            "/api/synthesize/file",
            files=files,
            data={
                "voice": "F1",
                "format": "wav",
            },
        )

        assert response.status_code == 200
        data = response.json()

        # Should always be async for file upload
        assert data["mode"] == "async"
        assert "task_id" in data

    def test_upload_invalid_utf8(self, client):
        """Should reject invalid UTF-8."""
        file_content = b"\xff\xfe"  # Invalid UTF-8
        files = {"file": ("test.txt", BytesIO(file_content), "text/plain")}

        response = client.post(
            "/api/synthesize/file",
            files=files,
            data={"voice": "F1"},
        )

        assert response.status_code == 400


class TestRequestID:
    """Tests for request ID middleware."""

    def test_request_id_in_response_headers(self, client):
        """Should add X-Request-ID to response headers."""
        response = client.get("/api/health")
        assert "X-Request-ID" in response.headers
        assert len(response.headers["X-Request-ID"]) > 0


class TestCSPMiddleware:
    """Tests for Content Security Policy middleware."""

    def test_csp_headers_removed(self, client):
        """Should remove restrictive CSP headers from responses."""
        response = client.get("/api/health")

        # Verify CSP headers are not present (removed by middleware)
        assert "content-security-policy" not in response.headers
        assert "content-security-policy-report-only" not in response.headers
        assert "x-content-security-policy" not in response.headers

        # Response should still be valid
        assert response.status_code == 200

    def test_csp_removal_on_all_endpoints(self, client):
        """CSP removal should work on any endpoint."""
        endpoints = [
            "/api/health",
            "/api/voices",
            "/api/languages",
        ]

        for endpoint in endpoints:
            response = client.get(endpoint)
            assert response.status_code == 200
            assert "content-security-policy" not in response.headers
