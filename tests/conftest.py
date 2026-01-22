"""Pytest fixtures for supatoneTTS tests."""

from collections.abc import Generator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

from src.config import Settings
from src.services.task_manager import TaskManager


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test files."""
    with TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def test_settings(temp_dir: Path) -> Settings:
    """Create test settings with temporary directories."""
    output_dir = temp_dir / "output"
    output_dir.mkdir()
    logs_dir = temp_dir / "logs"
    logs_dir.mkdir()

    return Settings(
        server_host="127.0.0.1",
        server_port=8000,
        model_path=Path("assets/onnx"),
        voice_styles_path=Path("assets/voice_styles"),
        output_dir=output_dir,
        logs_dir=logs_dir,
        max_text_length=5000,
        max_sentences=50,
        max_file_size_kb=100,
        temp_file_max_age_hours=1,
        log_level="DEBUG",
    )


@pytest.fixture
def task_manager() -> TaskManager:
    """Create a fresh TaskManager instance."""
    return TaskManager()


@pytest.fixture
def sample_request_data() -> dict[str, Any]:
    """Sample TTS request data for testing synthesis endpoints."""
    return {
        "text": "Hello, world!",
        "voice": "F1",
        "language": "en",
        "format": "wav",
        "speed": 1.0,
    }
