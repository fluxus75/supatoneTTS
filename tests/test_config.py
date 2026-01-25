"""Tests for Settings defaults."""

from __future__ import annotations

from src.config import Settings


def test_default_model_settings() -> None:
    """Defaults include multi-model configuration."""
    settings = Settings()

    assert settings.default_model == "supertonic"
    assert settings.qwen3_model_name == "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    assert str(settings.qwen3_model_path) == "assets/qwen3_weights/12hz-base"
    assert settings.exclusive_model_loading is True


def test_gpu_settings_defaults() -> None:
    """Defaults include GPU-related settings."""
    settings = Settings()

    assert settings.cuda_device == 0
    assert settings.force_cpu is False
