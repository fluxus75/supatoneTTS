"""Central configuration management using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="TTS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    # Server settings
    server_host: str = "127.0.0.1"
    server_port: int = 8000

    # Path settings - model_path should be parent directory containing onnx/ subdirectory
    model_path: Path = Path("assets")
    voice_styles_path: Path = Path("assets/voice_styles")
    output_dir: Path = Path("output")
    logs_dir: Path = Path("logs")
    qwen3_model_path: Path = Path("assets/qwen3")

    # Limits
    max_text_length: int = 5000
    max_sentences: int = 50
    max_file_size_kb: int = 100

    # Multi-model settings
    default_model: Literal["supertonic", "qwen3"] = "supertonic"
    qwen3_model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    exclusive_model_loading: bool = True
    trust_remote_code: bool = False  # SECURITY: Set to True only for trusted Qwen3 models

    # GPU settings
    cuda_device: int = 0
    force_cpu: bool = False

    # Cleanup settings
    temp_file_max_age_hours: int = 1
    cleanup_interval_minutes: int = 30
    max_tasks: int = 1000
    cleanup_on_shutdown: bool = False

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @property
    def available_voices(self) -> list[str]:
        """Get list of available voice style names."""
        if not self.voice_styles_path.exists():
            return []
        return sorted(
            p.stem for p in self.voice_styles_path.glob("*.json")
        )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
