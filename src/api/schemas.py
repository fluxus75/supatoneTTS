"""Pydantic request/response schemas for the TTS API."""

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class AudioFormat(str, Enum):
    """Supported audio output formats."""

    WAV = "wav"
    MP3 = "mp3"


class TTSModel(str, Enum):
    """Supported TTS model choices."""

    SUPERTONIC = "supertonic"
    QWEN3 = "qwen3"


class TaskStatus(str, Enum):
    """Possible states for an async task."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SynthesizeRequest(BaseModel):
    """Request schema for TTS synthesis."""

    model: TTSModel = Field(
        default=TTSModel.SUPERTONIC,
        description="TTS model selection",
    )
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to synthesize",
    )
    voice: str = Field(
        default="F1",
        description="Voice style to use (e.g., F1, M1)",
    )
    language: str = Field(
        default="ko",
        description="Language code (model-specific)",
    )
    format: AudioFormat = Field(
        default=AudioFormat.WAV,
        description="Output audio format",
    )
    bitrate: Literal[128, 192, 320] = Field(
        default=192,
        description="MP3 bitrate in kbps (ignored for WAV)",
    )
    speed: float = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
        description="Speech speed multiplier (0.5-2.0)",
    )
    total_steps: int = Field(
        default=5,
        ge=2,
        le=15,
        description="Quality level for synthesis (2-15, higher is better)",
    )
    split_sentences: bool = Field(
        default=True,
        description="Split text by newlines into separate audio files",
    )
    reference_audio: str | None = Field(
        default=None,
        description="Reference audio for voice cloning (Base64)",
    )
    reference_text: str | None = Field(
        default=None,
        description="Reference audio transcript",
    )
    voice_description: str | None = Field(
        default=None,
        description="Voice description for voice design",
    )

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        """Strip whitespace from text."""
        return v.strip()

    @field_validator("voice")
    @classmethod
    def uppercase_voice(cls, v: str) -> str:
        """Normalize voice name to uppercase."""
        return v.upper()


class SyncResponse(BaseModel):
    """Response schema for synchronous synthesis."""

    mode: Literal["sync"] = "sync"
    audio_base64: str = Field(..., description="Base64-encoded audio data")
    duration_seconds: float = Field(..., description="Audio duration in seconds")
    format: AudioFormat


class AsyncResponse(BaseModel):
    """Response schema for async task submission."""

    mode: Literal["async"] = "async"
    task_id: str = Field(..., description="UUID for tracking the task")
    status: TaskStatus = TaskStatus.PENDING
    message: str = Field(default="Task submitted successfully")


class TaskStatusResponse(BaseModel):
    """Response schema for task status queries."""

    task_id: str
    status: TaskStatus
    progress: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Progress percentage (0-100)",
    )
    created_at: datetime
    updated_at: datetime
    file_path: str | None = Field(
        default=None,
        description="Path to generated file (available when completed)",
    )
    error: str | None = Field(
        default=None,
        description="Error message (available when failed)",
    )


class ErrorResponse(BaseModel):
    """Response schema for errors."""

    success: bool = False
    error: str = Field(..., description="Error message")
    error_code: str = Field(..., description="Error code for programmatic handling")
    details: dict[str, Any] | None = Field(
        default=None,
        description="Additional error details",
    )


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""

    status: Literal["healthy", "degraded", "unhealthy"]
    version: str = "0.1.0"
    model_loaded: bool
    available_voices: list[str]


class VoicesResponse(BaseModel):
    """Response schema for listing available voices."""

    voices: list[str]
    default_voice: str = "F1"


class LanguagesResponse(BaseModel):
    """Response schema for listing supported languages."""

    languages: list[str]
    default_language: str = "ko"


class FormatsResponse(BaseModel):
    """Response schema for listing supported audio formats."""

    formats: list[str]
    default_format: str = "wav"


class ModelInfoResponse(BaseModel):
    """Response schema for model details."""

    model: str
    loaded: bool
    requires_gpu: bool
    supported_languages: list[str]
    supported_voices: list[str]
    supports_voice_cloning: bool
    sample_rate: int


class ModelsResponse(BaseModel):
    """Response schema for model list."""

    models: list[ModelInfoResponse]
    active_model: str | None
    default_model: str
