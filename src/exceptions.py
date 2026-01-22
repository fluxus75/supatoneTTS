"""Custom exception classes for supatoneTTS."""

from typing import Any


class TTSBaseError(Exception):
    """Base exception for all TTS errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} - {self.details}"
        return self.message


class InvalidVoiceError(TTSBaseError):
    """Raised when an invalid voice style is requested."""

    def __init__(self, voice: str, available_voices: list[str]) -> None:
        super().__init__(
            message=f"Invalid voice: {voice}",
            details={"voice": voice, "available_voices": available_voices},
        )


class InvalidLanguageError(TTSBaseError):
    """Raised when an unsupported language is requested."""

    def __init__(self, language: str, supported_languages: list[str]) -> None:
        super().__init__(
            message=f"Unsupported language: {language}",
            details={"language": language, "supported_languages": supported_languages},
        )


class TextTooLongError(TTSBaseError):
    """Raised when input text exceeds maximum length."""

    def __init__(self, length: int, max_length: int) -> None:
        super().__init__(
            message=f"Text too long: {length} characters (max: {max_length})",
            details={"length": length, "max_length": max_length},
        )


class TooManySentencesError(TTSBaseError):
    """Raised when input text has too many sentences."""

    def __init__(self, count: int, max_count: int) -> None:
        super().__init__(
            message=f"Too many sentences: {count} (max: {max_count})",
            details={"count": count, "max_count": max_count},
        )


class FileTooLargeError(TTSBaseError):
    """Raised when a file exceeds maximum size."""

    def __init__(self, size_kb: float, max_size_kb: int) -> None:
        super().__init__(
            message=f"File too large: {size_kb:.1f}KB (max: {max_size_kb}KB)",
            details={"size_kb": size_kb, "max_size_kb": max_size_kb},
        )


class TaskNotFoundError(TTSBaseError):
    """Raised when a task is not found."""

    def __init__(self, task_id: str) -> None:
        super().__init__(
            message=f"Task not found: {task_id}",
            details={"task_id": task_id},
        )


class ModelError(TTSBaseError):
    """Raised when TTS model encounters an error."""

    def __init__(self, message: str, model_name: str | None = None) -> None:
        super().__init__(
            message=message,
            details={"model_name": model_name} if model_name else {},
        )


class ConversionError(TTSBaseError):
    """Raised when audio format conversion fails."""

    def __init__(
        self, message: str, source_format: str | None = None, target_format: str | None = None
    ) -> None:
        details = {}
        if source_format:
            details["source_format"] = source_format
        if target_format:
            details["target_format"] = target_format
        super().__init__(message=message, details=details)
