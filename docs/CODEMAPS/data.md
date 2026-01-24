# Data Models Codemap

**Last Updated:** 2025-01-24
**Validation:** Pydantic v2
**Source:** `src/api/schemas.py`, `src/exceptions.py`, `src/config.py`

## Enums

### AudioFormat
```python
class AudioFormat(str, Enum):
    WAV = "wav"
    MP3 = "mp3"
```

### TaskStatus
```python
class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
```

## Request Schemas

### SynthesizeRequest
| Field | Type | Default | Constraints |
|-------|------|---------|-------------|
| text | str | required | 1-5000 chars |
| voice | str | "F1" | uppercase normalized |
| language | Literal | "ko" | ko/en/es/pt/fr |
| format | AudioFormat | WAV | - |
| bitrate | Literal | 192 | 128/192/320 |
| speed | float | 1.0 | 0.5-2.0 |
| total_steps | int | 5 | 2-15 |
| split_sentences | bool | True | - |

## Response Schemas

### SyncResponse
```python
{
    "mode": "sync",
    "audio_base64": str,      # Base64 audio data
    "duration_seconds": float,
    "format": AudioFormat
}
```

### AsyncResponse
```python
{
    "mode": "async",
    "task_id": str,           # UUID
    "status": TaskStatus,     # PENDING
    "message": str
}
```

### TaskStatusResponse
```python
{
    "task_id": str,
    "status": TaskStatus,
    "progress": int,          # 0-100
    "created_at": datetime,
    "updated_at": datetime,
    "file_path": str | None,
    "error": str | None
}
```

### HealthResponse
```python
{
    "status": "healthy" | "degraded" | "unhealthy",
    "version": "0.1.0",
    "model_loaded": bool,
    "available_voices": list[str]
}
```

### VoicesResponse
```python
{
    "voices": list[str],
    "default_voice": "F1"
}
```

### LanguagesResponse
```python
{
    "languages": list[str],   # ["ko", "en", "es", "pt", "fr"]
    "default_language": "ko"
}
```

### FormatsResponse
```python
{
    "formats": list[str],     # ["wav", "mp3"]
    "default_format": "wav"
}
```

### ErrorResponse
```python
{
    "success": false,
    "error": str,
    "error_code": str,        # e.g., "HTTP_400"
    "details": dict | None
}
```

## Internal Data Classes

### Task (services/task_manager.py)
```python
@dataclass
class Task:
    task_id: str
    status: TaskStatus
    progress: int             # 0-100
    created_at: datetime
    updated_at: datetime
    request_data: dict
    file_path: Path | None
    output_files: tuple[Path, ...]
    error: str | None
```

### SynthesisOptions (tts/engine.py)
```python
@dataclass(frozen=True)
class SynthesisOptions:
    voice: str = "F1"
    speed: float = 1.0        # clamped to 0.5-2.0
    total_steps: int = 5      # clamped to 2-15
    language: str = "ko"
```

### SynthesisResult (tts/engine.py)
```python
@dataclass(frozen=True)
class SynthesisResult:
    audio_data: NDArray[float32]
    sample_rate: int          # 44100
    duration_seconds: float
    file_path: Path | None
```

### BatchProgress (tts/batch.py)
```python
@dataclass(frozen=True)
class BatchProgress:
    current: int
    total: int
    completed_results: tuple[SynthesisResult, ...]

    @property
    def percentage(self) -> float
```

### BatchResult (tts/batch.py)
```python
@dataclass(frozen=True)
class BatchResult:
    results: tuple[SynthesisResult, ...]
    total_duration: float
```

### ProcessedText (utils/text_processor.py)
```python
@dataclass(frozen=True)
class ProcessedText:
    original: str
    sentences: tuple[str, ...]
    is_single: bool
```

### ConversionOptions (utils/audio_converter.py)
```python
@dataclass(frozen=True)
class ConversionOptions:
    format: AudioFormat = WAV
    bitrate: int = 192        # validated for MP3
```

### ConversionResult (utils/audio_converter.py)
```python
@dataclass(frozen=True)
class ConversionResult:
    file_path: Path
    format: AudioFormat
    bitrate: int | None
    file_size_bytes: int
```

### SystemValidation (model/loader.py)
```python
@dataclass(frozen=True)
class SystemValidation:
    ffmpeg_available: bool
    model_path_exists: bool
    onnx_files_exist: bool
    available_voices: tuple[str, ...]
    errors: tuple[str, ...]

    @property
    def is_valid(self) -> bool
```

### Style (model/onnx_tts.py)
```python
class Style:
    ttl: NDArray[float32]     # [batch, dim, seq]
    dp: NDArray[float32]      # [batch, dim, seq]
```

## Configuration (config.py)

### Settings (Pydantic BaseSettings)
| Field | Type | Default | Env Prefix |
|-------|------|---------|------------|
| server_host | str | "127.0.0.1" | TTS_ |
| server_port | int | 8000 | TTS_ |
| model_path | Path | "assets" | TTS_ |
| voice_styles_path | Path | "assets/voice_styles" | TTS_ |
| output_dir | Path | "output" | TTS_ |
| logs_dir | Path | "logs" | TTS_ |
| max_text_length | int | 5000 | TTS_ |
| max_sentences | int | 50 | TTS_ |
| max_file_size_kb | int | 100 | TTS_ |
| temp_file_max_age_hours | int | 1 | TTS_ |
| cleanup_interval_minutes | int | 30 | TTS_ |
| max_tasks | int | 1000 | TTS_ |
| cleanup_on_shutdown | bool | False | TTS_ |
| log_level | Literal | "INFO" | TTS_ |

## Exception Hierarchy

```
Exception
  +-- TTSBaseError
        +-- InvalidVoiceError(voice, available_voices)
        +-- TextTooLongError(length, max_length)
        +-- TooManySentencesError(count, max_count)
        +-- TaskNotFoundError(task_id)
        +-- ModelError(message, model_name?)
        +-- ConversionError(message, source_format?, target_format?)
```

### TTSBaseError Structure
```python
class TTSBaseError(Exception):
    message: str
    details: dict[str, Any]
```

## ONNX Model Files

### Required Files (assets/onnx/)
| File | Purpose |
|------|---------|
| duration_predictor.onnx | Predict speech duration |
| text_encoder.onnx | Encode text to embeddings |
| vector_estimator.onnx | Generate latent vectors |
| vocoder.onnx | Convert latents to audio |
| tts.json | Model configuration |
| unicode_indexer.json | Unicode to index mapping |

### Voice Style Files (assets/voice_styles/)
| File | Structure |
|------|-----------|
| F1.json | `{style_ttl: {dims, data}, style_dp: {dims, data}}` |
| M1.json | Same structure |
| ... | |

## Language Mapping

```python
LANGUAGE_MAP = {
    "korean": "ko", "ko": "ko",
    "english": "en", "en": "en",
    "spanish": "es", "es": "es",
    "portuguese": "pt", "pt": "pt",
    "french": "fr", "fr": "fr",
}

DEFAULT_SPEED_BY_LANG = {
    "en": 1.05,  # English sounds better slightly faster
    "ko": 1.0,
    "es": 1.0,
    "pt": 1.0,
    "fr": 1.0,
}
```

## Related Codemaps

- [Architecture](architecture.md) - System overview
- [Backend](backend.md) - API and services
