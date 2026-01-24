# Backend Codemap

**Last Updated:** 2026-01-24
**Entry Point:** `src/api/main.py`
**Framework:** FastAPI 0.115+

## API Routes

### Metadata Routes (`routes/metadata.py`)

| Method | Endpoint | Handler | Response |
|--------|----------|---------|----------|
| GET | /api/health | `health_check` | HealthResponse |
| GET | /api/voices | `list_voices` | VoicesResponse |
| GET | /api/languages | `list_languages` | LanguagesResponse |
| GET | /api/formats | `list_formats` | FormatsResponse |

### Model Routes (`routes/models.py`) - NEW

| Method | Endpoint | Handler | Response |
|--------|----------|---------|----------|
| GET | /api/models | `list_models` | ModelsResponse |
| POST | /api/models/{model}/load | `load_model` | dict |
| POST | /api/models/{model}/unload | `unload_model` | dict |

### Synthesis Routes (`routes/synthesis.py`)

| Method | Endpoint | Handler | Response |
|--------|----------|---------|----------|
| POST | /api/synthesize | `synthesize_text` | SyncResponse / AsyncResponse |
| POST | /api/synthesize/file | `synthesize_file` | AsyncResponse |

### Task Routes (`routes/tasks.py`)

| Method | Endpoint | Handler | Response |
|--------|----------|---------|----------|
| GET | /api/status/{task_id} | `get_task_status` | TaskStatusResponse |
| GET | /api/download/{task_id} | `download_task_result` | FileResponse |
| GET | /api/download/{task_id}/zip | `download_task_result_zip` | FileResponse |

## Request/Response Flow

```
                    +----------------+
                    |  FastAPI App   |
                    +-------+--------+
                            |
     +----------+-----------+-----------+----------+
     |          |           |           |          |
+----v----+ +---v---+ +-----v-----+ +---v---+ +----v----+
| Metadata| | Models| | Synthesis | | Tasks | | Static  |
| Routes  | | Routes| | Routes    | | Routes| | Files   |
+---------+ +---+---+ +-----+-----+ +---+---+ +---------+
                |           |           |
                v           v           v
         +------+-----+-----+-----+-----+------+
         |                                     |
    +----v----+                          +-----v-----+
    | Registry|                          | Task      |
    | (model  |                          | Manager   |
    | select) |                          | (async)   |
    +---------+                          +-----------+
```

## Middleware Stack

```
Request --> RequestIDMiddleware --> CORSMiddleware --> Route Handler
                |                        |
                v                        v
        X-Request-ID header      CORS headers
```

### RequestIDMiddleware
- Generates UUID for each request
- Attaches to `request.state.request_id`
- Adds `X-Request-ID` response header
- Logs request start/completion

### CORS Configuration
- Origins: `*` (all)
- Methods: GET, POST
- Headers: Content-Type, X-Request-ID
- Credentials: disabled

## Context Module (`api/context.py`) - NEW

Shared singleton instances for route handlers:

```python
settings = get_settings()
model_registry = get_model_registry()
tts_engine = get_tts_engine()
batch_synthesizer = get_batch_synthesizer()
audio_converter = get_audio_converter()
text_processor = get_text_processor()
task_manager = TaskManager()
cleanup_scheduler = get_cleanup_scheduler(task_manager)
```

## TTS Engine (`src/tts/engine.py`)

### TTSEngine Class (Registry-based)

```python
TTSEngine
  +-- synthesize(text, options, model?) -> SynthesisResult
  +-- synthesize_to_file(text, path, options) -> SynthesisResult
  +-- synthesize_from_request(request) -> SynthesisResult
  +-- synthesize_to_output_dir(text, options, filename) -> SynthesisResult
```

### Model Selection in Engine

```python
def synthesize(self, text, options, model=None):
    # Default to settings.default_model
    model_type = model or ModelType(self._settings.default_model)

    # Activate via registry (handles exclusive loading)
    adapter = self._registry.activate_model(model_type)

    # Delegate to adapter
    return adapter.synthesize(params)
```

### SynthesisOptions

| Field | Type | Default | Range |
|-------|------|---------|-------|
| voice | str | "F1" | model-specific |
| speed | float | 1.0 | 0.5-2.0 |
| total_steps | int | 5 | 2-15 |
| language | str | "ko" | model-specific |

### SynthesisResult

| Field | Type | Description |
|-------|------|-------------|
| audio_data | NDArray[float32] | Raw samples |
| sample_rate | int | Model-specific (44100/24000) |
| duration_seconds | float | Audio length |
| file_path | Path | None | Output file |

## Batch Synthesizer (`src/tts/batch.py`)

```python
BatchSynthesizer
  +-- synthesize_batch(sentences, options, model?, callback) -> BatchResult
  +-- synthesize_text(text, options, split, model?, callback) -> BatchResult
```

### BatchProgress (callback param)

| Field | Type |
|-------|------|
| current | int |
| total | int |
| completed_results | tuple[SynthesisResult] |

## Model Registry (`src/model/registry.py`) - NEW

### ModelRegistry (Singleton, Thread-safe)

```python
ModelRegistry
  +-- _adapters: dict[ModelType, BaseTTSAdapter]
  +-- _active_model: ModelType | None
  +-- active_model: property
  +-- get_available_models() -> list[ModelType]
  +-- get_adapter(model_type) -> BaseTTSAdapter
  +-- activate_model(model_type, exclusive?) -> BaseTTSAdapter
  +-- deactivate_model(model_type) -> None
  +-- set_adapters(adapters) -> None  # for testing
```

### Exclusive Loading Mode

When `exclusive=True` (default from settings):
1. Check if different model is active
2. Unload previous model
3. Load new model
4. Set as active

## Adapters (`src/model/adapters/`)

### BaseTTSAdapter (Abstract)

```python
class BaseTTSAdapter(ABC):
    capabilities: ModelCapabilities
    is_loaded: bool

    def load() -> None
    def unload() -> None
    def synthesize(params: SynthesisParams) -> SynthesisOutput
    def get_voices() -> tuple[VoiceConfig, ...]

    # Template methods
    @abstractmethod
    def _do_load() -> None
    @abstractmethod
    def _do_unload() -> None
    @abstractmethod
    def _do_synthesize(params) -> SynthesisOutput
```

### SupertonicAdapter

- Wraps `onnx_tts.py` functions
- CPU-only, ONNX Runtime
- 5 languages, 44100Hz
- Voice styles from JSON files

### Qwen3Adapter

- Uses transformers AutoModel
- GPU preferred (CUDA)
- 10 languages, 24000Hz
- Voice cloning support
- Optional dependency (ImportError handled)

## Task Manager (`src/services/task_manager.py`)

### Task State Machine

```
PENDING --> PROCESSING --> COMPLETED
                |
                +--------> FAILED
```

### TaskManager Methods

| Method | Description |
|--------|-------------|
| `create_task(request_data)` | Create new task |
| `get_task(task_id)` | Get task by ID |
| `update_status(task_id, status)` | Update status |
| `update_progress(task_id, progress)` | Update % |
| `complete_task(task_id, file_path)` | Mark complete |
| `fail_task(task_id, error)` | Mark failed |
| `cleanup_old_tasks(max_age_hours)` | Remove old |

## Cleanup Scheduler (`src/services/cleanup_scheduler.py`)

### CleanupScheduler
- Runs on asyncio loop
- Configurable interval (default: 30 min)
- Removes old files from output dir
- Removes old completed/failed tasks

### Cleanup Triggers
1. Periodic (every N minutes)
2. Task limit reached (evict oldest)
3. Shutdown (if configured)

## Audio Converter (`src/utils/audio_converter.py`)

### Supported Formats

| Format | Bitrate | Dependencies |
|--------|---------|--------------|
| WAV | N/A | soundfile |
| MP3 | 128/192/320 kbps | pydub + ffmpeg |

### AudioConverter Methods

| Method | Input | Output |
|--------|-------|--------|
| `convert(audio, rate, path, opts)` | NDArray | file |
| `convert_file(in, out, opts)` | file | file |

## Lifespan Events

### Startup
1. Validate system requirements
2. Activate default model via registry
3. Create output directory
4. Start cleanup scheduler

### Shutdown
1. Stop cleanup scheduler
2. Wait for pending tasks (optional)
3. Cleanup output files (if configured)
4. Deactivate active model

## Error Handling

### Exception Hierarchy

```
TTSBaseError
  +-- InvalidVoiceError
  +-- InvalidLanguageError (NEW)
  +-- TextTooLongError
  +-- TooManySentencesError
  +-- TaskNotFoundError
  +-- ModelError
  +-- ConversionError
```

### HTTP Status Mapping

| Exception | Status |
|-----------|--------|
| InvalidVoiceError | 400 |
| InvalidLanguageError | 400 |
| TextTooLongError | 400 |
| TaskNotFoundError | 404 |
| ModelError | 500 |

## Related Codemaps

- [Architecture](architecture.md) - System overview
- [Frontend](frontend.md) - Web UI
- [Data Models](data.md) - Schema details
