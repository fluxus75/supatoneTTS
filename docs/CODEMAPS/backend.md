# Backend Codemap

**Last Updated:** 2025-01-24
**Entry Point:** `src/api/main.py`
**Framework:** FastAPI 0.115+

## API Routes

| Method | Endpoint | Handler | Response |
|--------|----------|---------|----------|
| GET | /api/health | `health_check` | HealthResponse |
| GET | /api/voices | `list_voices` | VoicesResponse |
| GET | /api/languages | `list_languages` | LanguagesResponse |
| GET | /api/formats | `list_formats` | FormatsResponse |
| POST | /api/synthesize | `synthesize_text` | SyncResponse / AsyncResponse |
| POST | /api/synthesize/file | `synthesize_file` | AsyncResponse |
| GET | /api/status/{task_id} | `get_task_status` | TaskStatusResponse |
| GET | /api/download/{task_id} | `download_task_result` | FileResponse |
| GET | /api/download/{task_id}/zip | `download_task_result_zip` | FileResponse |

## Request/Response Flow

```
                    +----------------+
                    |  FastAPI App   |
                    +-------+--------+
                            |
     +----------------------+----------------------+
     |                      |                      |
+----v----+          +------v------+        +------v------+
| Metadata|          | Synthesis   |        | Task Mgmt   |
| Routes  |          | Routes      |        | Routes      |
+---------+          +------+------+        +------+------+
                            |                      |
              +-------------+-------------+        |
              |             |             |        |
        +-----v-----+ +-----v-----+ +-----v-----+  |
        | Sync Mode | | Async Mode| | Background|  |
        | (short)   | | (long)    | | Task      |  |
        +-----------+ +-----+-----+ +-----+-----+  |
                            |             |        |
                            +------+------+--------+
                                   |
                            +------v------+
                            | TaskManager |
                            +-------------+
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

## TTS Engine (`src/tts/engine.py`)

### TTSEngine Class
```python
TTSEngine
  +-- synthesize(text, options) -> SynthesisResult
  +-- synthesize_to_file(text, path, options) -> SynthesisResult
  +-- synthesize_from_request(request) -> SynthesisResult
  +-- synthesize_to_output_dir(text, options, filename) -> SynthesisResult
```

### SynthesisOptions
| Field | Type | Default | Range |
|-------|------|---------|-------|
| voice | str | "F1" | M1-M3, F1-F3 |
| speed | float | 1.0 | 0.5-2.0 |
| total_steps | int | 5 | 2-15 |
| language | str | "ko" | ko, en, es, pt, fr |

### SynthesisResult
| Field | Type | Description |
|-------|------|-------------|
| audio_data | NDArray[float32] | Raw samples |
| sample_rate | int | 44100 Hz |
| duration_seconds | float | Audio length |
| file_path | Path | None | Output file |

## Batch Synthesizer (`src/tts/batch.py`)

```python
BatchSynthesizer
  +-- synthesize_batch(sentences, options, callback) -> BatchResult
  +-- synthesize_text(text, options, split, callback) -> BatchResult
```

### BatchProgress (callback param)
| Field | Type |
|-------|------|
| current | int |
| total | int |
| completed_results | tuple[SynthesisResult] |

## Model Loader (`src/model/loader.py`)

### ModelLoader (Singleton, Thread-safe)
```python
ModelLoader
  +-- validate_system() -> SystemValidation
  +-- load(auto_download) -> None
  +-- warm_up(languages) -> float
  +-- unload() -> None
  +-- get_tts() -> TextToSpeech
  +-- get_voice_style(name) -> Style
  +-- is_loaded: bool
  +-- sample_rate: int
  +-- available_voices: list[str]
```

### SystemValidation
| Field | Type |
|-------|------|
| ffmpeg_available | bool |
| model_path_exists | bool |
| onnx_files_exist | bool |
| available_voices | tuple[str] |
| errors | tuple[str] |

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
2. Load TTS model
3. Warm up model (ko, en)
4. Create output directory
5. Start cleanup scheduler

### Shutdown
1. Stop cleanup scheduler
2. Wait for pending tasks (optional)
3. Cleanup output files (if configured)
4. Unload model

## Error Handling

### Exception Hierarchy
```
TTSBaseError
  +-- InvalidVoiceError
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
| TextTooLongError | 400 |
| TaskNotFoundError | 404 |
| ModelError | 500 |

## Related Codemaps

- [Architecture](architecture.md) - System overview
- [Data Models](data.md) - Schema details
