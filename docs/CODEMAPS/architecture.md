# Architecture Codemap

**Last Updated:** 2026-01-24
**Version:** 2.1.0 (Multi-Model Support)
**Framework:** FastAPI + ONNX Runtime + PyTorch (optional)

## System Overview

```
+------------------+     +------------------+     +------------------+
|   Web UI / API   | --> |  Model Registry  | --> |   TTS Adapters   |
|   (FastAPI)      |     |  (Singleton)     |     |  (Supertonic/    |
+------------------+     +------------------+     |   Qwen3)         |
        |                        |               +------------------+
        |                        |                       |
        v                        v                       v
+------------------+     +------------------+     +------------------+
| Task Manager     |     | Audio Converter  |     | ONNX/PyTorch     |
| (async tasks)    |     | (WAV/MP3)        |     | Models           |
+------------------+     +------------------+     +------------------+
```

## Directory Structure

```
src/
+-- config.py                   # Pydantic settings (env vars)
+-- exceptions.py               # Custom exception hierarchy
+-- model/                      # Model management
|   +-- interfaces.py           # Protocol & dataclasses (NEW)
|   +-- registry.py             # ModelRegistry singleton (NEW)
|   +-- loader.py               # Legacy Supertonic loader
|   +-- onnx_tts.py             # Direct ONNX inference
|   +-- adapters/               # Adapter pattern (NEW)
|       +-- base.py             # BaseTTSAdapter ABC
|       +-- supertonic.py       # Supertonic ONNX adapter
|       +-- qwen3.py            # Qwen3 PyTorch adapter
+-- tts/                        # Synthesis engine
|   +-- engine.py               # TTSEngine (registry-based)
|   +-- batch.py                # Multi-sentence synthesis
+-- api/                        # FastAPI application
|   +-- main.py                 # App setup + lifespan
|   +-- schemas.py              # Pydantic models
|   +-- middleware.py           # CORS + RequestID
|   +-- context.py              # Shared singletons (NEW)
|   +-- routes/                 # Route modules (NEW)
|       +-- metadata.py         # Health, voices, languages
|       +-- models.py           # Model management
|       +-- synthesis.py        # TTS synthesis
|       +-- tasks.py            # Task status, download
+-- services/                   # Background services
|   +-- task_manager.py         # Async task state
|   +-- cleanup_scheduler.py    # Periodic cleanup
+-- utils/                      # Utilities
    +-- text_processor.py       # Text normalization
    +-- audio_converter.py      # Format conversion
    +-- file_utils.py           # File operations

static/
+-- index.html                  # Web UI entry
+-- styles.css                  # Styling
+-- js/                         # Modular JS (NEW)
    +-- api.js                  # API client
    +-- audio.js                # AudioPlayer class
    +-- polling.js              # PollingManager
    +-- state.js                # State management
    +-- toast.js                # Notifications
    +-- ui.js                   # UI updates
    +-- utils.js                # Utilities
    +-- app.js                  # Main entry
```

## Multi-Model Architecture

### Adapter Pattern

```
TTSModelProtocol (Protocol)
        ^
        |
BaseTTSAdapter (ABC)
   +-- load() / unload()
   +-- synthesize(params)
   +-- get_voices()
        ^
        |
+-------+-------+
|               |
SupertonicAdapter   Qwen3Adapter
(ONNX/CPU)          (PyTorch/GPU)
```

### Model Registry

```
ModelRegistry (Singleton)
   +-- _adapters: {ModelType: BaseTTSAdapter}
   +-- _active_model: ModelType | None
   +-- activate_model(type, exclusive) -> adapter
   +-- deactivate_model(type)
   +-- get_adapter(type) -> adapter
```

### Exclusive Loading

```
[Supertonic Loaded] --> activate(Qwen3, exclusive=True)
                              |
                              v
                    [Supertonic Unloaded]
                              |
                              v
                    [Qwen3 Loaded]
```

## Module Dependencies

```
config.py <--------+----+----+----+----+
                   |    |    |    |    |
exceptions.py <----+----+----+----+    |
                   |    |    |         |
model/interfaces.py <--+----+         |
                   |    |    |         |
model/registry.py -+    |    |         |
       |                |    |         |
model/adapters/*--------+    |         |
       |                     |         |
tts/engine.py ---------------+         |
tts/batch.py ---------+                |
                      |                |
api/context.py -------+----------------+
       |
api/routes/* ---------+
       |              |
api/main.py ----------+
       |
services/task_manager.py
services/cleanup_scheduler.py
       |
utils/*
```

## Data Flow

### Model Selection Flow

```
Request (model=qwen3)
        |
        v
Registry.activate_model(QWEN3)
        |
        +-- exclusive? --> unload previous
        |
        v
Qwen3Adapter.load()
        |
        v
Adapter.synthesize(params)
        |
        v
Response (audio)
```

### Synchronous Synthesis (< 100 chars)

```
Request -> validate -> select model -> synthesize -> convert -> base64 -> Response
```

### Asynchronous Synthesis (> 100 chars / multi-line)

```
Request -> create Task -> Response (task_id)
                |
                v (background)
          split sentences -> batch synthesize -> save files
                                |
                                v
                          create ZIP (if multiple)
                                |
                                v
                          Task.COMPLETED
```

## Singletons

| Module | Singleton | Access Function |
|--------|-----------|-----------------|
| config | Settings | `get_settings()` |
| model | ModelRegistry | `get_model_registry()` |
| model | ModelLoader | `get_model_loader()` (legacy) |
| tts | TTSEngine | `get_tts_engine()` |
| tts | BatchSynthesizer | `get_batch_synthesizer()` |
| utils | AudioConverter | `get_audio_converter()` |
| utils | TextProcessor | `get_text_processor()` |
| services | CleanupScheduler | `get_cleanup_scheduler()` |

## Model Comparison

| Feature | Supertonic | Qwen3 |
|---------|-----------|-------|
| Framework | ONNX Runtime | PyTorch |
| Device | CPU | GPU (CUDA) |
| Languages | 5 (ko,en,es,pt,fr) | 10 (+zh,ja,de,ru,it) |
| Voice Cloning | No | Yes |
| Sample Rate | 44100 Hz | 24000 Hz |
| Memory | ~500MB | 4-8GB VRAM |

## External Dependencies

| Package | Purpose | Required |
|---------|---------|----------|
| fastapi | Web framework | Yes |
| uvicorn | ASGI server | Yes |
| pydantic | Data validation | Yes |
| onnxruntime | ONNX inference | Yes |
| numpy | Numerical ops | Yes |
| soundfile | WAV I/O | Yes |
| pydub | MP3 conversion | Yes (for MP3) |
| torch | PyTorch runtime | No (Qwen3 only) |
| transformers | HuggingFace models | No (Qwen3 only) |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| TTS_SERVER_HOST | 127.0.0.1 | Server bind address |
| TTS_SERVER_PORT | 8000 | Server port |
| TTS_MODEL_PATH | assets | Model directory |
| TTS_OUTPUT_DIR | output | Output directory |
| TTS_MAX_TEXT_LENGTH | 5000 | Max input chars |
| TTS_LOG_LEVEL | INFO | Logging level |
| TTS_DEFAULT_MODEL | supertonic | Default TTS model |
| TTS_EXCLUSIVE_MODEL_LOADING | true | One model at a time |
| TTS_QWEN3_MODEL_NAME | Qwen/Qwen3-TTS-0.6B-Base | HuggingFace model |
| TTS_CUDA_DEVICE | 0 | GPU device index |
| TTS_FORCE_CPU | false | Force CPU for Qwen3 |
| TTS_TRUST_REMOTE_CODE | false | HuggingFace trust_remote_code |

## Related Codemaps

- [Backend Details](backend.md) - API routes, middleware, services
- [Frontend Details](frontend.md) - Web UI structure
- [Data Models](data.md) - Schemas, exceptions, config
