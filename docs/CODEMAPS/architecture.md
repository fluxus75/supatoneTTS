# Architecture Codemap

**Last Updated:** 2025-01-24
**Version:** 2.0.0
**Framework:** FastAPI + ONNX Runtime

## System Overview

```
+------------------+     +------------------+     +------------------+
|   Web UI / API   | --> |   TTS Engine     | --> |   ONNX Models    |
|   (FastAPI)      |     |   (v2.0.0)       |     |   (4 models)     |
+------------------+     +------------------+     +------------------+
        |                        |                        |
        v                        v                        v
+------------------+     +------------------+     +------------------+
| Task Manager     |     | Audio Converter  |     | Voice Styles     |
| (async tasks)    |     | (WAV/MP3)        |     | (JSON vectors)   |
+------------------+     +------------------+     +------------------+
```

## Directory Structure

```
src/
+-- config.py              # Pydantic settings (env vars)
+-- exceptions.py          # Custom exception hierarchy
+-- model/                 # ONNX model management
|   +-- loader.py          # Singleton ModelLoader
|   +-- onnx_tts.py        # Direct ONNX inference
+-- tts/                   # Synthesis engine
|   +-- engine.py          # TTSEngine wrapper
|   +-- batch.py           # Multi-sentence synthesis
+-- api/                   # FastAPI application
|   +-- main.py            # Routes + lifespan
|   +-- schemas.py         # Pydantic models
|   +-- middleware.py      # CORS + RequestID
+-- services/              # Background services
|   +-- task_manager.py    # Async task state
|   +-- cleanup_scheduler.py # Periodic cleanup
+-- utils/                 # Utilities
    +-- text_processor.py  # Text normalization
    +-- audio_converter.py # Format conversion
    +-- file_utils.py      # File operations
```

## Module Dependencies

```
config.py <----+----+----+----+----+----+
               |    |    |    |    |    |
exceptions.py <+----+----+----+    |    |
               |    |    |         |    |
model/         |    |    |         |    |
  loader.py ---+----|----|---------|----+
  onnx_tts.py       |    |         |
                    |    |         |
tts/                |    |         |
  engine.py --------+    |         |
  batch.py --------+-----+         |
                   |               |
api/               |               |
  schemas.py       |               |
  middleware.py    |               |
  main.py ---------+---------------+
                   |
services/          |
  task_manager.py -+
  cleanup_scheduler.py
                   |
utils/             |
  text_processor.py
  audio_converter.py
  file_utils.py
```

## Data Flow

### Synchronous Synthesis (< 100 chars)
```
Request -> validate -> synthesize -> convert -> base64 -> Response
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
| model | ModelLoader | `get_model_loader()` |
| tts | TTSEngine | `get_tts_engine()` |
| tts | BatchSynthesizer | `get_batch_synthesizer()` |
| utils | AudioConverter | `get_audio_converter()` |
| utils | TextProcessor | `get_text_processor()` |
| services | CleanupScheduler | `get_cleanup_scheduler()` |

## ONNX Model Pipeline

```
Text --> UnicodeProcessor --> text_ids, text_mask
                                    |
                                    v
Style (TTL, DP) --> DurationPredictor --> duration
                          |
                          v
                    TextEncoder --> text_emb
                          |
                          v
              VectorEstimator (N steps) --> latent
                          |
                          v
                       Vocoder --> audio (44.1kHz)
```

## External Dependencies

| Package | Purpose |
|---------|---------|
| fastapi | Web framework |
| uvicorn | ASGI server |
| pydantic | Data validation |
| onnxruntime | Model inference |
| numpy | Numerical ops |
| soundfile | WAV I/O |
| pydub | MP3 conversion |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| TTS_SERVER_HOST | 127.0.0.1 | Server bind address |
| TTS_SERVER_PORT | 8000 | Server port |
| TTS_MODEL_PATH | assets | Model directory |
| TTS_OUTPUT_DIR | output | Output directory |
| TTS_MAX_TEXT_LENGTH | 5000 | Max input chars |
| TTS_LOG_LEVEL | INFO | Logging level |

## Related Codemaps

- [Backend Details](backend.md) - API routes, middleware, services
- [Data Models](data.md) - Schemas, exceptions, task state
