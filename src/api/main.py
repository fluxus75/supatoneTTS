"""FastAPI application for TTS service.

This module provides the main FastAPI application with all endpoints:
- Health check and metadata endpoints
- Synchronous and asynchronous TTS synthesis
- Task status and file download endpoints
- Static file serving for web UI
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from contextlib import asynccontextmanager
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import soundfile as sf

from src.api.middleware import setup_middlewares
from src.api.schemas import (
    AsyncResponse,
    AudioFormat,
    FormatsResponse,
    HealthResponse,
    LanguagesResponse,
    SyncResponse,
    SynthesizeRequest,
    TaskStatus,
    TaskStatusResponse,
    VoicesResponse,
)
from src.config import get_settings
from src.exceptions import (
    InvalidVoiceError,
    ModelError,
    TaskNotFoundError,
    TextTooLongError,
)
from src.model.loader import get_model_loader
from src.services.cleanup_scheduler import get_cleanup_scheduler
from src.services.task_manager import TaskManager
from src.tts.batch import BatchProgress, get_batch_synthesizer
from src.tts.engine import SynthesisOptions, get_tts_engine
from src.utils import (
    create_zip_archive,
    encode_file_to_base64,
    get_audio_converter,
    get_text_processor,
)
from src.utils.audio_converter import ConversionOptions

logger = logging.getLogger(__name__)

# Settings and singletons
settings = get_settings()
model_loader = get_model_loader()
tts_engine = get_tts_engine()
batch_synthesizer = get_batch_synthesizer()
audio_converter = get_audio_converter()
text_processor = get_text_processor()
task_manager = TaskManager()
cleanup_scheduler = get_cleanup_scheduler(task_manager)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown handling."""
    logger.info("Starting Supertonic TTS service...")

    validation = model_loader.validate_system()

    if not validation.onnx_files_exist:
        raise RuntimeError(
            f"Model files not found at {settings.model_path}. "
            "Download models from https://huggingface.co/Supertone/supertonic-2"
        )

    if not validation.ffmpeg_available:
        logger.warning(
            "ffmpeg not found. MP3 conversion will not be available. "
            "Install: sudo apt install ffmpeg"
        )

    logger.info("Loading TTS model...")
    model_loader.load(auto_download=False)

    logger.info("Warming up model...")
    warmup_duration = model_loader.warm_up()
    logger.info("Model warm-up completed in %.2fs", warmup_duration)

    settings.output_dir.mkdir(parents=True, exist_ok=True)

    await cleanup_scheduler.start()

    logger.info("Supertonic TTS service started successfully")
    logger.info("Available voices: %s", ", ".join(settings.available_voices[:6]))

    yield

    logger.info("Shutting down Supertonic TTS service...")

    await cleanup_scheduler.stop()

    pending = task_manager.list_tasks(status=TaskStatus.PROCESSING)
    if pending:
        logger.info(
            "Server shutting down with %d tasks in progress. "
            "FastAPI will wait for background tasks to complete.",
            len(pending),
        )

    if settings.cleanup_on_shutdown:
        from src.utils.file_utils import cleanup_old_files

        cleanup_old_files(settings.output_dir, max_age_hours=0)
        logger.info("Cleaned up all output files on shutdown")

    model_loader.unload()

    logger.info("Shutdown complete")


# Initialize application
app = FastAPI(
    title="Supertonic TTS Service",
    description="Local TTS service using Supertonic-2 ONNX models",
    version="0.1.0",
    lifespan=lifespan,
)
# Setup middlewares
setup_middlewares(app)

# UUID validation pattern for task IDs
UUID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _validate_task_id(task_id: str) -> None:
    """Validate task ID is a proper UUID format.

    Args:
        task_id: Task ID to validate.

    Raises:
        HTTPException: If task ID is not a valid UUID.
    """
    if not UUID_PATTERN.match(task_id):
        raise HTTPException(status_code=400, detail="Invalid task ID format. Must be a UUID.")


# ============================================================================
# Health & Metadata Endpoints
# ============================================================================


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check service health and model status."""
    return HealthResponse(
        status="healthy" if model_loader.is_loaded else "unhealthy",
        model_loaded=model_loader.is_loaded,
        available_voices=settings.available_voices[:6],  # Only M1-M3, F1-F3
    )


@app.get("/api/voices", response_model=VoicesResponse)
async def list_voices() -> VoicesResponse:
    """List available voice styles."""
    # Filter to only M1-M3, F1-F3
    voices = [v for v in settings.available_voices if v in ["M1", "M2", "M3", "F1", "F2", "F3"]]
    return VoicesResponse(voices=voices)


@app.get("/api/languages", response_model=LanguagesResponse)
async def list_languages() -> LanguagesResponse:
    """List supported languages."""
    return LanguagesResponse(languages=["ko", "en", "es", "pt", "fr"])


@app.get("/api/formats", response_model=FormatsResponse)
async def list_formats() -> FormatsResponse:
    """List supported audio formats."""
    return FormatsResponse(formats=["wav", "mp3"])


# ============================================================================
# TTS Synthesis Endpoints
# ============================================================================


def _should_process_async(request: SynthesizeRequest) -> bool:
    """Determine if request should be processed asynchronously.

    Async if:
    - Text > 100 characters OR
    - split_sentences=True and text contains newlines (multi-sentence)

    Args:
        request: Synthesis request.

    Returns:
        True if async processing required.
    """
    text_length = len(request.text)
    has_newlines = "\n" in request.text

    return text_length > 100 or (request.split_sentences and has_newlines)


@app.post("/api/synthesize", response_model=SyncResponse | AsyncResponse)
async def synthesize_text(
    request: SynthesizeRequest,
    background_tasks: BackgroundTasks,
) -> SyncResponse | AsyncResponse:
    """Synthesize text to speech.

    Returns synchronous response for short, single sentences.
    Returns asynchronous task ID for longer or multi-sentence text.
    """
    try:
        # Determine sync vs async
        if _should_process_async(request):
            # Async: create task and process in background
            task = task_manager.create_task(request.model_dump())
            background_tasks.add_task(_process_async_synthesis, task.task_id, request)

            return AsyncResponse(
                task_id=task.task_id,
                status=TaskStatus.PENDING,
                message="Task created. Poll /api/status/{task_id} for progress.",
            )
        else:
            # Sync: process immediately
            return await _process_sync_synthesis(request)

    except (InvalidVoiceError, TextTooLongError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ModelError as e:
        raise HTTPException(status_code=500, detail=str(e))


async def _process_sync_synthesis(request: SynthesizeRequest) -> SyncResponse:
    """Process synthesis synchronously and return audio_base64.

    Args:
        request: Synthesis request.

    Returns:
        SyncResponse with base64-encoded audio.
    """
    # Synthesize
    options = SynthesisOptions(
        voice=request.voice,
        speed=request.speed,
        total_steps=request.total_steps,
    )

    result = tts_engine.synthesize(request.text, options)

    # Save to temporary file
    temp_file = settings.output_dir / f"sync_{result.audio_data.tobytes().hex()[:16]}.{request.format.value}"

    try:
        # Convert format if needed
        if request.format == AudioFormat.WAV:
            sf.write(temp_file, result.audio_data, result.sample_rate)
        else:  # MP3
            conv_options = ConversionOptions(format=request.format, bitrate=request.bitrate)
            conv_result = audio_converter.convert(
                result.audio_data,
                result.sample_rate,
                temp_file,
                conv_options,
            )
            temp_file = conv_result.file_path

        # Encode to base64
        audio_base64 = encode_file_to_base64(temp_file)

        return SyncResponse(
            audio_base64=audio_base64,
            duration_seconds=result.duration_seconds,
            format=request.format,
        )
    finally:
        # Always clean up temp file
        if temp_file.exists():
            temp_file.unlink()


async def _process_async_synthesis(task_id: str, request: SynthesizeRequest) -> None:
    """Background task to process async synthesis.

    Args:
        task_id: Task ID to update.
        request: Synthesis request.
    """
    try:
        # Update status to processing
        task_manager.update_status(task_id, TaskStatus.PROCESSING)

        # Process text
        processed = text_processor.process(request.text, split=request.split_sentences)

        # Synthesize batch
        options = SynthesisOptions(
            voice=request.voice,
            speed=request.speed,
            total_steps=request.total_steps,
        )

        def progress_callback(progress: BatchProgress) -> None:
            """Update task progress."""
            percentage = int(progress.percentage)
            task_manager.update_progress(task_id, percentage)

        batch_result = batch_synthesizer.synthesize_batch(
            sentences=list(processed.sentences),
            options=options,
            progress_callback=progress_callback,
        )

        # Save and convert files
        output_files: list[Path] = []
        for idx, syn_result in enumerate(batch_result.results, start=1):
            filename = f"{task_id}_{idx:03d}.{request.format.value}"
            output_path = settings.output_dir / filename

            if request.format == AudioFormat.WAV:
                import soundfile as sf
                sf.write(output_path, syn_result.audio_data, syn_result.sample_rate)
            else:  # MP3
                conv_options = ConversionOptions(format=request.format, bitrate=request.bitrate)
                conv_result = audio_converter.convert(
                    syn_result.audio_data,
                    syn_result.sample_rate,
                    output_path,
                    conv_options,
                )
                output_path = conv_result.file_path

            output_files.append(output_path)

        # Create ZIP if multiple files
        if len(output_files) > 1:
            zip_path = settings.output_dir / f"{task_id}.zip"
            create_zip_archive(output_files, zip_path)
            result_path = zip_path
        else:
            result_path = output_files[0]

        # Mark task as completed
        task_manager.complete_task(task_id, result_path, tuple(output_files))

    except Exception as e:
        logger.exception("Async synthesis failed for task %s", task_id)
        task_manager.fail_task(task_id, str(e))


@app.post("/api/synthesize/file", response_model=AsyncResponse)
async def synthesize_file(
    file: UploadFile = File(...),
    voice: str = "F1",
    language: str = "ko",
    format: AudioFormat = AudioFormat.WAV,
    bitrate: int = 192,
    speed: float = 1.0,
    total_steps: int = 5,
    split_sentences: bool = True,
    background_tasks: BackgroundTasks = None,
) -> AsyncResponse:
    """Synthesize text from uploaded file.

    Always processes asynchronously.
    """
    try:
        # Read file content with size limit (prevent memory exhaustion)
        max_size = settings.max_file_size_kb * 1024
        content = await file.read()

        if len(content) > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max size: {settings.max_file_size_kb}KB",
            )

        text = content.decode("utf-8")

        # Create request
        request = SynthesizeRequest(
            text=text,
            voice=voice,
            language=language,
            format=format,
            bitrate=bitrate,
            speed=speed,
            total_steps=total_steps,
            split_sentences=split_sentences,
        )

        # Create task and process in background
        task = task_manager.create_task(request.model_dump())
        background_tasks.add_task(_process_async_synthesis, task.task_id, request)

        return AsyncResponse(
            task_id=task.task_id,
            status=TaskStatus.PENDING,
            message="File uploaded. Processing in background.",
        )

    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be valid UTF-8 text")
    except (InvalidVoiceError, TextTooLongError) as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================================
# Task Status & Download Endpoints
# ============================================================================


@app.get("/api/status/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str) -> TaskStatusResponse:
    """Get status of an async task."""
    _validate_task_id(task_id)
    try:
        task = task_manager.get_task(task_id)
        return TaskStatusResponse(
            task_id=task.task_id,
            status=task.status,
            progress=task.progress,
            created_at=task.created_at,
            updated_at=task.updated_at,
            file_path=str(task.file_path) if task.file_path else None,
            error=task.error,
        )
    except TaskNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/download/{task_id}")
async def download_task_result(task_id: str) -> FileResponse:
    """Download the result file for a completed task."""
    _validate_task_id(task_id)
    try:
        task = task_manager.get_task(task_id)

        if task.status != TaskStatus.COMPLETED:
            raise HTTPException(
                status_code=400,
                detail=f"Task not completed. Current status: {task.status.value}",
            )

        if task.file_path is None or not task.file_path.exists():
            raise HTTPException(status_code=404, detail="Result file not found")

        return FileResponse(
            path=task.file_path,
            filename=task.file_path.name,
            media_type="application/octet-stream",
        )

    except TaskNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/download/{task_id}/zip")
async def download_task_result_zip(task_id: str) -> FileResponse:
    """Download task result as ZIP (creates ZIP if not already zipped)."""
    _validate_task_id(task_id)
    try:
        task = task_manager.get_task(task_id)

        if task.status != TaskStatus.COMPLETED:
            raise HTTPException(
                status_code=400,
                detail=f"Task not completed. Current status: {task.status.value}",
            )

        if task.file_path is None or not task.file_path.exists():
            raise HTTPException(status_code=404, detail="Result file not found")

        # If already a ZIP, return it
        if task.file_path.suffix == ".zip":
            return FileResponse(
                path=task.file_path,
                filename=task.file_path.name,
                media_type="application/zip",
            )

        # Otherwise, create ZIP from single file
        zip_path = task.file_path.parent / f"{task_id}.zip"
        if not zip_path.exists():
            create_zip_archive([task.file_path], zip_path)

        return FileResponse(
            path=zip_path,
            filename=zip_path.name,
            media_type="application/zip",
        )

    except TaskNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ============================================================================
# Static Files (Web UI)
# ============================================================================


# Mount static files if directory exists
static_dir = Path("static")
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
    logger.info("Static files mounted from %s", static_dir)
else:
    logger.warning("Static directory not found: %s", static_dir)


# ============================================================================
# Error Handlers
# ============================================================================


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Any, exc: HTTPException) -> JSONResponse:
    """Handle HTTP exceptions with structured error response."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "error_code": f"HTTP_{exc.status_code}",
        },
    )
