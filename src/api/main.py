"""FastAPI application for TTS service.

This module provides the main FastAPI application with all endpoints:
- Health check and metadata endpoints
- Synchronous and asynchronous TTS synthesis
- Task status and file download endpoints
- Static file serving for web UI
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.context import cleanup_scheduler, model_loader, model_registry, settings, task_manager
from src.api.middleware import setup_middlewares
from src.api.schemas import TaskStatus
from src.api.routes.metadata import router as metadata_router
from src.api.routes.models import router as models_router
from src.api.routes.synthesis import router as synthesis_router
from src.api.routes.tasks import router as tasks_router
from src.model.interfaces import ModelType

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown handling."""
    logger.info("Starting Supertonic TTS service...")

    default_model = ModelType(settings.default_model)
    if default_model == ModelType.SUPERTONIC:
        validation = model_loader.validate_system()

        if not validation.onnx_files_exist:
            raise RuntimeError(
                f"Model files not found at {settings.model_path}. "
                "Download models from https://huggingface.co/Supertone/supertonic-2"
            )

    if shutil.which("ffmpeg") is None:
        logger.warning(
            "ffmpeg not found. MP3 conversion will not be available. "
            "Install: sudo apt install ffmpeg"
        )

    logger.info("Loading default TTS model...")
    model_registry.activate_model(default_model)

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

    if model_registry.active_model is not None:
        model_registry.deactivate_model(model_registry.active_model)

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
app.include_router(metadata_router)
app.include_router(models_router)
app.include_router(synthesis_router)
app.include_router(tasks_router)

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
