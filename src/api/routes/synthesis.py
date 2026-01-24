"""Synthesis endpoints."""

from __future__ import annotations

import logging
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from pydantic import ValidationError
import soundfile as sf

from src.api.context import (
    audio_converter,
    batch_synthesizer,
    settings,
    task_manager,
    text_processor,
    tts_engine,
)
from src.api.schemas import AsyncResponse, AudioFormat, SyncResponse, SynthesizeRequest, TaskStatus
from src.exceptions import InvalidLanguageError, InvalidVoiceError, ModelError, TextTooLongError
from src.tts.batch import BatchProgress
from src.tts.engine import SynthesisOptions
from src.utils import create_zip_archive, encode_file_to_base64
from src.utils.audio_converter import ConversionOptions

logger = logging.getLogger(__name__)

router = APIRouter()


def _should_process_async(request: SynthesizeRequest) -> bool:
    """Determine if request should be processed asynchronously."""
    text_length = len(request.text)
    has_newlines = "\n" in request.text

    return text_length > 100 or (request.split_sentences and has_newlines)


async def _process_sync_synthesis(request: SynthesizeRequest) -> SyncResponse:
    """Process synthesis synchronously and return audio_base64."""
    options = SynthesisOptions(
        voice=request.voice,
        speed=request.speed,
        total_steps=request.total_steps,
        language=request.language,
    )

    result = tts_engine.synthesize(request.text, options, model=request.model.value)

    temp_file = settings.output_dir / f"sync_{result.audio_data.tobytes().hex()[:16]}.{request.format.value}"

    try:
        if request.format == AudioFormat.WAV:
            sf.write(temp_file, result.audio_data, result.sample_rate)
        else:
            conv_options = ConversionOptions(format=request.format, bitrate=request.bitrate)
            conv_result = audio_converter.convert(
                result.audio_data,
                result.sample_rate,
                temp_file,
                conv_options,
            )
            temp_file = conv_result.file_path

        audio_base64 = encode_file_to_base64(temp_file)

        return SyncResponse(
            audio_base64=audio_base64,
            duration_seconds=result.duration_seconds,
            format=request.format,
        )
    finally:
        if temp_file.exists():
            temp_file.unlink()


async def _process_async_synthesis(task_id: str, request: SynthesizeRequest) -> None:
    """Background task to process async synthesis."""
    try:
        task_manager.update_status(task_id, TaskStatus.PROCESSING)

        processed = text_processor.process(request.text, split=request.split_sentences)

        options = SynthesisOptions(
            voice=request.voice,
            speed=request.speed,
            total_steps=request.total_steps,
            language=request.language,
        )

        def progress_callback(progress: BatchProgress) -> None:
            percentage = int(progress.percentage)
            task_manager.update_progress(task_id, percentage)

        batch_result = batch_synthesizer.synthesize_batch(
            sentences=list(processed.sentences),
            options=options,
            model=request.model.value,
            progress_callback=progress_callback,
        )

        output_files: list[Path] = []
        for idx, syn_result in enumerate(batch_result.results, start=1):
            filename = f"{task_id}_{idx:03d}.{request.format.value}"
            output_path = settings.output_dir / filename

            if request.format == AudioFormat.WAV:
                sf.write(output_path, syn_result.audio_data, syn_result.sample_rate)
            else:
                conv_options = ConversionOptions(format=request.format, bitrate=request.bitrate)
                conv_result = audio_converter.convert(
                    syn_result.audio_data,
                    syn_result.sample_rate,
                    output_path,
                    conv_options,
                )
                output_path = conv_result.file_path

            output_files.append(output_path)

        if len(output_files) > 1:
            zip_path = settings.output_dir / f"{task_id}.zip"
            create_zip_archive(output_files, zip_path)
            result_path = zip_path
        else:
            result_path = output_files[0]

        task_manager.complete_task(task_id, result_path, tuple(output_files))

    except Exception as exc:
        logger.exception("Async synthesis failed for task %s", task_id)
        task_manager.fail_task(task_id, str(exc))


@router.post("/api/synthesize", response_model=SyncResponse | AsyncResponse)
async def synthesize_text(
    request: SynthesizeRequest,
    background_tasks: BackgroundTasks,
) -> SyncResponse | AsyncResponse:
    """Synthesize text to speech."""
    try:
        if _should_process_async(request):
            task = task_manager.create_task(request.model_dump())
            background_tasks.add_task(_process_async_synthesis, task.task_id, request)

            return AsyncResponse(
                task_id=task.task_id,
                status=TaskStatus.PENDING,
                message="Task created. Poll /api/status/{task_id} for progress.",
            )
        return await _process_sync_synthesis(request)

    except (InvalidVoiceError, InvalidLanguageError, TextTooLongError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ModelError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/api/synthesize/file", response_model=AsyncResponse)
async def synthesize_file(
    file: UploadFile = File(...),
    model: str = "supertonic",
    voice: str = "F1",
    language: str = "ko",
    format: AudioFormat = AudioFormat.WAV,
    bitrate: int = 192,
    speed: float = 1.0,
    total_steps: int = 5,
    split_sentences: bool = True,
    background_tasks: BackgroundTasks = None,
) -> AsyncResponse:
    """Synthesize text from uploaded file."""
    try:
        max_size = settings.max_file_size_kb * 1024
        content = await file.read()

        if len(content) > max_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Max size: {settings.max_file_size_kb}KB",
            )

        text = content.decode("utf-8")

        request = SynthesizeRequest(
            text=text,
            model=model,
            voice=voice,
            language=language,
            format=format,
            bitrate=bitrate,
            speed=speed,
            total_steps=total_steps,
            split_sentences=split_sentences,
        )

        task = task_manager.create_task(request.model_dump())
        background_tasks.add_task(_process_async_synthesis, task.task_id, request)

        return AsyncResponse(
            task_id=task.task_id,
            status=TaskStatus.PENDING,
            message="File uploaded. Processing in background.",
        )

    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be valid UTF-8 text")
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except (InvalidVoiceError, InvalidLanguageError, TextTooLongError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
