"""Task status and download endpoints."""

from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.api.context import task_manager
from src.api.schemas import TaskStatus, TaskStatusResponse
from src.exceptions import TaskNotFoundError
from src.utils import create_zip_archive

router = APIRouter()

UUID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def _validate_task_id(task_id: str) -> None:
    """Validate task ID is a proper UUID format."""
    if not UUID_PATTERN.match(task_id):
        raise HTTPException(status_code=400, detail="Invalid task ID format. Must be a UUID.")


@router.get("/api/status/{task_id}", response_model=TaskStatusResponse)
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
    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/api/download/{task_id}")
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

    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/api/download/{task_id}/zip")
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

        if task.file_path.suffix == ".zip":
            return FileResponse(
                path=task.file_path,
                filename=task.file_path.name,
                media_type="application/zip",
            )

        zip_path = task.file_path.parent / f"{task_id}.zip"
        if not zip_path.exists():
            create_zip_archive([task.file_path], zip_path)

        return FileResponse(
            path=zip_path,
            filename=zip_path.name,
            media_type="application/zip",
        )

    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
