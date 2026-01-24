"""Task state management for async TTS operations."""

import logging
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.api.schemas import TaskStatus
from src.config import get_settings
from src.exceptions import TaskNotFoundError

logger = logging.getLogger(__name__)


@dataclass
class Task:
    """Represents an async TTS task."""

    task_id: str
    status: TaskStatus
    progress: int
    created_at: datetime
    updated_at: datetime
    request_data: dict[str, Any]
    file_path: Path | None = None
    output_files: tuple[Path, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert task to dictionary."""
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "progress": self.progress,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "file_path": str(self.file_path) if self.file_path else None,
            "output_files": [str(path) for path in self.output_files],
            "error": self.error,
        }


@dataclass
class TaskManager:
    """Manages async TTS task state."""

    _tasks: dict[str, Task] = field(default_factory=dict)
    _max_tasks: int | None = None

    def __post_init__(self) -> None:
        """Initialize TaskManager with settings defaults."""
        if self._max_tasks is None:
            self._max_tasks = get_settings().max_tasks

    def create_task(self, request_data: dict[str, Any]) -> Task:
        """Create a new task and return it."""
        if self._max_tasks is not None and len(self._tasks) >= self._max_tasks:
            self._evict_oldest_completed()

        now = datetime.now()
        task = Task(
            task_id=str(uuid4()),
            status=TaskStatus.PENDING,
            progress=0,
            created_at=now,
            updated_at=now,
            request_data=request_data,
        )
        self._tasks[task.task_id] = task
        return task

    def get_task(self, task_id: str) -> Task:
        """Get a task by ID."""
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskNotFoundError(task_id)
        return task

    def update_status(self, task_id: str, status: TaskStatus) -> Task:
        """Update task status."""
        task = self.get_task(task_id)
        return self._update_task(
            task,
            status=status,
        )

    def update_progress(self, task_id: str, progress: int) -> Task:
        """Update task progress (0-100)."""
        task = self.get_task(task_id)
        return self._update_task(
            task,
            progress=max(0, min(100, progress)),
        )

    def complete_task(
        self,
        task_id: str,
        file_path: Path,
        output_files: tuple[Path, ...] = (),
    ) -> Task:
        """Mark task as completed with result file."""
        task = self.get_task(task_id)
        return self._update_task(
            task,
            status=TaskStatus.COMPLETED,
            progress=100,
            file_path=file_path,
            output_files=output_files,
            request_data={},
        )

    def fail_task(self, task_id: str, error: str) -> Task:
        """Mark task as failed with error message."""
        task = self.get_task(task_id)
        return self._update_task(
            task,
            status=TaskStatus.FAILED,
            error=error,
        )

    def delete_task(self, task_id: str) -> None:
        """Delete a task by ID."""
        if task_id in self._tasks:
            del self._tasks[task_id]

    def list_tasks(
        self,
        status: TaskStatus | None = None,
    ) -> list[Task]:
        """List all tasks, optionally filtered by status."""
        tasks = list(self._tasks.values())
        if status is not None:
            tasks = [t for t in tasks if t.status == status]
        return sorted(tasks, key=lambda t: t.created_at, reverse=True)

    def cleanup_task_files(self, task_id: str) -> int:
        """Remove all files associated with a task."""
        task = self._tasks.get(task_id)
        if task is None:
            return 0

        removed = 0

        for file_path in task.output_files:
            if file_path.exists():
                try:
                    file_path.unlink()
                    removed += 1
                except Exception as e:
                    logger.warning("Failed to remove %s: %s", file_path, e)

        if task.file_path and task.file_path.exists():
            try:
                task.file_path.unlink()
                removed += 1
            except Exception as e:
                logger.warning("Failed to remove %s: %s", task.file_path, e)

        return removed

    def cleanup_old_tasks(self, max_age_hours: int) -> int:
        """Remove completed/failed tasks older than max_age_hours."""
        now = datetime.now()
        old_task_ids = [
            task_id
            for task_id, task in self._tasks.items()
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
            and (now - task.updated_at).total_seconds() > max_age_hours * 3600
        ]
        total_files_removed = 0
        for task_id in old_task_ids:
            total_files_removed += self.cleanup_task_files(task_id)
            del self._tasks[task_id]

        if old_task_ids:
            logger.info(
                "Cleaned up %d old tasks, %d files removed",
                len(old_task_ids),
                total_files_removed,
            )

        return len(old_task_ids)

    def _update_task(
        self,
        task: Task,
        **kwargs: Any,
    ) -> Task:
        """Update task fields and timestamp (immutable)."""
        updates = {k: v for k, v in kwargs.items() if v is not None}
        updated_task = replace(task, updated_at=datetime.now(), **updates)
        self._tasks[task.task_id] = updated_task
        return updated_task

    def _evict_oldest_completed(self) -> int:
        """Remove oldest completed tasks to make room."""
        completed = [
            t for t in self._tasks.values()
            if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
        ]

        if not completed:
            logger.warning(
                "Task limit reached (%d) but no completed tasks to evict",
                self._max_tasks,
            )
            return 0

        completed.sort(key=lambda t: t.updated_at)
        to_remove = max(1, len(completed) // 10)
        total_files_removed = 0

        for task in completed[:to_remove]:
            total_files_removed += self.cleanup_task_files(task.task_id)
            del self._tasks[task.task_id]

        logger.info(
            "Evicted %d old tasks to free memory (%d files removed)",
            to_remove,
            total_files_removed,
        )
        return to_remove
