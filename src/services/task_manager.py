"""Task state management for async TTS operations."""

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.api.schemas import TaskStatus
from src.exceptions import TaskNotFoundError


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
            "error": self.error,
        }


@dataclass
class TaskManager:
    """Manages async TTS task state."""

    _tasks: dict[str, Task] = field(default_factory=dict)

    def create_task(self, request_data: dict[str, Any]) -> Task:
        """Create a new task and return it."""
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

    def complete_task(self, task_id: str, file_path: Path) -> Task:
        """Mark task as completed with result file."""
        task = self.get_task(task_id)
        return self._update_task(
            task,
            status=TaskStatus.COMPLETED,
            progress=100,
            file_path=file_path,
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

    def cleanup_old_tasks(self, max_age_hours: int) -> int:
        """Remove tasks older than max_age_hours. Returns count of removed tasks."""
        now = datetime.now()
        old_task_ids = [
            task_id
            for task_id, task in self._tasks.items()
            if (now - task.created_at).total_seconds() > max_age_hours * 3600
        ]
        for task_id in old_task_ids:
            del self._tasks[task_id]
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
