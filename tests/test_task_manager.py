"""Tests for TaskManager."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.api.schemas import TaskStatus
from src.exceptions import TaskNotFoundError
from src.services.task_manager import TaskManager


class TestTaskManager:
    """Test cases for TaskManager."""

    def test_create_task(
        self, task_manager: TaskManager, sample_request_data: dict
    ) -> None:
        """Test creating a new task."""
        task = task_manager.create_task(sample_request_data)

        assert task.task_id is not None
        assert task.status == TaskStatus.PENDING
        assert task.progress == 0
        assert task.request_data == sample_request_data

    def test_get_task(
        self, task_manager: TaskManager, sample_request_data: dict
    ) -> None:
        """Test retrieving a task by ID."""
        created = task_manager.create_task(sample_request_data)
        retrieved = task_manager.get_task(created.task_id)

        assert retrieved.task_id == created.task_id
        assert retrieved.status == created.status

    def test_get_task_not_found(self, task_manager: TaskManager) -> None:
        """Test retrieving a non-existent task raises error."""
        with pytest.raises(TaskNotFoundError):
            task_manager.get_task("non-existent-id")

    def test_update_status(
        self, task_manager: TaskManager, sample_request_data: dict
    ) -> None:
        """Test updating task status."""
        task = task_manager.create_task(sample_request_data)
        updated = task_manager.update_status(task.task_id, TaskStatus.PROCESSING)

        assert updated.status == TaskStatus.PROCESSING

    def test_update_progress(
        self, task_manager: TaskManager, sample_request_data: dict
    ) -> None:
        """Test updating task progress."""
        task = task_manager.create_task(sample_request_data)
        updated = task_manager.update_progress(task.task_id, 50)

        assert updated.progress == 50

    def test_complete_task(
        self,
        task_manager: TaskManager,
        sample_request_data: dict,
        temp_dir: Path,
    ) -> None:
        """Test completing a task with result file."""
        task = task_manager.create_task(sample_request_data)
        file_path = temp_dir / "output.wav"
        file_path.touch()

        completed = task_manager.complete_task(task.task_id, file_path)

        assert completed.status == TaskStatus.COMPLETED
        assert completed.progress == 100
        assert completed.file_path == file_path
        assert completed.request_data == {}

    def test_fail_task(
        self, task_manager: TaskManager, sample_request_data: dict
    ) -> None:
        """Test marking a task as failed."""
        task = task_manager.create_task(sample_request_data)
        failed = task_manager.fail_task(task.task_id, "Something went wrong")

        assert failed.status == TaskStatus.FAILED
        assert failed.error == "Something went wrong"

    def test_list_tasks(
        self, task_manager: TaskManager, sample_request_data: dict
    ) -> None:
        """Test listing all tasks."""
        task_manager.create_task(sample_request_data)
        task_manager.create_task(sample_request_data)

        tasks = task_manager.list_tasks()

        assert len(tasks) == 2

    def test_list_tasks_filtered(
        self, task_manager: TaskManager, sample_request_data: dict
    ) -> None:
        """Test listing tasks filtered by status."""
        task1 = task_manager.create_task(sample_request_data)
        task_manager.create_task(sample_request_data)
        task_manager.update_status(task1.task_id, TaskStatus.PROCESSING)

        pending = task_manager.list_tasks(status=TaskStatus.PENDING)
        processing = task_manager.list_tasks(status=TaskStatus.PROCESSING)

        assert len(pending) == 1
        assert len(processing) == 1

    def test_delete_task(
        self, task_manager: TaskManager, sample_request_data: dict[str, Any]
    ) -> None:
        """Test deleting a task."""
        task = task_manager.create_task(sample_request_data)
        task_manager.delete_task(task.task_id)

        with pytest.raises(TaskNotFoundError):
            task_manager.get_task(task.task_id)

    def test_cleanup_old_tasks(
        self, task_manager: TaskManager, sample_request_data: dict[str, Any]
    ) -> None:
        """Test removing tasks older than max age."""
        old_time = datetime.now() - timedelta(hours=3)
        with patch("src.services.task_manager.datetime") as mock_dt:
            mock_dt.now.return_value = old_time
            old_task = task_manager.create_task(sample_request_data)
            task_manager.update_status(old_task.task_id, TaskStatus.COMPLETED)

        new_task = task_manager.create_task(sample_request_data)

        removed_count = task_manager.cleanup_old_tasks(max_age_hours=1)

        assert removed_count == 1
        with pytest.raises(TaskNotFoundError):
            task_manager.get_task(old_task.task_id)
        assert task_manager.get_task(new_task.task_id) is not None

    def test_cleanup_no_old_tasks(
        self, task_manager: TaskManager, sample_request_data: dict[str, Any]
    ) -> None:
        """Test cleanup when no tasks are old enough."""
        task_manager.create_task(sample_request_data)
        task_manager.create_task(sample_request_data)

        removed_count = task_manager.cleanup_old_tasks(max_age_hours=1)

        assert removed_count == 0
        assert len(task_manager.list_tasks()) == 2
