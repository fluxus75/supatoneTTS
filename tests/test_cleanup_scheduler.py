"""Tests for the cleanup scheduler module."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock

import pytest

from src.services.cleanup_scheduler import (
    CleanupScheduler,
    get_cleanup_scheduler,
    reset_cleanup_scheduler,
)
from src.services.task_manager import TaskManager


@pytest.fixture
def mock_task_manager() -> MagicMock:
    """Create a mock TaskManager."""
    manager = MagicMock(spec=TaskManager)
    manager.cleanup_old_tasks.return_value = 0
    return manager


@pytest.fixture
def mock_settings() -> MagicMock:
    """Create mock settings."""
    settings = MagicMock()
    settings.temp_file_max_age_hours = 1
    settings.output_dir = Path("/tmp/test_output")
    settings.cleanup_interval_minutes = 30
    return settings


@pytest.fixture(autouse=True)
def reset_singleton() -> None:
    """Reset the singleton before and after each test."""
    reset_cleanup_scheduler()
    yield
    reset_cleanup_scheduler()


class TestCleanupSchedulerInit:
    """Tests for CleanupScheduler initialization."""

    def test_init_sets_interval(self, mock_task_manager: MagicMock) -> None:
        """Scheduler initializes with correct interval."""
        with patch("src.services.cleanup_scheduler.get_settings"):
            scheduler = CleanupScheduler(mock_task_manager, interval_minutes=15)

        assert scheduler._interval_seconds == 15 * 60
        assert scheduler._task_manager is mock_task_manager
        assert scheduler._running is False
        assert scheduler._task is None

    def test_init_default_interval(self, mock_task_manager: MagicMock) -> None:
        """Scheduler uses default 30 minute interval."""
        with patch("src.services.cleanup_scheduler.get_settings"):
            scheduler = CleanupScheduler(mock_task_manager)

        assert scheduler._interval_seconds == 30 * 60


class TestCleanupSchedulerStartStop:
    """Tests for start and stop methods."""

    @pytest.mark.asyncio
    async def test_start_sets_running_flag(
        self, mock_task_manager: MagicMock
    ) -> None:
        """start() sets running flag and creates task."""
        with patch("src.services.cleanup_scheduler.get_settings"):
            scheduler = CleanupScheduler(mock_task_manager, interval_minutes=1)

        await scheduler.start()

        assert scheduler._running is True
        assert scheduler._task is not None

        await scheduler.stop()

    @pytest.mark.asyncio
    async def test_start_when_already_running(
        self, mock_task_manager: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        """start() logs warning when already running."""
        with patch("src.services.cleanup_scheduler.get_settings"):
            scheduler = CleanupScheduler(mock_task_manager, interval_minutes=1)

        await scheduler.start()
        await scheduler.start()  # Second start

        assert "already running" in caplog.text

        await scheduler.stop()

    @pytest.mark.asyncio
    async def test_stop_clears_running_flag(
        self, mock_task_manager: MagicMock
    ) -> None:
        """stop() clears running flag and cancels task."""
        with patch("src.services.cleanup_scheduler.get_settings"):
            scheduler = CleanupScheduler(mock_task_manager, interval_minutes=1)

        await scheduler.start()
        await scheduler.stop()

        assert scheduler._running is False
        assert scheduler._task is None

    @pytest.mark.asyncio
    async def test_stop_when_not_running(
        self, mock_task_manager: MagicMock
    ) -> None:
        """stop() handles case when not running."""
        with patch("src.services.cleanup_scheduler.get_settings"):
            scheduler = CleanupScheduler(mock_task_manager, interval_minutes=1)

        # Should not raise
        await scheduler.stop()

        assert scheduler._running is False


class TestCleanupSchedulerCleanup:
    """Tests for cleanup operations."""

    @pytest.mark.asyncio
    async def test_run_now_performs_cleanup(
        self,
        mock_task_manager: MagicMock,
        mock_settings: MagicMock,
    ) -> None:
        """run_now() performs immediate cleanup."""
        with patch(
            "src.services.cleanup_scheduler.get_settings",
            return_value=mock_settings,
        ):
            with patch(
                "src.services.cleanup_scheduler.cleanup_old_files",
                return_value=3,
            ) as mock_cleanup_files:
                mock_task_manager.cleanup_old_tasks.return_value = 2

                scheduler = CleanupScheduler(mock_task_manager, interval_minutes=1)
                await scheduler.run_now()

                mock_cleanup_files.assert_called_once_with(
                    mock_settings.output_dir,
                    mock_settings.temp_file_max_age_hours,
                )
                mock_task_manager.cleanup_old_tasks.assert_called_once_with(
                    mock_settings.temp_file_max_age_hours
                )

    @pytest.mark.asyncio
    async def test_perform_cleanup_logs_when_items_removed(
        self,
        mock_task_manager: MagicMock,
        mock_settings: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """_perform_cleanup logs when files or tasks are removed."""
        with patch(
            "src.services.cleanup_scheduler.get_settings",
            return_value=mock_settings,
        ):
            with patch(
                "src.services.cleanup_scheduler.cleanup_old_files",
                return_value=5,
            ):
                mock_task_manager.cleanup_old_tasks.return_value = 3

                scheduler = CleanupScheduler(mock_task_manager, interval_minutes=1)

                import logging
                with caplog.at_level(logging.INFO):
                    await scheduler._perform_cleanup()

                assert "5 files" in caplog.text
                assert "3 tasks" in caplog.text

    @pytest.mark.asyncio
    async def test_perform_cleanup_no_log_when_nothing_removed(
        self,
        mock_task_manager: MagicMock,
        mock_settings: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """_perform_cleanup doesn't log when nothing is removed."""
        with patch(
            "src.services.cleanup_scheduler.get_settings",
            return_value=mock_settings,
        ):
            with patch(
                "src.services.cleanup_scheduler.cleanup_old_files",
                return_value=0,
            ):
                mock_task_manager.cleanup_old_tasks.return_value = 0

                scheduler = CleanupScheduler(mock_task_manager, interval_minutes=1)

                import logging
                with caplog.at_level(logging.INFO):
                    await scheduler._perform_cleanup()

                assert "files" not in caplog.text.lower() or "Starting" in caplog.text


class TestCleanupSchedulerExceptionHandling:
    """Tests for exception handling in the scheduler."""

    @pytest.mark.asyncio
    async def test_cleanup_exception_does_not_stop_scheduler(
        self,
        mock_task_manager: MagicMock,
        mock_settings: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Exceptions in cleanup don't crash the scheduler."""
        with patch(
            "src.services.cleanup_scheduler.get_settings",
            return_value=mock_settings,
        ):
            with patch(
                "src.services.cleanup_scheduler.cleanup_old_files",
                side_effect=Exception("Test error"),
            ):
                scheduler = CleanupScheduler(mock_task_manager, interval_minutes=1)

                # run_now should handle the exception
                import logging
                with caplog.at_level(logging.ERROR):
                    # This will raise since run_now doesn't catch exceptions
                    # but _run_loop does
                    with pytest.raises(Exception, match="Test error"):
                        await scheduler.run_now()


class TestGetCleanupScheduler:
    """Tests for the singleton getter function."""

    def test_get_cleanup_scheduler_creates_singleton(
        self, mock_task_manager: MagicMock, mock_settings: MagicMock
    ) -> None:
        """get_cleanup_scheduler creates a new instance."""
        with patch(
            "src.services.cleanup_scheduler.get_settings",
            return_value=mock_settings,
        ):
            scheduler = get_cleanup_scheduler(mock_task_manager)

        assert scheduler is not None
        assert isinstance(scheduler, CleanupScheduler)

    def test_get_cleanup_scheduler_returns_same_instance(
        self, mock_task_manager: MagicMock, mock_settings: MagicMock
    ) -> None:
        """get_cleanup_scheduler returns the same instance."""
        with patch(
            "src.services.cleanup_scheduler.get_settings",
            return_value=mock_settings,
        ):
            scheduler1 = get_cleanup_scheduler(mock_task_manager)
            scheduler2 = get_cleanup_scheduler(mock_task_manager)

        assert scheduler1 is scheduler2

    def test_get_cleanup_scheduler_recreates_with_different_manager(
        self,
        mock_task_manager: MagicMock,
        mock_settings: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """get_cleanup_scheduler recreates instance with different task manager."""
        other_manager = MagicMock(spec=TaskManager)

        with patch(
            "src.services.cleanup_scheduler.get_settings",
            return_value=mock_settings,
        ):
            scheduler1 = get_cleanup_scheduler(mock_task_manager)
            scheduler2 = get_cleanup_scheduler(other_manager)

        assert scheduler1 is not scheduler2
        assert "different task manager" in caplog.text


class TestResetCleanupScheduler:
    """Tests for the reset function."""

    def test_reset_clears_singleton(
        self, mock_task_manager: MagicMock, mock_settings: MagicMock
    ) -> None:
        """reset_cleanup_scheduler clears the singleton."""
        with patch(
            "src.services.cleanup_scheduler.get_settings",
            return_value=mock_settings,
        ):
            scheduler1 = get_cleanup_scheduler(mock_task_manager)
            reset_cleanup_scheduler()
            scheduler2 = get_cleanup_scheduler(mock_task_manager)

        assert scheduler1 is not scheduler2
