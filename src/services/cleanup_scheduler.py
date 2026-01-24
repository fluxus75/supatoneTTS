"""Periodic cleanup scheduler using asyncio."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from src.config import get_settings
from src.utils.file_utils import cleanup_old_files

if TYPE_CHECKING:
    from src.services.task_manager import TaskManager

logger = logging.getLogger(__name__)

_cleanup_scheduler: "CleanupScheduler | None" = None


class CleanupScheduler:
    """Periodic cleanup scheduler using asyncio.

    Runs cleanup tasks at regular intervals without external dependencies.
    """

    def __init__(
        self,
        task_manager: TaskManager,
        interval_minutes: int = 30,
    ) -> None:
        self._task_manager = task_manager
        self._interval_seconds = interval_minutes * 60
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._settings = get_settings()

    async def start(self) -> None:
        """Start the cleanup scheduler."""
        if self._running:
            logger.warning("Cleanup scheduler already running")
            return

        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info(
            "Cleanup scheduler started (interval: %d minutes)",
            self._interval_seconds // 60,
        )

    async def stop(self) -> None:
        """Stop the cleanup scheduler gracefully."""
        self._running = False

        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        logger.info("Cleanup scheduler stopped")

    async def _run_loop(self) -> None:
        """Main cleanup loop."""
        while self._running:
            try:
                await asyncio.sleep(self._interval_seconds)

                if not self._running:
                    break

                await self._perform_cleanup()

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Cleanup task failed, will retry next interval")

    async def _perform_cleanup(self) -> None:
        """Perform the actual cleanup operations."""
        logger.debug("Starting periodic cleanup...")

        max_age = self._settings.temp_file_max_age_hours
        output_dir = self._settings.output_dir

        files_removed = cleanup_old_files(output_dir, max_age)
        tasks_removed = self._task_manager.cleanup_old_tasks(max_age)

        if files_removed > 0 or tasks_removed > 0:
            logger.info(
                "Periodic cleanup complete: %d files, %d tasks removed",
                files_removed,
                tasks_removed,
            )

    async def run_now(self) -> None:
        """Trigger immediate cleanup (for testing or manual trigger)."""
        await self._perform_cleanup()


def get_cleanup_scheduler(task_manager: TaskManager) -> CleanupScheduler:
    """Get singleton cleanup scheduler instance."""
    global _cleanup_scheduler

    settings = get_settings()
    if _cleanup_scheduler is None:
        _cleanup_scheduler = CleanupScheduler(
            task_manager=task_manager,
            interval_minutes=settings.cleanup_interval_minutes,
        )
    elif _cleanup_scheduler._task_manager is not task_manager:
        logger.warning(
            "Cleanup scheduler requested with a different task manager; "
            "recreating scheduler instance",
        )
        _cleanup_scheduler = CleanupScheduler(
            task_manager=task_manager,
            interval_minutes=settings.cleanup_interval_minutes,
        )

    return _cleanup_scheduler


def reset_cleanup_scheduler() -> None:
    """Reset the cleanup scheduler singleton (useful for tests)."""
    global _cleanup_scheduler
    _cleanup_scheduler = None
