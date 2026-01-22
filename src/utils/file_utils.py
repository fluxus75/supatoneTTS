"""File utility functions for TTS service.

This module provides utilities for:
- Base64 encoding of files
- ZIP archive creation
- File cleanup operations
"""

from __future__ import annotations

import base64
import logging
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)


def encode_file_to_base64(file_path: Path | str) -> str:
    """Encode file contents to base64 string.

    Args:
        file_path: Path to file to encode.

    Returns:
        Base64-encoded string of file contents.

    Raises:
        FileNotFoundError: If file doesn't exist.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "rb") as f:
        content = f.read()

    return base64.b64encode(content).decode("utf-8")


def create_zip_archive(
    files: list[Path],
    output_path: Path | str,
    base_dir: Path | None = None,
) -> Path:
    """Create ZIP archive from list of files.

    Args:
        files: List of file paths to include in ZIP.
        output_path: Path for output ZIP file.
        base_dir: Optional base directory for preserving relative paths.
                 If None, only filenames are stored.

    Returns:
        Path to created ZIP file.

    Raises:
        ValueError: If files list is empty.
        FileNotFoundError: If any file doesn't exist.
    """
    if not files:
        raise ValueError("Cannot create ZIP from empty file list")

    output_path = Path(output_path)

    # Check all files exist
    for file_path in files:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create ZIP
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            # Determine archive name
            if base_dir is not None:
                try:
                    arcname = file_path.relative_to(base_dir)
                except ValueError:
                    # File is not relative to base_dir, use filename only
                    arcname = file_path.name
            else:
                arcname = file_path.name

            zf.write(file_path, arcname=str(arcname))

    logger.info("Created ZIP archive: %s (%d files)", output_path, len(files))

    return output_path


def cleanup_old_files(directory: Path | str, max_age_hours: int) -> int:
    """Remove files older than specified age from directory.

    Args:
        directory: Directory to clean up.
        max_age_hours: Maximum file age in hours.

    Returns:
        Number of files removed.
    """
    directory = Path(directory)

    if not directory.exists():
        return 0

    cutoff_time = datetime.now() - timedelta(hours=max_age_hours)
    removed_count = 0

    for file_path in directory.iterdir():
        # Skip directories
        if not file_path.is_file():
            continue

        # Check file age
        mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
        if mtime < cutoff_time:
            try:
                file_path.unlink()
                removed_count += 1
                logger.debug("Removed old file: %s", file_path)
            except Exception as e:
                logger.warning("Failed to remove file %s: %s", file_path, e)

    if removed_count > 0:
        logger.info("Cleaned up %d old files from %s", removed_count, directory)

    return removed_count


def get_file_size(file_path: Path | str) -> int:
    """Get file size in bytes.

    Args:
        file_path: Path to file.

    Returns:
        File size in bytes.

    Raises:
        FileNotFoundError: If file doesn't exist.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    return file_path.stat().st_size
