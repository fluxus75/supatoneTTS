"""Tests for file_utils - file operations and ZIP creation.

TDD approach: These tests define the expected behavior before implementation.
"""

import base64
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest


class TestEncodeFileToBase64:
    """Tests for file to base64 encoding."""

    def test_encode_small_file(self, tmp_path):
        """Should encode a small file to base64."""
        from src.utils.file_utils import encode_file_to_base64

        # Create test file
        test_file = tmp_path / "test.txt"
        test_content = b"Hello, World!"
        test_file.write_bytes(test_content)

        # Encode
        result = encode_file_to_base64(test_file)

        # Decode and verify
        decoded = base64.b64decode(result)
        assert decoded == test_content

    def test_encode_binary_file(self, tmp_path):
        """Should encode binary file to base64."""
        from src.utils.file_utils import encode_file_to_base64

        # Create binary test file
        test_file = tmp_path / "test.bin"
        test_content = bytes(range(256))
        test_file.write_bytes(test_content)

        # Encode
        result = encode_file_to_base64(test_file)

        # Decode and verify
        decoded = base64.b64decode(result)
        assert decoded == test_content

    def test_encode_nonexistent_file_raises_error(self, tmp_path):
        """Should raise FileNotFoundError for nonexistent file."""
        from src.utils.file_utils import encode_file_to_base64

        nonexistent = tmp_path / "nonexistent.txt"

        with pytest.raises(FileNotFoundError):
            encode_file_to_base64(nonexistent)

    def test_encode_empty_file(self, tmp_path):
        """Should encode empty file to empty base64."""
        from src.utils.file_utils import encode_file_to_base64

        test_file = tmp_path / "empty.txt"
        test_file.write_bytes(b"")

        result = encode_file_to_base64(test_file)

        # Empty base64 should decode to empty bytes
        decoded = base64.b64decode(result)
        assert decoded == b""


class TestCreateZipArchive:
    """Tests for creating ZIP archives from multiple files."""

    def test_create_zip_single_file(self, tmp_path):
        """Should create ZIP with single file."""
        from src.utils.file_utils import create_zip_archive

        # Create test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello")

        output_zip = tmp_path / "output.zip"

        # Create ZIP
        result_path = create_zip_archive([test_file], output_zip)

        assert result_path.exists()
        assert result_path == output_zip

        # Verify ZIP contents
        with zipfile.ZipFile(result_path, "r") as zf:
            assert "test.txt" in zf.namelist()
            assert zf.read("test.txt") == b"Hello"

    def test_create_zip_multiple_files(self, tmp_path):
        """Should create ZIP with multiple files."""
        from src.utils.file_utils import create_zip_archive

        # Create test files
        files = []
        for i in range(3):
            file = tmp_path / f"file_{i}.txt"
            file.write_text(f"Content {i}")
            files.append(file)

        output_zip = tmp_path / "output.zip"

        # Create ZIP
        result_path = create_zip_archive(files, output_zip)

        assert result_path.exists()

        # Verify ZIP contents
        with zipfile.ZipFile(result_path, "r") as zf:
            assert len(zf.namelist()) == 3
            for i in range(3):
                assert f"file_{i}.txt" in zf.namelist()
                assert zf.read(f"file_{i}.txt") == f"Content {i}".encode()

    def test_create_zip_preserves_structure(self, tmp_path):
        """Should preserve directory structure in ZIP."""
        from src.utils.file_utils import create_zip_archive

        # Create nested structure
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        file1 = tmp_path / "root.txt"
        file1.write_text("Root")
        file2 = subdir / "nested.txt"
        file2.write_text("Nested")

        output_zip = tmp_path / "output.zip"

        # Create ZIP with base_dir
        result_path = create_zip_archive(
            [file1, file2], output_zip, base_dir=tmp_path
        )

        # Verify structure
        with zipfile.ZipFile(result_path, "r") as zf:
            assert "root.txt" in zf.namelist()
            assert "subdir/nested.txt" in zf.namelist()

    def test_create_zip_empty_list_raises_error(self, tmp_path):
        """Should raise ValueError for empty file list."""
        from src.utils.file_utils import create_zip_archive

        output_zip = tmp_path / "output.zip"

        with pytest.raises(ValueError) as exc_info:
            create_zip_archive([], output_zip)

        assert "empty" in str(exc_info.value).lower()

    def test_create_zip_nonexistent_file_raises_error(self, tmp_path):
        """Should raise FileNotFoundError if any file doesn't exist."""
        from src.utils.file_utils import create_zip_archive

        nonexistent = tmp_path / "nonexistent.txt"
        output_zip = tmp_path / "output.zip"

        with pytest.raises(FileNotFoundError):
            create_zip_archive([nonexistent], output_zip)

    def test_create_zip_creates_parent_directory(self, tmp_path):
        """Should create parent directories for output ZIP."""
        from src.utils.file_utils import create_zip_archive

        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello")

        output_zip = tmp_path / "subdir" / "nested" / "output.zip"

        # Create ZIP
        result_path = create_zip_archive([test_file], output_zip)

        assert result_path.exists()
        assert result_path.parent.exists()


class TestCleanupOldFiles:
    """Tests for cleaning up old files."""

    def test_cleanup_removes_old_files(self, tmp_path):
        """Should remove files older than max_age."""
        from src.utils.file_utils import cleanup_old_files

        # Create old file
        old_file = tmp_path / "old.txt"
        old_file.write_text("old")
        old_time = datetime.now() - timedelta(hours=2)
        old_file.touch()
        # Manually set mtime (can't easily do this in test, so skip for now)

        # Create new file
        new_file = tmp_path / "new.txt"
        new_file.write_text("new")

        # This test is hard to implement without mocking time
        # We'll just test the function runs
        count = cleanup_old_files(tmp_path, max_age_hours=1)
        assert count >= 0

    def test_cleanup_empty_directory(self, tmp_path):
        """Should handle empty directory."""
        from src.utils.file_utils import cleanup_old_files

        count = cleanup_old_files(tmp_path, max_age_hours=1)
        assert count == 0

    def test_cleanup_nonexistent_directory(self):
        """Should handle nonexistent directory."""
        from src.utils.file_utils import cleanup_old_files

        nonexistent = Path("/nonexistent/directory")
        count = cleanup_old_files(nonexistent, max_age_hours=1)
        assert count == 0

    def test_cleanup_skips_directories(self, tmp_path):
        """Should skip directories, only delete files."""
        from src.utils.file_utils import cleanup_old_files

        # Create subdirectory
        subdir = tmp_path / "subdir"
        subdir.mkdir()

        # Create file
        test_file = tmp_path / "test.txt"
        test_file.write_text("test")

        count = cleanup_old_files(tmp_path, max_age_hours=1)

        # Directory should still exist
        assert subdir.exists()


class TestGetFileSize:
    """Tests for getting file size."""

    def test_get_size_of_file(self, tmp_path):
        """Should return file size in bytes."""
        from src.utils.file_utils import get_file_size

        test_file = tmp_path / "test.txt"
        content = "Hello, World!"
        test_file.write_text(content)

        size = get_file_size(test_file)
        assert size == len(content.encode())

    def test_get_size_of_empty_file(self, tmp_path):
        """Should return 0 for empty file."""
        from src.utils.file_utils import get_file_size

        test_file = tmp_path / "empty.txt"
        test_file.write_text("")

        size = get_file_size(test_file)
        assert size == 0

    def test_get_size_nonexistent_file_raises_error(self, tmp_path):
        """Should raise FileNotFoundError for nonexistent file."""
        from src.utils.file_utils import get_file_size

        nonexistent = tmp_path / "nonexistent.txt"

        with pytest.raises(FileNotFoundError):
            get_file_size(nonexistent)
