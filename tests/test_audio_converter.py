"""Tests for AudioConverter - Phase 3 audio conversion functionality.

TDD approach: These tests define the expected behavior of the AudioConverter
before implementation.
"""

import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.api.schemas import AudioFormat
from src.exceptions import ConversionError


class TestConversionOptions:
    """Tests for ConversionOptions dataclass."""

    def test_default_options(self):
        """Default options should use WAV format with 192kbps bitrate."""
        from src.utils.audio_converter import ConversionOptions

        options = ConversionOptions()
        assert options.format == AudioFormat.WAV
        assert options.bitrate == 192

    def test_mp3_format_with_custom_bitrate(self):
        """MP3 format should accept custom bitrate."""
        from src.utils.audio_converter import ConversionOptions

        options = ConversionOptions(format=AudioFormat.MP3, bitrate=320)
        assert options.format == AudioFormat.MP3
        assert options.bitrate == 320

    def test_valid_bitrates(self):
        """Should accept valid bitrates: 128, 192, 320."""
        from src.utils.audio_converter import ConversionOptions

        for bitrate in [128, 192, 320]:
            options = ConversionOptions(format=AudioFormat.MP3, bitrate=bitrate)
            assert options.bitrate == bitrate

    def test_immutability(self):
        """ConversionOptions should be immutable (frozen dataclass)."""
        from src.utils.audio_converter import ConversionOptions

        options = ConversionOptions()
        with pytest.raises(AttributeError):
            options.format = AudioFormat.MP3

    def test_invalid_bitrate_raises_error(self):
        """Invalid bitrate for MP3 should raise ValueError."""
        from src.utils.audio_converter import ConversionOptions

        with pytest.raises(ValueError) as exc_info:
            ConversionOptions(format=AudioFormat.MP3, bitrate=256)

        assert "256" in str(exc_info.value)
        assert "128" in str(exc_info.value)  # Should show valid options

    def test_wav_format_ignores_bitrate_validation(self):
        """WAV format should accept any bitrate (it's ignored anyway)."""
        from src.utils.audio_converter import ConversionOptions

        # Should not raise even with invalid bitrate
        options = ConversionOptions(format=AudioFormat.WAV, bitrate=999)
        assert options.bitrate == 999


class TestConversionResult:
    """Tests for ConversionResult dataclass."""

    def test_result_attributes(self, tmp_path):
        """ConversionResult should contain expected attributes."""
        from src.utils.audio_converter import ConversionResult

        result = ConversionResult(
            file_path=tmp_path / "test.mp3",
            format=AudioFormat.MP3,
            bitrate=192,
            file_size_bytes=1024,
        )
        assert result.file_path == tmp_path / "test.mp3"
        assert result.format == AudioFormat.MP3
        assert result.bitrate == 192
        assert result.file_size_bytes == 1024

    def test_wav_result_no_bitrate(self, tmp_path):
        """WAV result should have None bitrate."""
        from src.utils.audio_converter import ConversionResult

        result = ConversionResult(
            file_path=tmp_path / "test.wav",
            format=AudioFormat.WAV,
            bitrate=None,
            file_size_bytes=2048,
        )
        assert result.bitrate is None

    def test_immutability(self, tmp_path):
        """ConversionResult should be immutable."""
        from src.utils.audio_converter import ConversionResult

        result = ConversionResult(
            file_path=tmp_path / "test.wav",
            format=AudioFormat.WAV,
            bitrate=None,
            file_size_bytes=1024,
        )
        with pytest.raises(AttributeError):
            result.file_size_bytes = 2048


class TestAudioConverterValidation:
    """Tests for ffmpeg validation."""

    def test_validate_ffmpeg_installed(self):
        """validate_ffmpeg should return True when ffmpeg is installed."""
        from src.utils.audio_converter import AudioConverter

        # ffmpeg is installed on this system
        assert AudioConverter.validate_ffmpeg() is True

    def test_validate_ffmpeg_not_installed(self):
        """validate_ffmpeg should return False when ffmpeg is not found."""
        from src.utils.audio_converter import AudioConverter

        with patch("shutil.which", return_value=None):
            assert AudioConverter.validate_ffmpeg() is False


class TestAudioConverterConvert:
    """Tests for audio data conversion (numpy array to file)."""

    @pytest.fixture
    def sample_audio(self):
        """Generate sample audio data (1 second of 440Hz sine wave)."""
        sample_rate = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)
        return audio.astype(np.float32), sample_rate

    @pytest.fixture
    def converter(self):
        """Get AudioConverter instance."""
        from src.utils.audio_converter import get_audio_converter

        return get_audio_converter()

    def test_convert_to_wav(self, converter, sample_audio, tmp_path):
        """Should convert numpy array to WAV file."""
        from src.utils.audio_converter import ConversionOptions

        audio_data, sample_rate = sample_audio
        output_path = tmp_path / "output.wav"
        options = ConversionOptions(format=AudioFormat.WAV)

        result = converter.convert(audio_data, sample_rate, output_path, options)

        assert result.file_path.exists()
        assert result.format == AudioFormat.WAV
        assert result.bitrate is None
        assert result.file_size_bytes > 0

    def test_convert_to_mp3_default_bitrate(self, converter, sample_audio, tmp_path):
        """Should convert numpy array to MP3 with default 192kbps bitrate."""
        from src.utils.audio_converter import ConversionOptions

        audio_data, sample_rate = sample_audio
        output_path = tmp_path / "output.mp3"
        options = ConversionOptions(format=AudioFormat.MP3)

        result = converter.convert(audio_data, sample_rate, output_path, options)

        assert result.file_path.exists()
        assert result.format == AudioFormat.MP3
        assert result.bitrate == 192
        assert result.file_size_bytes > 0

    def test_convert_to_mp3_128k(self, converter, sample_audio, tmp_path):
        """Should convert to MP3 with 128kbps bitrate."""
        from src.utils.audio_converter import ConversionOptions

        audio_data, sample_rate = sample_audio
        output_path = tmp_path / "output_128.mp3"
        options = ConversionOptions(format=AudioFormat.MP3, bitrate=128)

        result = converter.convert(audio_data, sample_rate, output_path, options)

        assert result.file_path.exists()
        assert result.bitrate == 128

    def test_convert_to_mp3_320k(self, converter, sample_audio, tmp_path):
        """Should convert to MP3 with 320kbps bitrate."""
        from src.utils.audio_converter import ConversionOptions

        audio_data, sample_rate = sample_audio
        output_path = tmp_path / "output_320.mp3"
        options = ConversionOptions(format=AudioFormat.MP3, bitrate=320)

        result = converter.convert(audio_data, sample_rate, output_path, options)

        assert result.file_path.exists()
        assert result.bitrate == 320

    def test_mp3_bitrate_affects_file_size(self, converter, sample_audio, tmp_path):
        """Higher bitrate should produce larger MP3 files."""
        from src.utils.audio_converter import ConversionOptions

        audio_data, sample_rate = sample_audio

        # Generate longer audio for more noticeable size difference
        longer_audio = np.tile(audio_data, 5)  # 5 seconds

        result_128 = converter.convert(
            longer_audio,
            sample_rate,
            tmp_path / "test_128.mp3",
            ConversionOptions(format=AudioFormat.MP3, bitrate=128),
        )
        result_320 = converter.convert(
            longer_audio,
            sample_rate,
            tmp_path / "test_320.mp3",
            ConversionOptions(format=AudioFormat.MP3, bitrate=320),
        )

        # 320kbps should be larger than 128kbps
        assert result_320.file_size_bytes > result_128.file_size_bytes

    def test_creates_parent_directory(self, converter, sample_audio, tmp_path):
        """Should create parent directories if they don't exist."""
        from src.utils.audio_converter import ConversionOptions

        audio_data, sample_rate = sample_audio
        output_path = tmp_path / "subdir" / "nested" / "output.wav"
        options = ConversionOptions(format=AudioFormat.WAV)

        result = converter.convert(audio_data, sample_rate, output_path, options)

        assert result.file_path.exists()
        assert result.file_path.parent.exists()

    def test_convert_empty_audio_raises_error(self, converter, tmp_path):
        """Should raise ConversionError for empty audio data."""
        from src.utils.audio_converter import ConversionOptions

        empty_audio = np.array([], dtype=np.float32)
        output_path = tmp_path / "output.wav"
        options = ConversionOptions(format=AudioFormat.WAV)

        with pytest.raises(ConversionError) as exc_info:
            converter.convert(empty_audio, 44100, output_path, options)

        assert "empty" in str(exc_info.value).lower()

    def test_convert_invalid_sample_rate_too_low(self, converter, sample_audio, tmp_path):
        """Should raise ConversionError for sample rate below minimum."""
        from src.utils.audio_converter import ConversionOptions

        audio_data, _ = sample_audio
        output_path = tmp_path / "output.wav"
        options = ConversionOptions(format=AudioFormat.WAV)

        with pytest.raises(ConversionError) as exc_info:
            converter.convert(audio_data, 1000, output_path, options)  # Below 8000

        assert "sample rate" in str(exc_info.value).lower()

    def test_convert_invalid_sample_rate_too_high(self, converter, sample_audio, tmp_path):
        """Should raise ConversionError for sample rate above maximum."""
        from src.utils.audio_converter import ConversionOptions

        audio_data, _ = sample_audio
        output_path = tmp_path / "output.wav"
        options = ConversionOptions(format=AudioFormat.WAV)

        with pytest.raises(ConversionError) as exc_info:
            converter.convert(audio_data, 500000, output_path, options)  # Above 192000

        assert "sample rate" in str(exc_info.value).lower()


class TestAudioConverterConvertFile:
    """Tests for file-to-file conversion."""

    @pytest.fixture
    def sample_wav_file(self, tmp_path):
        """Create a sample WAV file for testing."""
        import soundfile as sf

        sample_rate = 44100
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)

        wav_path = tmp_path / "input.wav"
        sf.write(wav_path, audio, sample_rate)
        return wav_path

    @pytest.fixture
    def converter(self):
        """Get AudioConverter instance."""
        from src.utils.audio_converter import get_audio_converter

        return get_audio_converter()

    def test_convert_wav_to_mp3(self, converter, sample_wav_file, tmp_path):
        """Should convert WAV file to MP3."""
        from src.utils.audio_converter import ConversionOptions

        output_path = tmp_path / "output.mp3"
        options = ConversionOptions(format=AudioFormat.MP3, bitrate=192)

        result = converter.convert_file(sample_wav_file, output_path, options)

        assert result.file_path.exists()
        assert result.format == AudioFormat.MP3
        assert result.bitrate == 192

    def test_convert_file_not_found(self, converter, tmp_path):
        """Should raise ConversionError for non-existent input file."""
        from src.utils.audio_converter import ConversionOptions

        input_path = tmp_path / "nonexistent.wav"
        output_path = tmp_path / "output.mp3"
        options = ConversionOptions(format=AudioFormat.MP3)

        with pytest.raises(ConversionError) as exc_info:
            converter.convert_file(input_path, output_path, options)

        assert "not found" in str(exc_info.value).lower()

    def test_convert_wav_to_wav_copies(self, converter, sample_wav_file, tmp_path):
        """Converting WAV to WAV should work (passthrough)."""
        from src.utils.audio_converter import ConversionOptions

        output_path = tmp_path / "output.wav"
        options = ConversionOptions(format=AudioFormat.WAV)

        result = converter.convert_file(sample_wav_file, output_path, options)

        assert result.file_path.exists()
        assert result.format == AudioFormat.WAV


class TestAudioConverterSingleton:
    """Tests for singleton pattern."""

    def test_get_audio_converter_returns_same_instance(self):
        """get_audio_converter should return the same instance."""
        from src.utils.audio_converter import get_audio_converter

        converter1 = get_audio_converter()
        converter2 = get_audio_converter()
        assert converter1 is converter2


class TestAudioConverterErrorHandling:
    """Tests for error handling."""

    @pytest.fixture
    def converter(self):
        """Get AudioConverter instance."""
        from src.utils.audio_converter import get_audio_converter

        return get_audio_converter()

    def test_invalid_audio_dtype_converts_to_float32(self, converter, tmp_path):
        """Should handle non-float32 audio by converting it."""
        from src.utils.audio_converter import ConversionOptions

        # int16 audio data
        audio_int16 = np.array([0, 1000, -1000, 0], dtype=np.int16)
        output_path = tmp_path / "output.wav"
        options = ConversionOptions(format=AudioFormat.WAV)

        # Should convert and succeed
        result = converter.convert(audio_int16, 44100, output_path, options)
        assert result.file_path.exists()

    def test_ffmpeg_not_available_for_mp3(self, converter, tmp_path):
        """Should raise ConversionError when ffmpeg unavailable for MP3."""
        from src.utils.audio_converter import ConversionOptions

        audio = np.zeros(44100, dtype=np.float32)
        output_path = tmp_path / "output.mp3"
        options = ConversionOptions(format=AudioFormat.MP3)

        with patch("shutil.which", return_value=None):
            with pytest.raises(ConversionError) as exc_info:
                converter.convert(audio, 44100, output_path, options)

            assert "ffmpeg" in str(exc_info.value).lower()
