"""Audio format conversion utilities.

This module provides the AudioConverter class for converting audio data
between formats (WAV, MP3) with configurable bitrate options.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from pydub import AudioSegment

from src.api.schemas import AudioFormat
from src.exceptions import ConversionError

logger = logging.getLogger(__name__)

# Valid bitrates for MP3 encoding
VALID_BITRATES = frozenset({128, 192, 320})

# Sample rate limits
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000


@dataclass(frozen=True)
class ConversionOptions:
    """Immutable options for audio format conversion.

    Attributes:
        format: Target audio format (WAV or MP3).
        bitrate: MP3 bitrate in kbps (128, 192, or 320). Ignored for WAV.
    """

    format: AudioFormat = AudioFormat.WAV
    bitrate: int = 192

    def __post_init__(self) -> None:
        """Validate bitrate for MP3 format."""
        if self.format == AudioFormat.MP3 and self.bitrate not in VALID_BITRATES:
            raise ValueError(
                f"Invalid bitrate {self.bitrate}. Must be one of: {sorted(VALID_BITRATES)}"
            )


@dataclass(frozen=True)
class ConversionResult:
    """Immutable result of audio conversion.

    Attributes:
        file_path: Path to the converted audio file.
        format: Output audio format.
        bitrate: MP3 bitrate (None for WAV).
        file_size_bytes: Size of the output file in bytes.
    """

    file_path: Path
    format: AudioFormat
    bitrate: int | None
    file_size_bytes: int


class AudioConverter:
    """Audio format converter supporting WAV and MP3 formats.

    This class provides methods to convert:
    - Numpy audio arrays to audio files
    - Audio files to different formats

    MP3 conversion requires ffmpeg to be installed on the system.

    Usage:
        converter = get_audio_converter()
        result = converter.convert(audio_data, 44100, Path("output.mp3"),
                                   ConversionOptions(format=AudioFormat.MP3))
    """

    @staticmethod
    def validate_ffmpeg() -> bool:
        """Check if ffmpeg is available on the system.

        Returns:
            True if ffmpeg is found in PATH, False otherwise.
        """
        return shutil.which("ffmpeg") is not None

    def _ensure_ffmpeg_for_mp3(self) -> None:
        """Ensure ffmpeg is available for MP3 conversion.

        Raises:
            ConversionError: If ffmpeg is not found.
        """
        if not self.validate_ffmpeg():
            raise ConversionError(
                "ffmpeg not found. Install ffmpeg for MP3 conversion.",
                source_format="wav",
                target_format="mp3",
            )

    def _normalize_audio(self, audio_data: NDArray) -> NDArray[np.float32]:
        """Normalize audio data to float32 format.

        Args:
            audio_data: Input audio array (any dtype).

        Returns:
            Audio data as float32 array, normalized to [-1.0, 1.0].
        """
        if audio_data.dtype == np.float32:
            return audio_data

        # Convert to float32
        if np.issubdtype(audio_data.dtype, np.integer):
            # Normalize integer types
            info = np.iinfo(audio_data.dtype)
            return (audio_data.astype(np.float32) / max(abs(info.min), info.max))

        return audio_data.astype(np.float32)

    def convert(
        self,
        audio_data: NDArray,
        sample_rate: int,
        output_path: Path | str,
        options: ConversionOptions,
    ) -> ConversionResult:
        """Convert numpy audio array to audio file.

        Args:
            audio_data: Audio samples as numpy array.
            sample_rate: Audio sample rate in Hz.
            output_path: Path for output file.
            options: Conversion options (format, bitrate).

        Returns:
            ConversionResult containing file path and metadata.

        Raises:
            ConversionError: If conversion fails or audio is empty.
        """
        output_path = Path(output_path)

        # Validate audio data
        if audio_data.size == 0:
            raise ConversionError(
                "Cannot convert empty audio data.",
                target_format=options.format.value,
            )

        # Validate sample rate
        if not MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE:
            raise ConversionError(
                f"Invalid sample rate: {sample_rate}. "
                f"Must be between {MIN_SAMPLE_RATE} and {MAX_SAMPLE_RATE} Hz.",
                target_format=options.format.value,
            )

        # Ensure parent directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Normalize audio to float32
        audio_data = self._normalize_audio(audio_data)

        if options.format == AudioFormat.WAV:
            return self._convert_to_wav(audio_data, sample_rate, output_path)
        elif options.format == AudioFormat.MP3:
            return self._convert_to_mp3(audio_data, sample_rate, output_path, options.bitrate)
        else:
            raise ConversionError(
                f"Unsupported format: {options.format}",
                target_format=options.format.value,
            )

    def _convert_to_wav(
        self,
        audio_data: NDArray[np.float32],
        sample_rate: int,
        output_path: Path,
    ) -> ConversionResult:
        """Convert audio data to WAV file.

        Args:
            audio_data: Audio samples as float32 array.
            sample_rate: Sample rate in Hz.
            output_path: Output file path.

        Returns:
            ConversionResult for the WAV file.
        """
        try:
            sf.write(output_path, audio_data, sample_rate)

            file_size = output_path.stat().st_size
            logger.debug("Saved WAV file: %s (%d bytes)", output_path, file_size)

            return ConversionResult(
                file_path=output_path,
                format=AudioFormat.WAV,
                bitrate=None,
                file_size_bytes=file_size,
            )
        except Exception as e:
            raise ConversionError(
                f"Failed to save WAV file: {e}",
                target_format="wav",
            ) from e

    def _convert_to_mp3(
        self,
        audio_data: NDArray[np.float32],
        sample_rate: int,
        output_path: Path,
        bitrate: int,
    ) -> ConversionResult:
        """Convert audio data to MP3 file.

        Args:
            audio_data: Audio samples as float32 array.
            sample_rate: Sample rate in Hz.
            output_path: Output file path.
            bitrate: MP3 bitrate in kbps.

        Returns:
            ConversionResult for the MP3 file.
        """
        self._ensure_ffmpeg_for_mp3()

        tmp_path: Path | None = None
        try:
            # First save as temporary WAV, then convert to MP3
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            sf.write(tmp_path, audio_data, sample_rate)

            # Convert WAV to MP3 using pydub
            audio_segment = AudioSegment.from_wav(str(tmp_path))
            audio_segment.export(
                str(output_path),
                format="mp3",
                bitrate=f"{bitrate}k",
            )

            file_size = output_path.stat().st_size
            logger.debug("Saved MP3 file: %s (%d bytes, %dkbps)", output_path, file_size, bitrate)

            return ConversionResult(
                file_path=output_path,
                format=AudioFormat.MP3,
                bitrate=bitrate,
                file_size_bytes=file_size,
            )
        except ConversionError:
            raise
        except Exception as e:
            raise ConversionError(
                f"Failed to convert to MP3: {e}",
                source_format="wav",
                target_format="mp3",
            ) from e
        finally:
            # Always clean up temp file
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()

    def convert_file(
        self,
        input_path: Path | str,
        output_path: Path | str,
        options: ConversionOptions,
    ) -> ConversionResult:
        """Convert audio file to different format.

        Args:
            input_path: Path to input audio file.
            output_path: Path for output file.
            options: Conversion options.

        Returns:
            ConversionResult containing output file info.

        Raises:
            ConversionError: If input file not found or conversion fails.
        """
        input_path = Path(input_path)
        output_path = Path(output_path)

        if not input_path.exists():
            raise ConversionError(
                f"Input file not found: {input_path}",
                source_format=input_path.suffix.lstrip("."),
                target_format=options.format.value,
            )

        # Ensure parent directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if options.format == AudioFormat.WAV:
            return self._convert_file_to_wav(input_path, output_path)
        elif options.format == AudioFormat.MP3:
            return self._convert_file_to_mp3(input_path, output_path, options.bitrate)
        else:
            raise ConversionError(
                f"Unsupported format: {options.format}",
                target_format=options.format.value,
            )

    def _convert_file_to_wav(
        self,
        input_path: Path,
        output_path: Path,
    ) -> ConversionResult:
        """Convert audio file to WAV format.

        Args:
            input_path: Input file path.
            output_path: Output file path.

        Returns:
            ConversionResult for the WAV file.
        """
        try:
            # Read input file
            audio_data, sample_rate = sf.read(input_path)
            audio_data = audio_data.astype(np.float32)

            # Write as WAV
            sf.write(output_path, audio_data, sample_rate)

            file_size = output_path.stat().st_size
            return ConversionResult(
                file_path=output_path,
                format=AudioFormat.WAV,
                bitrate=None,
                file_size_bytes=file_size,
            )
        except Exception as e:
            raise ConversionError(
                f"Failed to convert to WAV: {e}",
                source_format=input_path.suffix.lstrip("."),
                target_format="wav",
            ) from e

    def _convert_file_to_mp3(
        self,
        input_path: Path,
        output_path: Path,
        bitrate: int,
    ) -> ConversionResult:
        """Convert audio file to MP3 format.

        Args:
            input_path: Input file path.
            output_path: Output file path.
            bitrate: MP3 bitrate in kbps.

        Returns:
            ConversionResult for the MP3 file.
        """
        self._ensure_ffmpeg_for_mp3()

        try:
            # Use pydub to convert
            audio_segment = AudioSegment.from_file(str(input_path))
            audio_segment.export(
                str(output_path),
                format="mp3",
                bitrate=f"{bitrate}k",
            )

            file_size = output_path.stat().st_size
            logger.debug("Converted to MP3: %s (%d bytes, %dkbps)", output_path, file_size, bitrate)

            return ConversionResult(
                file_path=output_path,
                format=AudioFormat.MP3,
                bitrate=bitrate,
                file_size_bytes=file_size,
            )
        except ConversionError:
            raise
        except Exception as e:
            raise ConversionError(
                f"Failed to convert to MP3: {e}",
                source_format=input_path.suffix.lstrip("."),
                target_format="mp3",
            ) from e


# Module-level singleton instance
_converter: AudioConverter | None = None


def get_audio_converter() -> AudioConverter:
    """Get the singleton AudioConverter instance.

    Returns:
        The global AudioConverter instance.
    """
    global _converter
    if _converter is None:
        _converter = AudioConverter()
    return _converter
