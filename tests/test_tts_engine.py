"""Tests for the TTSEngine class."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.api.schemas import SynthesizeRequest
from src.exceptions import InvalidVoiceError, ModelError, TextTooLongError
from src.model.loader import ModelLoader
from src.tts.engine import SynthesisOptions, SynthesisResult, TTSEngine, get_tts_engine


@pytest.fixture(autouse=True)
def reset_singletons() -> Generator[None, None, None]:
    """Reset singletons before each test."""
    ModelLoader._instance = None
    import src.tts.engine as engine_module

    engine_module._engine = None
    yield
    ModelLoader._instance = None
    engine_module._engine = None


@pytest.fixture
def mock_loader() -> Generator[MagicMock, None, None]:
    """Create a mock ModelLoader."""
    with patch("src.tts.engine.get_model_loader") as mock_get_loader:
        mock_loader = MagicMock()
        mock_loader.is_loaded = True
        mock_loader.available_voices = ["F1", "F2", "M1", "M2"]

        mock_tts = MagicMock()
        mock_tts.sample_rate = 44100
        mock_tts.voice_style_names = ["F1", "F2", "M1", "M2"]
        mock_loader.get_tts.return_value = mock_tts

        mock_get_loader.return_value = mock_loader
        yield mock_loader


@pytest.fixture
def mock_settings(temp_dir: Path) -> Generator[MagicMock, None, None]:
    """Create mock settings."""
    with patch("src.tts.engine.get_settings") as mock_get_settings:
        settings = MagicMock()
        settings.max_text_length = 5000
        settings.output_dir = temp_dir / "output"
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        mock_get_settings.return_value = settings
        yield settings


class TestSynthesisOptions:
    """Tests for SynthesisOptions dataclass."""

    def test_default_values(self) -> None:
        """SynthesisOptions has correct defaults."""
        options = SynthesisOptions()
        assert options.voice == "F1"
        assert options.speed == 1.0
        assert options.total_steps == 5

    def test_custom_values(self) -> None:
        """SynthesisOptions accepts custom values."""
        options = SynthesisOptions(voice="M1", speed=1.5, total_steps=10)
        assert options.voice == "M1"
        assert options.speed == 1.5
        assert options.total_steps == 10

    def test_speed_clamped_to_range(self) -> None:
        """Speed is clamped to valid range."""
        options_low = SynthesisOptions(speed=0.1)
        assert options_low.speed == 0.5

        options_high = SynthesisOptions(speed=5.0)
        assert options_high.speed == 2.0

    def test_total_steps_clamped_to_range(self) -> None:
        """Total steps is clamped to valid range."""
        options_low = SynthesisOptions(total_steps=1)
        assert options_low.total_steps == 2

        options_high = SynthesisOptions(total_steps=100)
        assert options_high.total_steps == 15

    def test_frozen_dataclass(self) -> None:
        """SynthesisOptions is immutable."""
        options = SynthesisOptions()
        with pytest.raises(AttributeError):
            options.voice = "M1"  # type: ignore


class TestSynthesisResult:
    """Tests for SynthesisResult dataclass."""

    def test_creation(self) -> None:
        """SynthesisResult can be created with required fields."""
        audio = np.zeros(44100, dtype=np.float32)
        result = SynthesisResult(
            audio_data=audio,
            sample_rate=44100,
            duration_seconds=1.0,
        )
        assert result.sample_rate == 44100
        assert result.duration_seconds == 1.0
        assert result.file_path is None

    def test_with_file_path(self) -> None:
        """SynthesisResult can include file_path."""
        audio = np.zeros(44100, dtype=np.float32)
        result = SynthesisResult(
            audio_data=audio,
            sample_rate=44100,
            duration_seconds=1.0,
            file_path=Path("/tmp/test.wav"),
        )
        assert result.file_path == Path("/tmp/test.wav")

    def test_frozen_dataclass(self) -> None:
        """SynthesisResult is immutable."""
        audio = np.zeros(44100, dtype=np.float32)
        result = SynthesisResult(
            audio_data=audio,
            sample_rate=44100,
            duration_seconds=1.0,
        )
        with pytest.raises(AttributeError):
            result.sample_rate = 22050  # type: ignore


class TestTTSEngineValidation:
    """Tests for TTSEngine validation methods."""

    def test_validate_text_strips_whitespace(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """Text validation strips whitespace."""
        engine = TTSEngine()
        result = engine._validate_text("  hello world  ")
        assert result == "hello world"

    def test_validate_text_raises_on_too_long(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """Text validation raises TextTooLongError for long text."""
        mock_settings.max_text_length = 10
        engine = TTSEngine()

        with pytest.raises(TextTooLongError) as exc_info:
            engine._validate_text("This text is way too long")

        assert exc_info.value.details["max_length"] == 10

    def test_validate_voice_normalizes_case(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """Voice validation normalizes to uppercase."""
        engine = TTSEngine()
        result = engine._validate_voice("f1")
        assert result == "F1"

    def test_validate_voice_raises_on_invalid(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """Voice validation raises InvalidVoiceError for invalid voice."""
        engine = TTSEngine()

        with pytest.raises(InvalidVoiceError) as exc_info:
            engine._validate_voice("INVALID")

        assert "INVALID" in str(exc_info.value)
        assert "F1" in exc_info.value.details["available_voices"]


class TestTTSEngineSynthesize:
    """Tests for TTSEngine.synthesize method."""

    def test_synthesize_raises_when_not_loaded(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """synthesize raises ModelError when model not loaded."""
        mock_loader.is_loaded = False
        engine = TTSEngine()

        with pytest.raises(ModelError) as exc_info:
            engine.synthesize("Hello")

        assert "not loaded" in str(exc_info.value).lower()

    def test_synthesize_uses_default_options(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """synthesize uses default options when not provided."""
        # Setup mock TTS
        mock_tts = mock_loader.get_tts.return_value
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        # Return 2D audio array as supertonic does
        mock_audio = np.zeros((1, 44100), dtype=np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        engine = TTSEngine()
        result = engine.synthesize("Hello")

        mock_tts.get_voice_style.assert_called_once_with("F1")
        mock_tts.synthesize.assert_called_once()
        call_kwargs = mock_tts.synthesize.call_args.kwargs
        assert call_kwargs["speed"] == 1.0
        assert call_kwargs["total_steps"] == 5

        assert isinstance(result, SynthesisResult)
        assert result.audio_data.ndim == 1  # Should be flattened

    def test_synthesize_with_custom_options(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """synthesize uses provided options."""
        mock_tts = mock_loader.get_tts.return_value
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        mock_audio = np.zeros((1, 44100), dtype=np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        engine = TTSEngine()
        options = SynthesisOptions(voice="M1", speed=1.5, total_steps=10)
        engine.synthesize("Hello", options)

        mock_tts.get_voice_style.assert_called_once_with("M1")
        call_kwargs = mock_tts.synthesize.call_args.kwargs
        assert call_kwargs["speed"] == 1.5
        assert call_kwargs["total_steps"] == 10

    def test_synthesize_returns_correct_result(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """synthesize returns correct SynthesisResult."""
        mock_tts = mock_loader.get_tts.return_value
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        # 2 seconds of audio
        samples = 44100 * 2
        mock_audio = np.random.randn(1, samples).astype(np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        engine = TTSEngine()
        result = engine.synthesize("Hello")

        assert result.sample_rate == 44100
        assert result.duration_seconds == 2.0
        assert len(result.audio_data) == samples
        assert result.file_path is None

    def test_synthesize_validates_text(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """synthesize validates text before synthesis."""
        mock_settings.max_text_length = 5
        engine = TTSEngine()

        with pytest.raises(TextTooLongError):
            engine.synthesize("This is too long")

    def test_synthesize_validates_voice(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """synthesize validates voice before synthesis."""
        engine = TTSEngine()
        options = SynthesisOptions(voice="INVALID")

        with pytest.raises(InvalidVoiceError):
            engine.synthesize("Hello", options)


class TestTTSEngineSynthesizeToFile:
    """Tests for TTSEngine.synthesize_to_file method."""

    def test_synthesize_to_file_creates_file(
        self, mock_loader: MagicMock, mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_file creates output file."""
        mock_tts = mock_loader.get_tts.return_value
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        mock_audio = np.zeros((1, 44100), dtype=np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        output_path = temp_dir / "test_output.wav"
        engine = TTSEngine()
        result = engine.synthesize_to_file("Hello", output_path)

        assert result.file_path == output_path
        mock_tts.save_audio.assert_called_once()

    def test_synthesize_to_file_creates_parent_dirs(
        self, mock_loader: MagicMock, mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_file creates parent directories."""
        mock_tts = mock_loader.get_tts.return_value
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        mock_audio = np.zeros((1, 44100), dtype=np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        output_path = temp_dir / "nested" / "dirs" / "test.wav"
        engine = TTSEngine()
        engine.synthesize_to_file("Hello", output_path)

        assert output_path.parent.exists()

    def test_synthesize_to_file_accepts_string_path(
        self, mock_loader: MagicMock, mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_file accepts string path."""
        mock_tts = mock_loader.get_tts.return_value
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        mock_audio = np.zeros((1, 44100), dtype=np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        output_path = str(temp_dir / "test.wav")
        engine = TTSEngine()
        result = engine.synthesize_to_file("Hello", output_path)

        assert result.file_path == Path(output_path)


class TestTTSEngineSynthesizeFromRequest:
    """Tests for TTSEngine.synthesize_from_request method."""

    def test_synthesize_from_request(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """synthesize_from_request handles API request."""
        mock_tts = mock_loader.get_tts.return_value
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        mock_audio = np.zeros((1, 44100), dtype=np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        request = SynthesizeRequest(
            text="Hello, world!",
            voice="M1",
            speed=1.2,
        )

        engine = TTSEngine()
        result = engine.synthesize_from_request(request)

        mock_tts.get_voice_style.assert_called_once_with("M1")
        call_kwargs = mock_tts.synthesize.call_args.kwargs
        assert call_kwargs["speed"] == 1.2
        assert isinstance(result, SynthesisResult)


class TestTTSEngineSynthesizeToOutputDir:
    """Tests for TTSEngine.synthesize_to_output_dir method."""

    def test_synthesize_to_output_dir_auto_filename(
        self, mock_loader: MagicMock, mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_output_dir generates auto filename."""
        mock_settings.output_dir = temp_dir

        mock_tts = mock_loader.get_tts.return_value
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        mock_audio = np.zeros((1, 44100), dtype=np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        engine = TTSEngine()
        result = engine.synthesize_to_output_dir("Hello")

        assert result.file_path is not None
        assert result.file_path.parent == temp_dir
        assert result.file_path.suffix == ".wav"
        assert result.file_path.name.startswith("tts_")

    def test_synthesize_to_output_dir_custom_filename(
        self, mock_loader: MagicMock, mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_output_dir uses custom filename."""
        mock_settings.output_dir = temp_dir

        mock_tts = mock_loader.get_tts.return_value
        mock_tts.sample_rate = 44100
        mock_style = MagicMock()
        mock_tts.get_voice_style.return_value = mock_style

        mock_audio = np.zeros((1, 44100), dtype=np.float32)
        mock_tts.synthesize.return_value = (mock_audio, None)

        engine = TTSEngine()
        result = engine.synthesize_to_output_dir("Hello", filename="my_audio")

        assert result.file_path == temp_dir / "my_audio.wav"


class TestGetTTSEngine:
    """Tests for get_tts_engine function."""

    def test_returns_singleton(
        self, mock_loader: MagicMock, mock_settings: MagicMock
    ) -> None:
        """get_tts_engine returns singleton instance."""
        engine1 = get_tts_engine()
        engine2 = get_tts_engine()
        assert engine1 is engine2
