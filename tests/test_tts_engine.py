"""Tests for the TTSEngine class."""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.api.schemas import SynthesizeRequest, TTSModel
from src.exceptions import ModelError, TextTooLongError
from src.model.interfaces import ModelType, SynthesisOutput, SynthesisParams, VoiceConfig
from src.model.registry import ModelRegistry
from src.tts.engine import SynthesisOptions, SynthesisResult, TTSEngine, get_tts_engine


@pytest.fixture(autouse=True)
def reset_singletons() -> Generator[None, None, None]:
    """Reset singletons before each test."""
    ModelRegistry._instance = None
    import src.tts.engine as engine_module

    engine_module._engine = None
    yield
    ModelRegistry._instance = None
    engine_module._engine = None


@pytest.fixture
def mock_registry() -> Generator[tuple[MagicMock, MagicMock], None, None]:
    """Create a mock ModelRegistry and adapter."""
    with patch("src.tts.engine.get_model_registry") as mock_get_registry:
        registry = MagicMock()
        adapter = MagicMock()
        adapter.synthesize.return_value = SynthesisOutput(
            audio_data=np.zeros(4, dtype=np.float32),
            sample_rate=44100,
            duration_seconds=0.1,
        )
        registry.activate_model.return_value = adapter
        mock_get_registry.return_value = registry
        yield registry, adapter


@pytest.fixture
def mock_settings(temp_dir: Path) -> Generator[MagicMock, None, None]:
    """Create mock settings."""
    with patch("src.tts.engine.get_settings") as mock_get_settings:
        settings = MagicMock()
        settings.max_text_length = 5000
        settings.output_dir = temp_dir / "output"
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        settings.default_model = "supertonic"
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
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """Text validation strips whitespace."""
        engine = TTSEngine()
        result = engine._validate_text("  hello world  ")
        assert result == "hello world"

    def test_validate_text_raises_on_too_long(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """Text validation raises TextTooLongError for long text."""
        mock_settings.max_text_length = 10
        engine = TTSEngine()

        with pytest.raises(TextTooLongError) as exc_info:
            engine._validate_text("This text is way too long")

        assert exc_info.value.details["max_length"] == 10


class TestTTSEngineSynthesize:
    """Tests for TTSEngine.synthesize method."""

    def test_synthesize_uses_default_options(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """synthesize uses default options when not provided."""
        registry, adapter = mock_registry
        engine = TTSEngine()
        result = engine.synthesize("Hello")

        registry.activate_model.assert_called_once_with(ModelType.SUPERTONIC)
        assert adapter.synthesize.call_count == 1
        params = adapter.synthesize.call_args.args[0]
        assert isinstance(params, SynthesisParams)
        assert params.voice.voice_id == "F1"
        assert params.speed == 1.0
        assert params.quality_steps == 5
        assert isinstance(result, SynthesisResult)
        assert result.audio_data.ndim == 1

    def test_synthesize_with_custom_options(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """synthesize uses provided options."""
        registry, adapter = mock_registry
        engine = TTSEngine()
        options = SynthesisOptions(voice="M1", speed=1.5, total_steps=10, language="en")
        engine.synthesize("Hello", options)

        registry.activate_model.assert_called_once_with(ModelType.SUPERTONIC)
        params = adapter.synthesize.call_args.args[0]
        assert params.voice.voice_id == "M1"
        assert params.speed == 1.5
        assert params.quality_steps == 10
        assert params.language == "en"

    def test_synthesize_with_model_override(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """synthesize accepts model override."""
        registry, _adapter = mock_registry
        engine = TTSEngine()
        engine.synthesize("Hello", model="qwen3")

        registry.activate_model.assert_called_once_with(ModelType.QWEN3)

    def test_synthesize_returns_correct_result(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """synthesize returns correct SynthesisResult."""
        _registry, adapter = mock_registry
        adapter.synthesize.return_value = SynthesisOutput(
            audio_data=np.zeros(2, dtype=np.float32),
            sample_rate=24000,
            duration_seconds=0.5,
        )

        engine = TTSEngine()
        result = engine.synthesize("Hello")

        assert result.sample_rate == 24000
        assert result.duration_seconds == 0.5
        assert len(result.audio_data) == 2
        assert result.file_path is None

    def test_synthesize_validates_text(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """synthesize validates text before synthesis."""
        mock_settings.max_text_length = 5
        engine = TTSEngine()

        with pytest.raises(TextTooLongError):
            engine.synthesize("This is too long")

    def test_synthesize_propagates_model_error(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """synthesize propagates ModelError from registry."""
        registry, _adapter = mock_registry
        registry.activate_model.side_effect = ModelError("model error")

        engine = TTSEngine()
        with pytest.raises(ModelError):
            engine.synthesize("Hello")


class TestTTSEngineSynthesizeToFile:
    """Tests for TTSEngine.synthesize_to_file method."""

    def test_synthesize_to_file_creates_file(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_file creates output file."""
        output_path = temp_dir / "test_output.wav"
        engine = TTSEngine()
        with patch("soundfile.write") as mock_write:
            result = engine.synthesize_to_file("Hello", output_path)

        assert result.file_path == output_path
        mock_write.assert_called_once()

    def test_synthesize_to_file_creates_parent_dirs(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_file creates parent directories."""
        output_path = temp_dir / "nested" / "dirs" / "test.wav"
        engine = TTSEngine()
        with patch("soundfile.write") as mock_write:
            engine.synthesize_to_file("Hello", output_path)

        assert output_path.parent.exists()
        mock_write.assert_called_once()

    def test_synthesize_to_file_accepts_string_path(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_file accepts string path."""
        output_path = str(temp_dir / "test.wav")
        engine = TTSEngine()
        with patch("soundfile.write") as mock_write:
            result = engine.synthesize_to_file("Hello", output_path)

        assert result.file_path == Path(output_path)
        mock_write.assert_called_once()


class TestTTSEngineSynthesizeFromRequest:
    """Tests for TTSEngine.synthesize_from_request method."""

    def test_synthesize_from_request(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """synthesize_from_request handles API request."""
        registry, adapter = mock_registry
        request = SynthesizeRequest(
            text="Hello, world!",
            voice="M1",
            speed=1.2,
            total_steps=7,
            model=TTSModel.QWEN3,
        )

        engine = TTSEngine()
        result = engine.synthesize_from_request(request)

        registry.activate_model.assert_called_once_with(ModelType.QWEN3)
        params = adapter.synthesize.call_args.args[0]
        assert params.voice.voice_id == "M1"
        assert params.speed == 1.2
        assert params.quality_steps == 7
        assert isinstance(result, SynthesisResult)


class TestTTSEngineSynthesizeToOutputDir:
    """Tests for TTSEngine.synthesize_to_output_dir method."""

    def test_synthesize_to_output_dir_auto_filename(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_output_dir generates auto filename."""
        mock_settings.output_dir = temp_dir

        engine = TTSEngine()
        with patch("soundfile.write"):
            result = engine.synthesize_to_output_dir("Hello")

        assert result.file_path is not None
        assert result.file_path.parent == temp_dir
        assert result.file_path.suffix == ".wav"
        assert result.file_path.name.startswith("tts_")

    def test_synthesize_to_output_dir_custom_filename(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock, temp_dir: Path
    ) -> None:
        """synthesize_to_output_dir uses custom filename."""
        mock_settings.output_dir = temp_dir

        engine = TTSEngine()
        with patch("soundfile.write"):
            result = engine.synthesize_to_output_dir("Hello", filename="my_audio")

        assert result.file_path == temp_dir / "my_audio.wav"


class TestGetTTSEngine:
    """Tests for get_tts_engine function."""

    def test_returns_singleton(
        self, mock_registry: tuple[MagicMock, MagicMock], mock_settings: MagicMock
    ) -> None:
        """get_tts_engine returns singleton instance."""
        engine1 = get_tts_engine()
        engine2 = get_tts_engine()
        assert engine1 is engine2
