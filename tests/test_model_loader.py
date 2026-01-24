"""Tests for the ModelLoader singleton class."""

from collections.abc import Generator
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import pytest

from src.exceptions import ModelError
from src.model.loader import ModelLoader, SystemValidation, get_model_loader


@pytest.fixture(autouse=True)
def reset_singleton() -> Generator[None, None, None]:
    """Reset the ModelLoader singleton before each test."""
    ModelLoader._instance = None
    yield
    ModelLoader._instance = None


@pytest.fixture
def mock_settings(temp_dir: Path) -> MagicMock:
    """Create mock settings with temporary paths."""
    settings = MagicMock()
    settings.model_path = temp_dir / "model"
    settings.voice_styles_path = temp_dir / "voice_styles"
    return settings


class TestSystemValidation:
    """Tests for SystemValidation dataclass."""

    def test_is_valid_when_all_requirements_met(self) -> None:
        """SystemValidation.is_valid returns True when all requirements met."""
        validation = SystemValidation(
            ffmpeg_available=True,
            model_path_exists=True,
            onnx_files_exist=True,
            available_voices=("F1", "M1"),
            errors=(),
        )
        assert validation.is_valid is True

    def test_is_valid_false_when_model_path_missing(self) -> None:
        """SystemValidation.is_valid returns False when model path missing."""
        validation = SystemValidation(
            ffmpeg_available=True,
            model_path_exists=False,
            onnx_files_exist=False,
            available_voices=("F1",),
            errors=("Model path missing",),
        )
        assert validation.is_valid is False

    def test_is_valid_false_when_onnx_files_missing(self) -> None:
        """SystemValidation.is_valid returns False when ONNX files missing."""
        validation = SystemValidation(
            ffmpeg_available=True,
            model_path_exists=True,
            onnx_files_exist=False,
            available_voices=("F1",),
            errors=("ONNX files missing",),
        )
        assert validation.is_valid is False

    def test_is_valid_false_when_no_voices(self) -> None:
        """SystemValidation.is_valid returns False when no voices available."""
        validation = SystemValidation(
            ffmpeg_available=True,
            model_path_exists=True,
            onnx_files_exist=True,
            available_voices=(),
            errors=("No voices found",),
        )
        assert validation.is_valid is False

    def test_is_valid_true_without_ffmpeg(self) -> None:
        """SystemValidation.is_valid can be True even without ffmpeg (only warns)."""
        validation = SystemValidation(
            ffmpeg_available=False,
            model_path_exists=True,
            onnx_files_exist=True,
            available_voices=("F1",),
            errors=(),
        )
        assert validation.is_valid is True

    def test_frozen_dataclass(self) -> None:
        """SystemValidation is immutable."""
        validation = SystemValidation(
            ffmpeg_available=True,
            model_path_exists=True,
            onnx_files_exist=True,
            available_voices=("F1",),
            errors=(),
        )
        with pytest.raises(AttributeError):
            validation.ffmpeg_available = False  # type: ignore


class TestModelLoaderSingleton:
    """Tests for ModelLoader singleton pattern."""

    def test_singleton_returns_same_instance(self) -> None:
        """get_model_loader always returns the same instance."""
        loader1 = get_model_loader()
        loader2 = get_model_loader()
        assert loader1 is loader2

    def test_singleton_direct_instantiation(self) -> None:
        """Direct instantiation also returns singleton."""
        loader1 = ModelLoader()
        loader2 = ModelLoader()
        assert loader1 is loader2

    def test_is_loaded_false_initially(self) -> None:
        """is_loaded returns False before loading."""
        loader = get_model_loader()
        assert loader.is_loaded is False


class TestModelLoaderValidateSystem:
    """Tests for ModelLoader.validate_system method."""

    def test_validate_system_missing_model_path(self, temp_dir: Path) -> None:
        """validate_system reports missing model path."""
        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = temp_dir / "nonexistent"
            mock_settings.voice_styles_path = temp_dir / "voice_styles"
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()
            validation = loader.validate_system()

            assert validation.model_path_exists is False
            assert any("not found" in e.lower() for e in validation.errors)

    def test_validate_system_missing_onnx_files(self, temp_dir: Path) -> None:
        """validate_system reports missing ONNX files."""
        model_path = temp_dir / "model"
        model_path.mkdir()
        onnx_dir = model_path / "onnx"
        onnx_dir.mkdir()

        voice_styles_path = temp_dir / "voice_styles"
        voice_styles_path.mkdir()
        (voice_styles_path / "F1.json").write_text("{}")

        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            mock_settings.voice_styles_path = voice_styles_path
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()
            validation = loader.validate_system()

            assert validation.model_path_exists is True
            assert validation.onnx_files_exist is False
            assert any("onnx" in e.lower() for e in validation.errors)

    def test_validate_system_no_voice_styles(self, temp_dir: Path) -> None:
        """validate_system reports missing voice styles."""
        model_path = temp_dir / "model"
        model_path.mkdir()

        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            mock_settings.voice_styles_path = temp_dir / "empty_voices"
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()
            validation = loader.validate_system()

            assert validation.available_voices == ()
            assert any("voice" in e.lower() for e in validation.errors)

    def test_validate_system_finds_voice_styles(self, temp_dir: Path) -> None:
        """validate_system finds available voice styles."""
        model_path = temp_dir / "model"
        model_path.mkdir()

        voice_styles_path = temp_dir / "voice_styles"
        voice_styles_path.mkdir()
        (voice_styles_path / "F1.json").write_text("{}")
        (voice_styles_path / "M1.json").write_text("{}")
        (voice_styles_path / "not_json.txt").write_text("ignored")

        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            mock_settings.voice_styles_path = voice_styles_path
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()
            validation = loader.validate_system()

            assert validation.available_voices == ("F1", "M1")

    @patch("shutil.which")
    def test_validate_system_ffmpeg_check(
        self, mock_which: MagicMock, temp_dir: Path
    ) -> None:
        """validate_system checks ffmpeg availability."""
        mock_which.return_value = "/usr/bin/ffmpeg"

        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = temp_dir / "model"
            mock_settings.voice_styles_path = temp_dir / "voices"
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()
            validation = loader.validate_system()

            assert validation.ffmpeg_available is True
            mock_which.assert_called_once_with("ffmpeg")


class TestModelLoaderLoadUnload:
    """Tests for ModelLoader.load and unload methods."""

    def test_load_raises_when_onnx_module_fails(self, temp_dir: Path) -> None:
        """load raises ModelError when ONNX module fails."""
        model_path = temp_dir / "model"
        model_path.mkdir()

        voice_styles_path = temp_dir / "voice_styles"
        voice_styles_path.mkdir()
        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            mock_settings.voice_styles_path = voice_styles_path
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()

            with patch(
                "src.model.onnx_tts.load_text_to_speech",
                side_effect=Exception("ONNX Runtime error"),
            ):
                with pytest.raises(ModelError) as exc_info:
                    loader.load()

                assert "failed to load" in str(exc_info.value).lower()

    def test_load_raises_when_files_not_found(self, temp_dir: Path) -> None:
        """load raises ModelError when model files not found."""
        model_path = temp_dir / "model"
        model_path.mkdir()
        voice_styles_path = temp_dir / "voice_styles"
        voice_styles_path.mkdir()

        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            mock_settings.voice_styles_path = voice_styles_path
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()

            with patch(
                "src.model.onnx_tts.load_text_to_speech",
                side_effect=FileNotFoundError("Model not found"),
            ):
                with pytest.raises(ModelError) as exc_info:
                    loader.load()

                assert "not found" in str(exc_info.value).lower()

    def test_load_success_with_mock(self, temp_dir: Path) -> None:
        """load succeeds with mocked TTS."""
        model_path = temp_dir / "model"
        model_path.mkdir()
        onnx_dir = model_path / "onnx"
        onnx_dir.mkdir()

        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            voice_styles_path = temp_dir / "voice_styles"
            voice_styles_path.mkdir()
            (voice_styles_path / "F1.json").write_text("{}")
            (voice_styles_path / "M1.json").write_text("{}")
            mock_settings.voice_styles_path = voice_styles_path
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()

            mock_tts = MagicMock()
            mock_tts.sample_rate = 44100
            mock_style = MagicMock()

            with patch("src.model.onnx_tts.load_text_to_speech", return_value=mock_tts):
                with patch("src.model.onnx_tts.load_voice_style", return_value=mock_style):
                    loader.load()

                    assert loader.is_loaded is True
                    assert loader.sample_rate == 44100
                    assert set(loader.available_voices) == {"F1", "M1"}

    def test_load_idempotent(self, temp_dir: Path) -> None:
        """Calling load multiple times is safe."""
        model_path = temp_dir / "model"
        model_path.mkdir()
        voice_styles_path = temp_dir / "voice_styles"
        voice_styles_path.mkdir()
        (voice_styles_path / "F1.json").write_text("{}")
        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            mock_settings.voice_styles_path = voice_styles_path
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()

            mock_tts = MagicMock()
            mock_tts.sample_rate = 44100
            mock_style = MagicMock()

            with patch(
                "src.model.onnx_tts.load_text_to_speech", return_value=mock_tts
            ) as mock_load_tts:
                with patch("src.model.onnx_tts.load_voice_style", return_value=mock_style):
                    loader.load()
                    loader.load()  # Should not raise or create new instance

                    mock_load_tts.assert_called_once()

    def test_unload_clears_model(self, temp_dir: Path) -> None:
        """unload clears the loaded model."""
        model_path = temp_dir / "model"
        model_path.mkdir()
        voice_styles_path = temp_dir / "voice_styles"
        voice_styles_path.mkdir()
        (voice_styles_path / "F1.json").write_text("{}")
        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            mock_settings.voice_styles_path = voice_styles_path
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()

            mock_tts = MagicMock()
            mock_tts.sample_rate = 44100
            mock_style = MagicMock()

            with patch("src.model.onnx_tts.load_text_to_speech", return_value=mock_tts):
                with patch("src.model.onnx_tts.load_voice_style", return_value=mock_style):
                    loader.load()
                    assert loader.is_loaded is True

                    loader.unload()
                    assert loader.is_loaded is False


class TestModelLoaderGetTTS:
    """Tests for ModelLoader.get_tts method."""

    def test_get_tts_raises_when_not_loaded(self) -> None:
        """get_tts raises ModelError when model not loaded."""
        loader = get_model_loader()
        with pytest.raises(ModelError) as exc_info:
            loader.get_tts()

        assert "not loaded" in str(exc_info.value).lower()

    def test_sample_rate_raises_when_not_loaded(self) -> None:
        """sample_rate raises ModelError when model not loaded."""
        loader = get_model_loader()
        with pytest.raises(ModelError):
            _ = loader.sample_rate

    def test_available_voices_raises_when_not_loaded(self) -> None:
        """available_voices raises ModelError when model not loaded."""
        loader = get_model_loader()
        with pytest.raises(ModelError):
            _ = loader.available_voices


class TestModelLoaderWarmup:
    """Tests for ModelLoader.warm_up method."""

    def test_warmup_raises_when_not_loaded(self) -> None:
        """warm_up raises ModelError when model not loaded."""
        loader = get_model_loader()
        with pytest.raises(ModelError) as exc_info:
            loader.warm_up()

        assert "not loaded" in str(exc_info.value).lower()

    def test_warmup_returns_duration(self, temp_dir: Path) -> None:
        """warm_up returns synthesis duration."""
        model_path = temp_dir / "model"
        model_path.mkdir()
        voice_styles_path = temp_dir / "voice_styles"
        voice_styles_path.mkdir()
        (voice_styles_path / "F1.json").write_text("{}")
        with patch("src.model.loader.get_settings") as mock_get_settings:
            mock_settings = MagicMock()
            mock_settings.model_path = model_path
            mock_settings.voice_styles_path = voice_styles_path
            mock_get_settings.return_value = mock_settings

            loader = get_model_loader()

            mock_style = MagicMock()
            mock_tts = MagicMock()
            mock_tts.sample_rate = 44100
            mock_tts.return_value = (MagicMock(), MagicMock())

            with patch("src.model.onnx_tts.load_text_to_speech", return_value=mock_tts):
                with patch("src.model.onnx_tts.load_voice_style", return_value=mock_style):
                    loader.load()
                    duration = loader.warm_up()

                    assert isinstance(duration, float)
                    assert duration >= 0
                    assert mock_tts.call_count >= 1
