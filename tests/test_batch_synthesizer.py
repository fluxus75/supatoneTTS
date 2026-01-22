"""Tests for BatchSynthesizer - TDD RED phase.

These tests define the expected behavior of BatchSynthesizer before implementation.
"""

from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

from src.model.loader import ModelLoader
from src.tts.batch import (
    BatchProgress,
    BatchResult,
    BatchSynthesizer,
    get_batch_synthesizer,
)
from src.tts.engine import SynthesisOptions, SynthesisResult


@pytest.fixture(autouse=True)
def reset_singletons() -> Generator[None, None, None]:
    """Reset singletons before each test."""
    ModelLoader._instance = None
    import src.tts.engine as engine_module
    import src.tts.batch as batch_module

    engine_module._engine = None
    batch_module._batch_synthesizer = None
    yield
    ModelLoader._instance = None
    engine_module._engine = None
    batch_module._batch_synthesizer = None


@pytest.fixture
def mock_engine() -> Generator[MagicMock, None, None]:
    """Create a mock TTSEngine."""
    with patch("src.tts.batch.get_tts_engine") as mock_get_engine:
        mock_engine = MagicMock()

        def create_result(text: str, options: SynthesisOptions) -> SynthesisResult:
            # Simulate audio data based on text length
            samples = len(text) * 4410  # ~0.1s per character at 44100Hz
            audio = np.zeros(samples, dtype=np.float32)
            return SynthesisResult(
                audio_data=audio,
                sample_rate=44100,
                duration_seconds=samples / 44100,
                file_path=None,
            )

        mock_engine.synthesize.side_effect = create_result
        mock_get_engine.return_value = mock_engine
        yield mock_engine


class TestBatchProgress:
    """Tests for BatchProgress dataclass."""

    def test_creation(self) -> None:
        """BatchProgress can be created with required fields."""
        progress = BatchProgress(
            current=1,
            total=5,
            completed_results=(),
        )
        assert progress.current == 1
        assert progress.total == 5
        assert progress.completed_results == ()

    def test_with_completed_results(self) -> None:
        """BatchProgress can include completed results."""
        audio = np.zeros(44100, dtype=np.float32)
        result = SynthesisResult(
            audio_data=audio,
            sample_rate=44100,
            duration_seconds=1.0,
            file_path=None,
        )
        progress = BatchProgress(
            current=2,
            total=5,
            completed_results=(result,),
        )
        assert len(progress.completed_results) == 1

    def test_progress_percentage(self) -> None:
        """BatchProgress calculates progress percentage."""
        progress = BatchProgress(current=3, total=10, completed_results=())
        assert progress.percentage == 30.0

    def test_progress_percentage_zero_total(self) -> None:
        """BatchProgress handles zero total gracefully."""
        progress = BatchProgress(current=0, total=0, completed_results=())
        assert progress.percentage == 100.0

    def test_frozen_dataclass(self) -> None:
        """BatchProgress is immutable."""
        progress = BatchProgress(current=1, total=5, completed_results=())
        with pytest.raises(AttributeError):
            progress.current = 2  # type: ignore


class TestBatchResult:
    """Tests for BatchResult dataclass."""

    def test_creation(self) -> None:
        """BatchResult can be created with results."""
        audio = np.zeros(44100, dtype=np.float32)
        result = SynthesisResult(
            audio_data=audio,
            sample_rate=44100,
            duration_seconds=1.0,
            file_path=None,
        )
        batch = BatchResult(
            results=(result, result),
            total_duration=2.0,
        )
        assert len(batch.results) == 2
        assert batch.total_duration == 2.0

    def test_empty_results(self) -> None:
        """BatchResult can be created with empty results."""
        batch = BatchResult(results=(), total_duration=0.0)
        assert batch.results == ()
        assert batch.total_duration == 0.0

    def test_frozen_dataclass(self) -> None:
        """BatchResult is immutable."""
        batch = BatchResult(results=(), total_duration=0.0)
        with pytest.raises(AttributeError):
            batch.total_duration = 1.0  # type: ignore


class TestBatchSynthesizerSynthesize:
    """Tests for BatchSynthesizer.synthesize_batch method."""

    def test_synthesize_single_sentence(self, mock_engine: MagicMock) -> None:
        """synthesize_batch handles single sentence."""
        synthesizer = BatchSynthesizer()
        result = synthesizer.synthesize_batch(
            sentences=["Hello"],
            options=SynthesisOptions(),
        )

        assert len(result.results) == 1
        mock_engine.synthesize.assert_called_once()

    def test_synthesize_multiple_sentences(self, mock_engine: MagicMock) -> None:
        """synthesize_batch processes multiple sentences."""
        synthesizer = BatchSynthesizer()
        result = synthesizer.synthesize_batch(
            sentences=["Hello", "World", "Test"],
            options=SynthesisOptions(),
        )

        assert len(result.results) == 3
        assert mock_engine.synthesize.call_count == 3

    def test_synthesize_empty_list(self, mock_engine: MagicMock) -> None:
        """synthesize_batch handles empty sentence list."""
        synthesizer = BatchSynthesizer()
        result = synthesizer.synthesize_batch(
            sentences=[],
            options=SynthesisOptions(),
        )

        assert result.results == ()
        assert result.total_duration == 0.0
        mock_engine.synthesize.assert_not_called()

    def test_synthesize_passes_options(self, mock_engine: MagicMock) -> None:
        """synthesize_batch passes options to engine."""
        synthesizer = BatchSynthesizer()
        options = SynthesisOptions(voice="M1", speed=1.5, total_steps=10)

        synthesizer.synthesize_batch(
            sentences=["Hello"],
            options=options,
        )

        mock_engine.synthesize.assert_called_once_with("Hello", options)

    def test_synthesize_calculates_total_duration(self, mock_engine: MagicMock) -> None:
        """synthesize_batch calculates total duration correctly."""
        synthesizer = BatchSynthesizer()
        result = synthesizer.synthesize_batch(
            sentences=["Hello", "World"],
            options=SynthesisOptions(),
        )

        # Total duration should be sum of individual durations
        expected_total = sum(r.duration_seconds for r in result.results)
        assert result.total_duration == pytest.approx(expected_total, rel=1e-3)


class TestBatchSynthesizerProgressCallback:
    """Tests for BatchSynthesizer progress callback."""

    def test_callback_called_for_each_sentence(self, mock_engine: MagicMock) -> None:
        """Progress callback is called for each sentence."""
        synthesizer = BatchSynthesizer()
        callback = MagicMock()

        synthesizer.synthesize_batch(
            sentences=["A", "B", "C"],
            options=SynthesisOptions(),
            progress_callback=callback,
        )

        assert callback.call_count == 3

    def test_callback_receives_correct_progress(self, mock_engine: MagicMock) -> None:
        """Progress callback receives correct BatchProgress."""
        synthesizer = BatchSynthesizer()
        progress_updates: list[BatchProgress] = []

        def track_progress(progress: BatchProgress) -> None:
            progress_updates.append(progress)

        synthesizer.synthesize_batch(
            sentences=["A", "B", "C"],
            options=SynthesisOptions(),
            progress_callback=track_progress,
        )

        assert len(progress_updates) == 3

        # First callback: current=1, total=3
        assert progress_updates[0].current == 1
        assert progress_updates[0].total == 3
        assert len(progress_updates[0].completed_results) == 1

        # Second callback: current=2, total=3
        assert progress_updates[1].current == 2
        assert progress_updates[1].total == 3
        assert len(progress_updates[1].completed_results) == 2

        # Third callback: current=3, total=3
        assert progress_updates[2].current == 3
        assert progress_updates[2].total == 3
        assert len(progress_updates[2].completed_results) == 3

    def test_no_callback_when_none(self, mock_engine: MagicMock) -> None:
        """No error when callback is None."""
        synthesizer = BatchSynthesizer()

        # Should not raise
        result = synthesizer.synthesize_batch(
            sentences=["A", "B"],
            options=SynthesisOptions(),
            progress_callback=None,
        )

        assert len(result.results) == 2


class TestBatchSynthesizerErrorHandling:
    """Tests for BatchSynthesizer error handling."""

    def test_propagates_engine_error(self, mock_engine: MagicMock) -> None:
        """synthesize_batch propagates engine errors."""
        from src.exceptions import ModelError

        mock_engine.synthesize.side_effect = ModelError("Synthesis failed")
        synthesizer = BatchSynthesizer()

        with pytest.raises(ModelError):
            synthesizer.synthesize_batch(
                sentences=["Hello"],
                options=SynthesisOptions(),
            )

    def test_partial_failure_raises(self, mock_engine: MagicMock) -> None:
        """synthesize_batch raises on partial failure."""
        from src.exceptions import ModelError

        # First call succeeds, second fails
        audio = np.zeros(44100, dtype=np.float32)
        mock_engine.synthesize.side_effect = [
            SynthesisResult(
                audio_data=audio,
                sample_rate=44100,
                duration_seconds=1.0,
                file_path=None,
            ),
            ModelError("Failed on second"),
        ]

        synthesizer = BatchSynthesizer()

        with pytest.raises(ModelError):
            synthesizer.synthesize_batch(
                sentences=["OK", "FAIL"],
                options=SynthesisOptions(),
            )


class TestBatchSynthesizerWithTextProcessor:
    """Tests for BatchSynthesizer integration with TextProcessor."""

    def test_synthesize_text_splits_and_synthesizes(self, mock_engine: MagicMock) -> None:
        """synthesize_text splits text and synthesizes each sentence."""
        synthesizer = BatchSynthesizer()
        result = synthesizer.synthesize_text(
            text="Hello\nWorld",
            options=SynthesisOptions(),
        )

        assert len(result.results) == 2
        assert mock_engine.synthesize.call_count == 2

    def test_synthesize_text_single_sentence(self, mock_engine: MagicMock) -> None:
        """synthesize_text handles single sentence."""
        synthesizer = BatchSynthesizer()
        result = synthesizer.synthesize_text(
            text="Hello, world!",
            options=SynthesisOptions(),
        )

        assert len(result.results) == 1

    def test_synthesize_text_with_split_disabled(self, mock_engine: MagicMock) -> None:
        """synthesize_text respects split=False."""
        synthesizer = BatchSynthesizer()
        result = synthesizer.synthesize_text(
            text="Hello\nWorld",
            options=SynthesisOptions(),
            split=False,
        )

        # Should be treated as single sentence
        assert len(result.results) == 1


class TestGetBatchSynthesizer:
    """Tests for get_batch_synthesizer factory function."""

    def test_returns_instance(self, mock_engine: MagicMock) -> None:
        """get_batch_synthesizer returns BatchSynthesizer instance."""
        synthesizer = get_batch_synthesizer()
        assert isinstance(synthesizer, BatchSynthesizer)

    def test_returns_singleton(self, mock_engine: MagicMock) -> None:
        """get_batch_synthesizer returns same instance."""
        synth1 = get_batch_synthesizer()
        synth2 = get_batch_synthesizer()
        assert synth1 is synth2
