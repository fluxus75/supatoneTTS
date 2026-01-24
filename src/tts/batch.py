"""Batch synthesis for multi-sentence TTS.

This module provides BatchSynthesizer for processing multiple sentences
with progress tracking and callback support.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from src.model.interfaces import ModelType
from src.tts.engine import SynthesisOptions, SynthesisResult, get_tts_engine
from src.utils.text_processor import get_text_processor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchProgress:
    """Immutable progress information for batch synthesis.

    Attributes:
        current: Number of sentences completed (1-indexed).
        total: Total number of sentences to process.
        completed_results: Tuple of results completed so far.
    """

    current: int
    total: int
    completed_results: tuple[SynthesisResult, ...]

    @property
    def percentage(self) -> float:
        """Calculate progress percentage (0-100)."""
        if self.total == 0:
            return 100.0
        return (self.current / self.total) * 100


@dataclass(frozen=True)
class BatchResult:
    """Immutable result of batch synthesis.

    Attributes:
        results: Tuple of SynthesisResult for each sentence.
        total_duration: Sum of all audio durations in seconds.
    """

    results: tuple[SynthesisResult, ...]
    total_duration: float


class BatchSynthesizer:
    """Synthesizes multiple sentences with progress tracking.

    This class provides batch processing of sentences with optional
    progress callbacks for UI updates or logging.

    Usage:
        synthesizer = get_batch_synthesizer()
        result = synthesizer.synthesize_batch(
            sentences=["Hello", "World"],
            options=SynthesisOptions(voice="F1"),
            progress_callback=lambda p: print(f"{p.percentage}%"),
        )
    """

    def __init__(self) -> None:
        """Initialize BatchSynthesizer."""
        self._engine = get_tts_engine()
        self._text_processor = get_text_processor()

    def synthesize_batch(
        self,
        sentences: list[str],
        options: SynthesisOptions,
        model: ModelType | str | None = None,
        progress_callback: Callable[[BatchProgress], None] | None = None,
    ) -> BatchResult:
        """Synthesize multiple sentences sequentially.

        Args:
            sentences: List of sentences to synthesize.
            options: Synthesis options applied to all sentences.
            model: Optional model selection override.
            progress_callback: Optional callback for progress updates.
                              Called after each sentence is completed.

        Returns:
            BatchResult with all synthesis results.

        Raises:
            ModelError: If any synthesis fails.
            InvalidVoiceError: If voice is invalid.
        """
        if not sentences:
            return BatchResult(results=(), total_duration=0.0)

        total = len(sentences)
        results: list[SynthesisResult] = []
        total_duration = 0.0

        logger.info(f"Starting batch synthesis of {total} sentences")

        for idx, sentence in enumerate(sentences, start=1):
            logger.debug(f"Synthesizing sentence {idx}/{total}: {sentence[:30]}...")

            result = self._engine.synthesize(sentence, options, model=model)
            results.append(result)
            total_duration += result.duration_seconds

            if progress_callback is not None:
                progress = BatchProgress(
                    current=idx,
                    total=total,
                    completed_results=tuple(results),
                )
                progress_callback(progress)

        logger.info(
            f"Batch synthesis complete: {total} sentences, "
            f"{total_duration:.2f}s total duration"
        )

        return BatchResult(
            results=tuple(results),
            total_duration=total_duration,
        )

    def synthesize_text(
        self,
        text: str,
        options: SynthesisOptions,
        split: bool = True,
        model: ModelType | str | None = None,
        progress_callback: Callable[[BatchProgress], None] | None = None,
    ) -> BatchResult:
        """Process and synthesize text with automatic sentence splitting.

        Args:
            text: Input text (may contain multiple sentences).
            options: Synthesis options.
            split: If True, split by newlines. If False, treat as single sentence.
            model: Optional model selection override.
            progress_callback: Optional progress callback.

        Returns:
            BatchResult with synthesis results.

        Raises:
            TooManySentencesError: If sentence count exceeds limit.
            TextTooLongError: If any sentence exceeds length limit.
            ModelError: If synthesis fails.
        """
        processed = self._text_processor.process(text, split=split)

        logger.info(
            f"Processing text: {len(processed.sentences)} sentences, "
            f"split={split}"
        )

        return self.synthesize_batch(
            sentences=list(processed.sentences),
            options=options,
            model=model,
            progress_callback=progress_callback,
        )


# Module-level singleton
_batch_synthesizer: BatchSynthesizer | None = None


def get_batch_synthesizer() -> BatchSynthesizer:
    """Get the singleton BatchSynthesizer instance.

    Returns:
        The global BatchSynthesizer instance.
    """
    global _batch_synthesizer
    if _batch_synthesizer is None:
        _batch_synthesizer = BatchSynthesizer()
    return _batch_synthesizer
