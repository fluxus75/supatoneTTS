"""Text processing utilities for multi-sentence TTS.

This module provides text normalization, sentence splitting, and validation
for batch TTS synthesis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import get_settings
from src.exceptions import TextTooLongError, TooManySentencesError


@dataclass(frozen=True)
class ProcessedText:
    """Immutable result of text processing.

    Attributes:
        original: The original input text before processing.
        sentences: Tuple of processed sentences ready for synthesis.
        is_single: True if the text contains only one sentence.
    """

    original: str
    sentences: tuple[str, ...]
    is_single: bool


class TextProcessor:
    """Processes text for TTS synthesis.

    Handles text normalization, sentence splitting by newlines,
    and validation of text length and sentence count.

    Usage:
        processor = TextProcessor()
        result = processor.process("Hello\\nWorld")
        # ProcessedText(sentences=("Hello", "World"), is_single=False)
    """

    # Control characters to remove (except newline \x0a and tab \x09)
    _CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

    # Multiple whitespace (not newlines) to collapse
    _MULTI_SPACE_PATTERN = re.compile(r"[^\S\n]+")

    # Multiple newlines to normalize
    _MULTI_NEWLINE_PATTERN = re.compile(r"\n+")

    def __init__(
        self,
        max_sentences: int | None = None,
        max_sentence_length: int | None = None,
    ) -> None:
        """Initialize TextProcessor with optional limits.

        Args:
            max_sentences: Maximum number of sentences allowed.
                          Uses settings default if None.
            max_sentence_length: Maximum length of each sentence.
                                Uses settings default if None.
        """
        settings = get_settings()
        self.max_sentences = max_sentences if max_sentences is not None else settings.max_sentences
        self.max_sentence_length = (
            max_sentence_length if max_sentence_length is not None else settings.max_text_length
        )

    def normalize(self, text: str) -> str:
        """Normalize text for processing.

        Performs the following transformations:
        - Removes control characters (except newline)
        - Converts tabs and multiple spaces to single space
        - Strips leading/trailing whitespace
        - Preserves newlines for later splitting

        Args:
            text: Raw input text.

        Returns:
            Normalized text.
        """
        # Remove control characters (except newline \n which is \x0a)
        text = self._CONTROL_CHAR_PATTERN.sub("", text)

        # Collapse multiple spaces/tabs to single space (preserve newlines)
        text = self._MULTI_SPACE_PATTERN.sub(" ", text)

        # Strip leading/trailing whitespace
        text = text.strip()

        return text

    def split_sentences(self, text: str) -> list[str]:
        """Split text into sentences by newlines.

        Args:
            text: Text to split (should be normalized first).

        Returns:
            List of non-empty sentences with whitespace stripped.
        """
        if not text:
            return []

        # Split by newlines
        parts = text.split("\n")

        # Strip each part and filter empty ones
        sentences = [part.strip() for part in parts if part.strip()]

        return sentences

    def process(self, text: str, split: bool = True) -> ProcessedText:
        """Process text for TTS synthesis.

        Normalizes text, optionally splits into sentences, and validates.

        Args:
            text: Input text to process.
            split: If True, split by newlines. If False, treat as single sentence.

        Returns:
            ProcessedText with sentences ready for synthesis.

        Raises:
            TooManySentencesError: If sentence count exceeds limit.
            TextTooLongError: If any sentence exceeds length limit.
        """
        original = text
        normalized = self.normalize(text)

        if split:
            sentences = self.split_sentences(normalized)
        else:
            # Keep as single sentence, but still normalize
            if normalized:
                # Replace newlines with spaces for single-sentence mode
                single_text = self._MULTI_NEWLINE_PATTERN.sub(" ", normalized)
                single_text = self._MULTI_SPACE_PATTERN.sub(" ", single_text).strip()
                sentences = [single_text] if single_text else []
            else:
                sentences = []

        # Validate sentence count
        if len(sentences) > self.max_sentences:
            raise TooManySentencesError(count=len(sentences), max_count=self.max_sentences)

        # Validate individual sentence length
        for sentence in sentences:
            if len(sentence) > self.max_sentence_length:
                raise TextTooLongError(length=len(sentence), max_length=self.max_sentence_length)

        is_single = len(sentences) <= 1

        return ProcessedText(
            original=original,
            sentences=tuple(sentences),
            is_single=is_single,
        )


def get_text_processor() -> TextProcessor:
    """Get a TextProcessor instance with default settings.

    Returns:
        TextProcessor configured with application settings.
    """
    return TextProcessor()
