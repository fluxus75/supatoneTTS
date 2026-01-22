"""Tests for TextProcessor - TDD RED phase.

These tests define the expected behavior of TextProcessor before implementation.
"""

import pytest

from src.utils.text_processor import ProcessedText, TextProcessor, get_text_processor


class TestProcessedText:
    """Tests for ProcessedText dataclass."""

    def test_creation(self) -> None:
        """ProcessedText can be created with required fields."""
        result = ProcessedText(
            original="Hello\nWorld",
            sentences=("Hello", "World"),
            is_single=False,
        )
        assert result.original == "Hello\nWorld"
        assert result.sentences == ("Hello", "World")
        assert result.is_single is False

    def test_single_sentence(self) -> None:
        """ProcessedText correctly identifies single sentence."""
        result = ProcessedText(
            original="Hello",
            sentences=("Hello",),
            is_single=True,
        )
        assert result.is_single is True
        assert len(result.sentences) == 1

    def test_frozen_dataclass(self) -> None:
        """ProcessedText is immutable."""
        result = ProcessedText(
            original="Hello",
            sentences=("Hello",),
            is_single=True,
        )
        with pytest.raises(AttributeError):
            result.original = "Changed"  # type: ignore


class TestTextProcessorNormalize:
    """Tests for TextProcessor.normalize method."""

    def test_strip_whitespace(self) -> None:
        """normalize strips leading/trailing whitespace."""
        processor = TextProcessor()
        assert processor.normalize("  hello  ") == "hello"

    def test_normalize_multiple_spaces(self) -> None:
        """normalize collapses multiple spaces to single space."""
        processor = TextProcessor()
        assert processor.normalize("hello    world") == "hello world"

    def test_normalize_tabs_to_spaces(self) -> None:
        """normalize converts tabs to spaces."""
        processor = TextProcessor()
        assert processor.normalize("hello\tworld") == "hello world"

    def test_normalize_preserves_newlines(self) -> None:
        """normalize preserves newlines for later splitting."""
        processor = TextProcessor()
        result = processor.normalize("hello\nworld")
        assert "\n" in result

    def test_normalize_empty_string(self) -> None:
        """normalize handles empty string."""
        processor = TextProcessor()
        assert processor.normalize("") == ""

    def test_normalize_only_whitespace(self) -> None:
        """normalize handles whitespace-only string."""
        processor = TextProcessor()
        assert processor.normalize("   \t  ") == ""

    def test_normalize_removes_control_characters(self) -> None:
        """normalize removes control characters except newline."""
        processor = TextProcessor()
        # \r (carriage return), \x00 (null) should be removed
        result = processor.normalize("hello\r\nworld\x00")
        assert "\r" not in result
        assert "\x00" not in result
        assert "hello" in result
        assert "world" in result


class TestTextProcessorSplitSentences:
    """Tests for TextProcessor.split_sentences method."""

    def test_split_by_newline(self) -> None:
        """split_sentences splits text by newline."""
        processor = TextProcessor()
        result = processor.split_sentences("hello\nworld")
        assert result == ["hello", "world"]

    def test_split_multiple_newlines(self) -> None:
        """split_sentences handles multiple consecutive newlines."""
        processor = TextProcessor()
        result = processor.split_sentences("hello\n\n\nworld")
        assert result == ["hello", "world"]

    def test_split_strips_each_sentence(self) -> None:
        """split_sentences strips whitespace from each sentence."""
        processor = TextProcessor()
        result = processor.split_sentences("  hello  \n  world  ")
        assert result == ["hello", "world"]

    def test_split_filters_empty_sentences(self) -> None:
        """split_sentences filters out empty sentences."""
        processor = TextProcessor()
        result = processor.split_sentences("hello\n\n\n\nworld")
        assert result == ["hello", "world"]

    def test_split_single_sentence(self) -> None:
        """split_sentences returns single-item list for no newlines."""
        processor = TextProcessor()
        result = processor.split_sentences("hello world")
        assert result == ["hello world"]

    def test_split_empty_string(self) -> None:
        """split_sentences returns empty list for empty string."""
        processor = TextProcessor()
        result = processor.split_sentences("")
        assert result == []

    def test_split_preserves_punctuation(self) -> None:
        """split_sentences preserves punctuation within sentences."""
        processor = TextProcessor()
        result = processor.split_sentences("Hello, world!\nHow are you?")
        assert result == ["Hello, world!", "How are you?"]

    def test_split_unicode_text(self) -> None:
        """split_sentences handles Korean and other unicode."""
        processor = TextProcessor()
        result = processor.split_sentences("안녕하세요\n반갑습니다")
        assert result == ["안녕하세요", "반갑습니다"]

    def test_split_mixed_content(self) -> None:
        """split_sentences handles mixed Korean and English."""
        processor = TextProcessor()
        result = processor.split_sentences("Hello 안녕\nWorld 세계")
        assert result == ["Hello 안녕", "World 세계"]


class TestTextProcessorProcess:
    """Tests for TextProcessor.process method."""

    def test_process_single_sentence(self) -> None:
        """process identifies single sentence correctly."""
        processor = TextProcessor()
        result = processor.process("Hello, world!")

        assert result.original == "Hello, world!"
        assert result.sentences == ("Hello, world!",)
        assert result.is_single is True

    def test_process_multiple_sentences(self) -> None:
        """process splits multiple sentences."""
        processor = TextProcessor()
        result = processor.process("Hello\nWorld")

        assert result.sentences == ("Hello", "World")
        assert result.is_single is False

    def test_process_with_split_disabled(self) -> None:
        """process keeps text as single sentence when split=False."""
        processor = TextProcessor()
        result = processor.process("Hello\nWorld", split=False)

        assert len(result.sentences) == 1
        assert result.is_single is True

    def test_process_normalizes_text(self) -> None:
        """process normalizes text before splitting."""
        processor = TextProcessor()
        result = processor.process("  Hello  \n  World  ")

        assert result.sentences == ("Hello", "World")

    def test_process_empty_string(self) -> None:
        """process handles empty string."""
        processor = TextProcessor()
        result = processor.process("")

        assert result.sentences == ()
        assert result.is_single is True

    def test_process_whitespace_only(self) -> None:
        """process handles whitespace-only string."""
        processor = TextProcessor()
        result = processor.process("   \n   \n   ")

        assert result.sentences == ()
        assert result.is_single is True

    def test_process_preserves_original(self) -> None:
        """process preserves original text."""
        processor = TextProcessor()
        original = "  Hello  \n  World  "
        result = processor.process(original)

        assert result.original == original

    def test_process_connected_sentence(self) -> None:
        """process keeps connected sentence as single."""
        processor = TextProcessor()
        result = processor.process("안녕하세요, 반갑습니다.")

        assert result.sentences == ("안녕하세요, 반갑습니다.",)
        assert result.is_single is True

    def test_process_many_sentences(self) -> None:
        """process handles many sentences."""
        processor = TextProcessor()
        text = "\n".join([f"Sentence {i}" for i in range(10)])
        result = processor.process(text)

        assert len(result.sentences) == 10
        assert result.is_single is False


class TestTextProcessorValidation:
    """Tests for TextProcessor validation."""

    def test_max_sentences_limit(self) -> None:
        """process respects max_sentences limit."""
        processor = TextProcessor(max_sentences=5)
        text = "\n".join([f"Sentence {i}" for i in range(10)])

        from src.exceptions import TooManySentencesError
        with pytest.raises(TooManySentencesError) as exc_info:
            processor.process(text)

        assert exc_info.value.details["count"] == 10
        assert exc_info.value.details["max_count"] == 5

    def test_max_sentence_length(self) -> None:
        """process validates individual sentence length."""
        processor = TextProcessor(max_sentence_length=10)

        from src.exceptions import TextTooLongError
        with pytest.raises(TextTooLongError):
            processor.process("This sentence is way too long for the limit")


class TestGetTextProcessor:
    """Tests for get_text_processor factory function."""

    def test_returns_instance(self) -> None:
        """get_text_processor returns TextProcessor instance."""
        processor = get_text_processor()
        assert isinstance(processor, TextProcessor)

    def test_uses_settings(self) -> None:
        """get_text_processor uses settings for limits."""
        processor = get_text_processor()
        # Should use default settings
        assert processor.max_sentences > 0
        assert processor.max_sentence_length > 0
