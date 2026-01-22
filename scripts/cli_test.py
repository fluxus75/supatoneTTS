#!/usr/bin/env python3
"""CLI test script for supatoneTTS synthesis.

This script provides a command-line interface for testing the TTS engine
with various options and validations.

Usage:
    # Validate system only
    python scripts/cli_test.py --validate-only

    # Synthesize with defaults
    python scripts/cli_test.py "Hello, world!"

    # Synthesize with options
    python scripts/cli_test.py "안녕하세요" -v F1 -s 1.0 -q 5

    # Synthesize multiple sentences (newline separated)
    python scripts/cli_test.py "안녕하세요\n반갑습니다" --split

    # Synthesize to specific file
    python scripts/cli_test.py "Test" -o output/test.wav
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_settings
from src.model.loader import get_model_loader
from src.tts.batch import BatchProgress, get_batch_synthesizer
from src.tts.engine import SynthesisOptions, get_tts_engine


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for CLI output."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )


def validate_system() -> bool:
    """Validate system requirements and print results.

    Returns:
        True if validation passed, False otherwise.
    """
    print("=" * 60)
    print("System Validation")
    print("=" * 60)

    loader = get_model_loader()
    validation = loader.validate_system()

    print(f"  ffmpeg available:    {'✓' if validation.ffmpeg_available else '✗'}")
    print(f"  Model path exists:   {'✓' if validation.model_path_exists else '✗'}")
    print(f"  ONNX files present:  {'✓' if validation.onnx_files_exist else '✗'}")
    print(f"  Available voices:    {list(validation.available_voices)}")

    if validation.errors:
        print("\nErrors:")
        for error in validation.errors:
            print(f"  - {error}")

    print(f"\nValidation: {'PASSED ✓' if validation.is_valid else 'FAILED ✗'}")
    print("=" * 60)

    return validation.is_valid


def load_model(warmup: bool = True) -> bool:
    """Load the TTS model.

    Args:
        warmup: Whether to run warmup synthesis.

    Returns:
        True if model loaded successfully, False otherwise.
    """
    print("\nLoading TTS model...")

    try:
        loader = get_model_loader()
        loader.load(auto_download=False)

        print(f"  Sample rate: {loader.sample_rate} Hz")
        print(f"  Voices: {loader.available_voices}")

        if warmup:
            print("\nWarming up model...")
            duration = loader.warm_up()
            print(f"  Warmup completed in {duration:.2f}s")

        print("Model loaded successfully ✓")
        return True

    except Exception as e:
        print(f"Failed to load model: {e}")
        return False


def print_progress(progress: BatchProgress) -> None:
    """Print progress update for batch synthesis."""
    latest = progress.completed_results[-1] if progress.completed_results else None
    duration_str = f"{latest.duration_seconds:.2f}s" if latest else "N/A"
    print(f"  [{progress.current}/{progress.total}] {progress.percentage:.0f}% - {duration_str}")


def synthesize(
    text: str,
    voice: str = "F1",
    speed: float = 1.0,
    quality: int = 5,
    output: str | None = None,
    split: bool = False,
) -> bool:
    """Synthesize text to audio.

    Args:
        text: Text to synthesize.
        voice: Voice style name.
        speed: Speech speed multiplier.
        quality: Synthesis quality (total_steps).
        output: Output file path (optional).
        split: If True, split text by newlines into multiple sentences.

    Returns:
        True if synthesis succeeded, False otherwise.
    """
    # Parse escaped newlines in text
    text = text.replace("\\n", "\n")

    print("\n" + "=" * 60)
    print("TTS Synthesis")
    print("=" * 60)

    # Preview text
    preview = text.replace("\n", "\\n")
    print(f"  Text: {preview[:50]}{'...' if len(preview) > 50 else ''}")
    print(f"  Voice: {voice}")
    print(f"  Speed: {speed}")
    print(f"  Quality: {quality}")
    print(f"  Split mode: {'ON' if split else 'OFF'}")

    try:
        options = SynthesisOptions(
            voice=voice,
            speed=speed,
            total_steps=quality,
        )

        settings = get_settings()
        settings.output_dir.mkdir(parents=True, exist_ok=True)

        if split or "\n" in text:
            # Batch synthesis mode
            print("\n  Processing sentences:")
            synthesizer = get_batch_synthesizer()
            batch_result = synthesizer.synthesize_text(
                text=text,
                options=options,
                split=True,
                progress_callback=print_progress,
            )

            print(f"\n  Results: {len(batch_result.results)} files generated")
            print(f"  Total duration: {batch_result.total_duration:.2f}s")

            # Save each result to output directory
            for idx, result in enumerate(batch_result.results, start=1):
                if output:
                    # If output specified, append index
                    output_path = Path(output)
                    stem = output_path.stem
                    suffix = output_path.suffix or ".wav"
                    file_path = output_path.parent / f"{stem}_{idx:03d}{suffix}"
                else:
                    file_path = settings.output_dir / f"batch_{idx:03d}.wav"

                # Save using TTS engine
                engine = get_tts_engine()
                tts = engine._loader.get_tts()
                audio_2d = result.audio_data.reshape(1, -1)
                file_path.parent.mkdir(parents=True, exist_ok=True)
                tts.save_audio(audio_2d, str(file_path))
                print(f"    [{idx}] {file_path}")

        else:
            # Single sentence mode
            engine = get_tts_engine()

            if output:
                output_path = Path(output)
                result = engine.synthesize_to_file(text, output_path, options)
                print(f"\nOutput: {result.file_path}")
            else:
                result = engine.synthesize_to_output_dir(text, options)
                print(f"\nOutput: {result.file_path}")

            print(f"  Duration: {result.duration_seconds:.2f}s")
            print(f"  Sample rate: {result.sample_rate} Hz")
            print(f"  Samples: {len(result.audio_data):,}")

        print("\nSynthesis completed successfully ✓")
        return True

    except Exception as e:
        print(f"\nSynthesis failed: {e}")
        return False


def main() -> int:
    """Main entry point for CLI.

    Returns:
        Exit code (0 for success, 1 for failure).
    """
    parser = argparse.ArgumentParser(
        description="supatoneTTS CLI test tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/cli_test.py --validate-only
  python scripts/cli_test.py "Hello, world!"
  python scripts/cli_test.py "안녕하세요" -v F1 -s 1.0
  python scripts/cli_test.py "Hello\\nWorld" --split
  python scripts/cli_test.py "Test" -o output/test.wav --verbose
        """,
    )

    parser.add_argument(
        "text",
        nargs="?",
        help="Text to synthesize (use \\n for newlines)",
    )
    parser.add_argument(
        "-v", "--voice",
        default="F1",
        help="Voice style (default: F1)",
    )
    parser.add_argument(
        "-s", "--speed",
        type=float,
        default=1.0,
        help="Speech speed 0.5-2.0 (default: 1.0)",
    )
    parser.add_argument(
        "-q", "--quality",
        type=int,
        default=5,
        help="Quality level 2-15 (default: 5)",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output WAV file path",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="Split text by newlines into multiple sentences",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate system, don't synthesize",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip model warmup",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    # Always validate system first
    if not validate_system():
        if args.validate_only:
            return 1
        print("\nWarning: System validation failed, attempting to proceed anyway...")

    if args.validate_only:
        return 0

    # Check if text is provided for synthesis
    if not args.text:
        parser.error("Text argument required for synthesis (or use --validate-only)")

    # Load model
    if not load_model(warmup=not args.no_warmup):
        return 1

    # Synthesize
    if not synthesize(
        text=args.text,
        voice=args.voice,
        speed=args.speed,
        quality=args.quality,
        output=args.output,
        split=args.split,
    ):
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
