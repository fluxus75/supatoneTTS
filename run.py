#!/usr/bin/env python
"""Server entry point for Supertonic TTS service.

Run the server with:
    python run.py

Or with custom host/port:
    python run.py --host 0.0.0.0 --port 8080
"""

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.config import get_settings


def setup_logging() -> None:
    """Configure logging for the application."""
    settings = get_settings()

    # Create logs directory
    settings.logs_dir.mkdir(parents=True, exist_ok=True)

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(settings.logs_dir / "tts.log"),
        ],
    )


def main() -> None:
    """Run the TTS server."""
    parser = argparse.ArgumentParser(description="Supertonic TTS Server")
    parser.add_argument(
        "--host",
        default=None,
        help=f"Host to bind to (default: {get_settings().server_host})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Port to bind to (default: {get_settings().server_port})",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: INFO)",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging()

    # Get settings
    settings = get_settings()
    host = args.host or settings.server_host
    port = args.port or settings.server_port
    log_level = (args.log_level or settings.log_level).lower()

    # Print startup info
    print("=" * 70)
    print("Supertonic TTS Service")
    print("=" * 70)
    print(f"Host: {host}")
    print(f"Port: {port}")
    print(f"Log Level: {log_level.upper()}")
    print(f"Model Path: {settings.model_path}")
    print(f"Output Directory: {settings.output_dir}")
    print("=" * 70)
    print(f"\nServer will be available at: http://{host}:{port}")
    print(f"API Documentation: http://{host}:{port}/docs")
    print("=" * 70)

    # Run server
    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level=log_level,
    )


if __name__ == "__main__":
    main()
