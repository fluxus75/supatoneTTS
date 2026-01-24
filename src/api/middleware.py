"""Middleware for FastAPI application.

This module provides middleware for:
- CORS (Cross-Origin Resource Sharing) configuration
- Request ID injection for logging
- CSP (Content Security Policy) header management for development
"""

from __future__ import annotations

import logging
import uuid
from typing import Callable

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)


def setup_cors(app: FastAPI) -> None:
    """Configure CORS middleware for the application.

    For local deployment, allows all origins. No authentication is used,
    so credentials are not enabled.

    Args:
        app: FastAPI application instance.
    """
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Allow all origins for local use
        allow_credentials=False,  # No auth = no need for credentials
        allow_methods=["GET", "POST"],  # Only needed methods
        allow_headers=["Content-Type", "X-Request-ID"],  # Explicit headers
    )
    logger.info("CORS middleware configured (allow all origins, no credentials)")


class CSPRemovalMiddleware(BaseHTTPMiddleware):
    """Middleware to remove restrictive CSP headers in development only.

    This middleware removes Content-Security-Policy headers that may be set by
    browser extensions or proxies during development. It ensures that the web UI
    can load and execute scripts normally.

    WARNING: This middleware should ONLY be used in development environments.
    In production, use proper CSP configuration for security.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Response]
    ) -> Response:
        """Remove CSP headers from response (development only).

        Args:
            request: Incoming HTTP request.
            call_next: Next middleware or route handler.

        Returns:
            HTTP response with CSP headers removed.
        """
        import os

        # SECURITY: Only remove CSP headers in development
        if os.getenv("TTS_ENV", "development").lower() not in ("development", "dev"):
            logger.warning("CSP removal middleware active in non-development environment")
            return await call_next(request)

        response = await call_next(request)

        # Remove restrictive CSP headers that may be set by proxies/extensions
        headers_to_remove = [
            "content-security-policy",
            "content-security-policy-report-only",
            "x-content-security-policy",
        ]

        for header in headers_to_remove:
            if header in response.headers:
                del response.headers[header]
                logger.debug("Removed CSP header (dev mode): %s", header)

        return response


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Middleware to inject unique request ID for logging and tracing.

    Adds a unique UUID to each request for correlation in logs.
    The request ID is available via request.state.request_id
    and added to response headers as X-Request-ID.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Response]
    ) -> Response:
        """Process request and inject request ID.

        Args:
            request: Incoming HTTP request.
            call_next: Next middleware or route handler.

        Returns:
            HTTP response with X-Request-ID header.
        """
        # Generate unique request ID
        request_id = str(uuid.uuid4())

        # Attach to request state for use in handlers
        request.state.request_id = request_id

        # Log request start
        logger.info(
            "Request started: %s %s [%s]",
            request.method,
            request.url.path,
            request_id,
        )

        # Process request
        response = await call_next(request)

        # Add request ID to response headers
        response.headers["X-Request-ID"] = request_id

        # Log request completion
        logger.info(
            "Request completed: %s %s [%s] - %d",
            request.method,
            request.url.path,
            request_id,
            response.status_code,
        )

        return response


def setup_middlewares(app: FastAPI) -> None:
    """Setup all middlewares for the application.

    Args:
        app: FastAPI application instance.
    """
    # CORS (must be first in the setup list, added last in execution)
    setup_cors(app)

    # CSP Removal (for development - remove restrictive CSP headers)
    app.add_middleware(CSPRemovalMiddleware)

    # Request ID injection
    app.add_middleware(RequestIDMiddleware)

    logger.info("All middlewares configured")
