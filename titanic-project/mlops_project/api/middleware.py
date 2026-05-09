"""FastAPI middleware for request tracing and observability."""

from __future__ import annotations

import time
from typing import Callable

from fastapi import Request, Response

from utils.logger import get_logger


async def observability_middleware(request: Request, call_next: Callable) -> Response:
    """Capture latency, status codes, and errors for every API request."""

    logger = get_logger("api_service", "api_log")
    start_time = time.time()

    try:
        response = await call_next(request)
        duration_ms = (time.time() - start_time) * 1000
        logger.info(
            "API request completed",
            extra={
                "service": "api_service",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": round(duration_ms, 2),
            },
        )
        return response
    except Exception as exc:
        duration_ms = (time.time() - start_time) * 1000
        logger.error(
            "API request failed",
            extra={
                "service": "api_service",
                "method": request.method,
                "path": request.url.path,
                "status_code": 500,
                "latency_ms": round(duration_ms, 2),
                "error": str(exc),
            },
        )
        raise
