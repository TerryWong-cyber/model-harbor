"""Console JSON events and request context, independent of an external log service."""

import asyncio
import contextvars
import json
import logging
import math
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException

request_context = contextvars.ContextVar("harbor_request", default=None)


class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps(
            {
                "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                **getattr(record, "event_fields", {"event": record.getMessage()}),
            },
            ensure_ascii=False,
            allow_nan=False,
        )


def configure_logging():
    logger = logging.getLogger("model_harbor")
    if not any(getattr(handler, "harbor_console", False) for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.harbor_console = True
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def event(name, *, level=logging.INFO, **fields):
    context = request_context.get() or {}
    record = {
        "event": name,
        "request_id": context.get("request_id"),
        "service": context.get("service"),
        **fields,
    }
    logging.getLogger("model_harbor.observability").log(level, name, extra={"event_fields": record})


# Only explicit telemetry is accepted from upstream; never log arbitrary response bodies.
NUMBERS = {
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
    "answer_tokens",
    "max_tokens",
    "max_model_len",
    "inference_ms",
    "prepare_ms",
    "ttft_ms",
}
SAFE_ERROR_CODES = {
    "Invalid thinking response: missing_end_tag": "invalid_thinking_response",
    "Invalid thinking response: missing_final_answer": "invalid_thinking_response",
    "Incomplete model thinking response": "invalid_thinking_response",
    "Malformed model tool call": "malformed_tool_call",
    "Model engine timed out": "upstream_timeout",
    "Model engine stream timed out": "upstream_timeout",
    "Model engine unavailable": "upstream_unavailable",
    "Model engine stream unavailable": "upstream_unavailable",
    "Model engine stream ended before completion": "upstream_stream_truncated",
    "Model engine streaming failed": "upstream_stream_error",
    "Engine does not support the streaming protocol": "engine_error",
    "Engine stream and final result disagree": "engine_error",
    "Model output does not satisfy the requested JSON format": "engine_error",
    "Model did not produce the required tool call": "engine_error",
}
CODES = set(SAFE_ERROR_CODES.values()) | {"request_error"}
ALLOWED_DIAGNOSTIC_VALUES = {
    "finish_reason": {"stop", "length", "abort", "error", "unknown"},
    "reasoning_parse_status": {"parsed", "disabled", "missing_end_tag", "missing_final_answer"},
    "error_code": CODES,
}


def diagnostics(value):
    if not isinstance(value, dict):
        return {}
    result = {
        key: number
        for key, number in value.items()
        if key in NUMBERS
        and isinstance(number, (int, float))
        and not isinstance(number, bool)
        and 0 <= number <= 1e15
        and math.isfinite(number)
    }
    for key, allowed in ALLOWED_DIAGNOSTIC_VALUES.items():
        if isinstance(value.get(key), str) and value[key] in allowed:
            result[key] = value[key]
    if isinstance(value.get("output_limit_reached"), bool):
        result["output_limit_reached"] = value["output_limit_reached"]
    if isinstance(value.get("engine_request_id"), str) and re.fullmatch(
        r"[a-zA-Z0-9_-]{1,128}", value["engine_request_id"]
    ):
        result["engine_request_id"] = value["engine_request_id"]
    return result


class DiagnosticError(HTTPException):
    def __init__(self, status_code, detail, telemetry):
        super().__init__(status_code, detail)
        self.diagnostics = diagnostics(telemetry)


def error_fields(exc):
    telemetry = diagnostics(getattr(exc, "diagnostics", {}))
    detail = exc.detail if isinstance(exc, HTTPException) else None
    status = exc.status_code if isinstance(exc, HTTPException) else 500
    known_code = SAFE_ERROR_CODES.get(detail) if isinstance(detail, str) else None
    message = "Inference request failed"
    if known_code or (
        isinstance(detail, str)
        and re.fullmatch(r"Model engine returned HTTP [1-5][0-9]{2}", detail)
    ):
        message = detail
    return {
        "error_type": type(exc).__name__,
        "error_code": known_code or ("request_error" if status < 500 else "engine_error"),
        "error_message": message,
        "error_status": status,
        **telemetry,
        "cause_type": type(exc.__cause__).__name__ if exc.__cause__ else None,
    }


def mark_failed(exc):
    fields = error_fields(exc)
    context = request_context.get()
    if context is not None:
        context["outcome"] = "failed"
        context["error_code"] = fields["error_code"]
    return fields


def log_inference_failure(name, exc, **fields):
    context = request_context.get() or {}
    failure = {**context.get("telemetry", {}), **mark_failed(exc)}
    event(name, level=logging.ERROR, **fields, **failure)


def stack_frames(exc):
    # Frame locations help debugging without exposing exception bodies or source lines/prompts.
    frames = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        frames.extend(
            {
                "file": frame.filename,
                "line": frame.lineno,
                "function": frame.name,
                "exception_type": type(exc).__name__,
            }
            for frame in traceback.extract_tb(exc.__traceback__)
        )
        exc = exc.__cause__
    return frames


class RequestLoggingMiddleware:
    def __init__(self, app, service="gateway"):
        self.app, self.service = app, service

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = (
            dict(scope.get("headers", []))
            .get(b"x-request-id", b"")
            .decode("ascii", errors="ignore")
        )
        request_id = incoming if re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", incoming) else uuid4().hex
        context = {"request_id": request_id, "service": self.service, "outcome": "completed"}
        token = request_context.set(context)
        started, status, complete = time.perf_counter(), None, False
        path = scope.get("path", "")
        # Keep health probes from flooding console logs.
        inference = scope.get("method") == "POST" and not path.startswith("/admin/")

        async def observed_send(message):
            nonlocal status, complete
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() != b"x-request-id"
                ]
                message = {**message, "headers": [*headers, (b"x-request-id", request_id.encode())]}
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                complete = True

        try:
            if inference:
                event("http_request_started", method=scope["method"], path=path)
            await self.app(scope, receive, observed_send)
        except asyncio.CancelledError:
            context["outcome"] = "cancelled"
            raise
        except Exception as exc:
            failure = mark_failed(exc)
            if inference:
                event(
                    "http_request_failed",
                    level=logging.ERROR,
                    path=path,
                    **failure,
                    stack=stack_frames(exc),
                )
            raise
        finally:
            if inference:
                outcome = context["outcome"]
                if outcome == "completed" and (status is None or status >= 400):
                    outcome = "failed"
                elif outcome == "completed" and not complete:
                    outcome = "cancelled"
                event(
                    "http_request_finished",
                    level=logging.ERROR if outcome == "failed" else logging.INFO,
                    method=scope["method"],
                    path=path,
                    http_status=status,
                    model=context.get("model"),
                    stream=context.get("stream"),
                    outcome=outcome,
                    error_code=context.get("error_code"),
                    total_ms=round((time.perf_counter() - started) * 1000, 3),
                )
            request_context.reset(token)
