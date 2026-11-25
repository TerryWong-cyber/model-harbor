import asyncio
import json
import logging
import time
from contextlib import aclosing

import httpx
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from .config import Settings
from .observability import DiagnosticError, diagnostics, error_fields, event, request_context

PASSTHROUGH_ERRORS = {400, 413, 422, 429}


def decode_stream_event(line):
    try:
        item = json.loads(line)
    except ValueError as exc:
        raise HTTPException(502, "Invalid engine stream JSON") from exc
    if isinstance(item, dict):
        kind = item.get("type")
        if kind == "delta" and isinstance(item.get("text"), str):
            return item
        if kind == "done" and isinstance(item.get("result"), dict):
            return item
        if kind == "error":
            telemetry = diagnostics(item.get("diagnostics"))
            telemetry.setdefault("error_code", "upstream_stream_error")
            reason = telemetry.get("reasoning_parse_status")
            detail = (
                f"Invalid thinking response: {reason}"
                if reason in {"missing_end_tag", "missing_final_answer"}
                else "Model engine streaming failed"
            )
            raise DiagnosticError(502, detail, telemetry)
    raise HTTPException(502, "Invalid engine stream event")


class EngineClient:
    """Route gateway requests to model engines and enforce shared concurrency limits."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.slots = asyncio.Semaphore(settings.max_concurrency)

    def route(self, model: str):
        route = self.settings.models.get(model)
        if route is None:
            raise HTTPException(404, f"Unknown model: {model}")
        return route

    def route_for(self, model, capability):
        route = self.route(model)
        if route.capability != capability:
            raise HTTPException(400, f"Model does not support {capability}")
        return route

    @staticmethod
    def headers(route):
        headers = {"Authorization": f"Bearer {route.api_key}"} if route.api_key else {}
        context = request_context.get() or {}
        if context.get("request_id"):
            headers["X-Request-ID"] = context["request_id"]
        return headers

    def stream(self, model: str, payload: dict):
        return self.observe(model, payload, streaming=True)

    async def generate(self, model: str, payload: dict) -> dict:
        iterator = self.observe(model, payload, streaming=False)
        async with aclosing(iterator):
            return await anext(iterator)

    async def observe(self, model, payload, *, streaming):
        route = self.route_for(model, "chat")
        started = time.perf_counter()
        stats = {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "inference_ms": None,
            "queue_ms": None,
            "upstream_ttft_ms": None,
            "received_chars": 0,
            "received_chunks": 0,
        }
        base = {
            "model": model,
            "engine_url": route.url,
            "stream": streaming,
            "max_tokens": payload.get("max_tokens"),
            "enable_thinking": payload.get("enable_thinking", False),
        }
        context = request_context.get()
        if context is not None:
            context.update(model=model, stream=streaming)
        event("engine_request_started", **base)
        outcome = "cancelled"
        failure = {}

        def completed(result):
            nonlocal outcome
            stats.update(diagnostics(result))
            outcome = "completed"
            context = request_context.get()
            if context is not None:
                context["telemetry"] = diagnostics(stats)

        try:
            if streaming:
                iterator = self._stream(route, payload, stats=stats, started=started)
                async with aclosing(iterator):
                    async for item in iterator:
                        if item["type"] == "delta":
                            if stats["upstream_ttft_ms"] is None:
                                stats["upstream_ttft_ms"] = round(
                                    (time.perf_counter() - started) * 1000, 3
                                )
                            stats["received_chunks"] += 1
                            stats["received_chars"] += len(item["text"])
                        else:
                            completed(item["result"])
                        yield item
            else:
                result = await self._generate(route, payload, stats=stats, started=started)
                completed(result)
                yield result
        except Exception as exc:
            outcome = "failed"
            failure = error_fields(exc)
            raise
        finally:
            fields = {
                **base,
                **stats,
                **failure,
                "outcome": outcome,
                "upstream_ms": round((time.perf_counter() - started) * 1000, 3),
            }
            event(
                "engine_request_finished",
                level=logging.ERROR if outcome == "failed" else logging.INFO,
                usage_available=(
                    fields["prompt_tokens"] is not None and fields["completion_tokens"] is not None
                ),
                **fields,
            )

    async def _stream(self, route, payload: dict, *, stats, started):
        async with self.slots:
            stats["queue_ms"] = round((time.perf_counter() - started) * 1000, 3)
            try:
                async with self.client.stream(
                    "POST",
                    f"{route.url}/internal/generate_stream",
                    json=payload,
                    headers=self.headers(route),
                ) as response:
                    if response.status_code != 200:
                        raise HTTPException(
                            response.status_code
                            if response.status_code in PASSTHROUGH_ERRORS
                            else 502,
                            f"Model engine returned HTTP {response.status_code}",
                        )
                    if "application/x-ndjson" not in response.headers.get("content-type", ""):
                        raise HTTPException(502, "Engine does not support the streaming protocol")
                    # Bound protocol records even if an upstream omits newlines.
                    buffer = bytearray()
                    async for chunk in response.aiter_bytes():
                        start = 0
                        while (end := chunk.find(b"\n", start)) >= 0:
                            buffer.extend(chunk[start:end])
                            if buffer and not buffer.isspace():
                                if len(buffer) > self.settings.max_request_bytes:
                                    raise HTTPException(502, "Engine stream record too large")
                                item = decode_stream_event(buffer)
                                yield item
                                if item["type"] == "done":
                                    return
                            buffer.clear()
                            start = end + 1
                        buffer.extend(chunk[start:])
                        if len(buffer) > self.settings.max_request_bytes:
                            raise HTTPException(502, "Engine stream record too large")
                    raise HTTPException(502, "Model engine stream ended before completion")
            except httpx.TimeoutException as exc:
                raise HTTPException(504, "Model engine stream timed out") from exc
            except httpx.RequestError as exc:
                raise HTTPException(502, "Model engine stream unavailable") from exc

    async def _post(self, route, path, payload, *, stats=None, started=None):
        try:
            async with self.slots:
                if stats is not None:
                    stats["queue_ms"] = round((time.perf_counter() - started) * 1000, 3)
                return await self.client.post(
                    f"{route.url}{path}", json=payload, headers=self.headers(route)
                )
        except httpx.TimeoutException as exc:
            raise HTTPException(504, "Model engine timed out") from exc
        except httpx.RequestError as exc:
            raise HTTPException(502, "Model engine unavailable") from exc

    async def forward(self, route, path, payload, requested, *, include_timing=False):
        started = time.perf_counter()
        response = await self._post(route, path, payload)
        try:
            content = response.json()
        except ValueError as exc:
            raise HTTPException(502, "Invalid model engine response") from exc
        if response.is_success and isinstance(content, dict):
            content["model"] = requested
            if include_timing:
                content["timing"] = {
                    "inference_ms": diagnostics(content.get("timing")).get("inference_ms"),
                    "gateway_ms": (time.perf_counter() - started) * 1000,
                }
        if response.is_error and response.status_code not in PASSTHROUGH_ERRORS:
            raise HTTPException(502, f"Model engine returned HTTP {response.status_code}")
        return JSONResponse(content, status_code=response.status_code)

    async def _generate(self, route, payload: dict, *, stats, started) -> dict:
        response = await self._post(
            route, "/internal/generate", payload, stats=stats, started=started
        )
        if response.is_error:
            # Do not expose upstream bodies: they may contain prompts or local paths.
            telemetry = {}
            try:
                error = response.json()
                if isinstance(error, dict):
                    telemetry = diagnostics(error.get("diagnostics"))
            except ValueError:
                pass
            raise DiagnosticError(
                response.status_code if response.status_code in PASSTHROUGH_ERRORS else 502,
                f"Model engine returned HTTP {response.status_code}",
                telemetry,
            )
        try:
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError()
            if not isinstance(result.get("parsed_text", result.get("raw_text")), str):
                raise ValueError()
            return result
        except ValueError as exc:
            raise HTTPException(502, "Invalid model engine response") from exc

    async def metrics(self, model: str) -> httpx.Response:
        route = self.route(model)
        try:
            response = await self.client.get(
                f"{route.url}/"
                + ("internal/metrics" if route.capability in {"chat", "decision"} else "metrics"),
                headers=self.headers(route),
                timeout=self.settings.health_timeout_seconds,
            )
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Model engine metrics unavailable") from exc
