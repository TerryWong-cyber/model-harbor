import asyncio
import json

import httpx
from fastapi import HTTPException

from .config import Settings


class EngineClient:
    """Adapter for the existing Qwen /internal/generate protocol."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.slots = asyncio.Semaphore(settings.max_concurrency)

    def route(self, model: str):
        route = self.settings.models.get(model)
        if route is None:
            raise HTTPException(404, f"Unknown model: {model}")
        return route

    @staticmethod
    def headers(route):
        return {"Authorization": f"Bearer {route.api_key}"} if route.api_key else {}

    async def stream(self, model: str, payload: dict):
        route = self.route(model)
        async with self.slots:
            try:
                async with self.client.stream(
                    "POST",
                    f"{route.url}/internal/generate_stream",
                    json=payload,
                    headers=self.headers(route),
                ) as response:
                    if response.status_code != 200:
                        status = (
                            response.status_code
                            if response.status_code in {400, 413, 422, 429}
                            else 502
                        )
                        raise HTTPException(
                            status, f"Model engine returned HTTP {response.status_code}"
                        )
                    if "application/x-ndjson" not in response.headers.get("content-type", ""):
                        raise HTTPException(502, "Engine does not support the streaming protocol")
                    # Bound protocol records even if an upstream omits newlines.
                    buffer = b""
                    finished = False
                    async for chunk in response.aiter_bytes():
                        buffer += chunk
                        while b"\n" in buffer:
                            line, buffer = buffer.split(b"\n", 1)
                            if not line.strip():
                                continue
                            if len(line) > self.settings.max_request_bytes:
                                raise HTTPException(502, "Engine stream record too large")
                            try:
                                event = json.loads(line)
                            except ValueError as exc:
                                raise HTTPException(502, "Invalid engine stream JSON") from exc
                            if not isinstance(event, dict):
                                raise HTTPException(502, "Invalid engine stream event")
                            kind = event.get("type")
                            if kind == "error":
                                raise HTTPException(502, "Model engine streaming failed")
                            if kind == "delta" and isinstance(event.get("text"), str):
                                yield event
                            elif kind == "done" and isinstance(event.get("result"), dict):
                                finished = True
                                yield event
                                return
                            else:
                                raise HTTPException(502, "Invalid engine stream event")
                        if len(buffer) > self.settings.max_request_bytes:
                            raise HTTPException(502, "Engine stream record too large")
                    if not finished:
                        raise HTTPException(502, "Model engine stream ended before completion")
            except httpx.TimeoutException as exc:
                raise HTTPException(504, "Model engine stream timed out") from exc
            except httpx.RequestError as exc:
                raise HTTPException(502, "Model engine stream unavailable") from exc

    async def generate(self, model: str, payload: dict) -> dict:
        route = self.route(model)
        async with self.slots:
            try:
                response = await self.client.post(
                    f"{route.url}/internal/generate", json=payload, headers=self.headers(route)
                )
            except httpx.TimeoutException as exc:
                raise HTTPException(504, "Model engine timed out") from exc
            except httpx.RequestError as exc:
                raise HTTPException(502, "Model engine unavailable") from exc
        if response.is_error:
            # Do not expose upstream bodies: they may contain prompts or local paths.
            status = response.status_code if response.status_code in {400, 413, 422, 429} else 502
            raise HTTPException(status, f"Model engine returned HTTP {response.status_code}")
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
                f"{route.url}/internal/metrics",
                headers=self.headers(route),
                timeout=self.settings.health_timeout_seconds,
            )
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Model engine metrics unavailable") from exc
