import asyncio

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

    async def generate(self, model: str, payload: dict) -> dict:
        route = self.route(model)
        async with self.slots:
            try:
                response = await self.client.post(f"{route.url}/internal/generate", json=payload)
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
                f"{route.url}/internal/metrics", timeout=self.settings.health_timeout_seconds
            )
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Model engine metrics unavailable") from exc
