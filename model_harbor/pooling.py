"""Public embedding and reranking request adapters."""

import time
from typing import Any, Literal

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from .observability import diagnostics
from .pooling_models import format_embedding_input, get_model_spec


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    input: Any
    model: str = "qwen3-embedding-0.6b"
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: int | None = Field(default=None, gt=0)
    input_type: Literal["raw", "query", "document"] = "raw"
    instruction: str | None = None
    title: str | None = None


class RerankRequest(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)
    model: str = "qwen3-reranker-8b"
    query: str = Field(min_length=1)
    documents: list[str | dict[str, Any]] = Field(
        min_length=1, validation_alias=AliasChoices("documents", "texts")
    )
    top_n: int | None = Field(default=None, gt=0)
    instruction: str | None = None


def resolve_route(engine, requested, capability):
    if requested in engine.settings.models:
        return requested, engine.route_for(requested, capability)
    canonical = requested
    if capability == "embedding":
        try:
            canonical = get_model_spec(requested).name
        except ValueError:
            pass
    elif requested.strip().lower() == "qwen/qwen3-reranker-8b":
        canonical = "qwen3-reranker-8b"
    return canonical, engine.route_for(canonical, capability)


async def forward(engine, route, path, payload, requested, *, include_timing=False):
    started = time.perf_counter()
    try:
        async with engine.slots:
            response = await engine.client.post(
                f"{route.url}{path}", json=payload, headers=engine.headers(route)
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Model engine timed out") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "Model engine unavailable") from exc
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
    if response.is_error and response.status_code not in {400, 413, 422, 429}:
        raise HTTPException(502, f"Model engine returned HTTP {response.status_code}")
    return JSONResponse(content, status_code=response.status_code)


def add_pooling_routes(api: APIRouter):
    @api.post("/v1/embeddings", tags=["inference"])
    async def embeddings(body: EmbeddingRequest, request: Request):
        engine = request.app.state.engine
        name, route = resolve_route(engine, body.model, "embedding")
        try:
            # The formatting family comes from the canonical upstream model.
            spec = get_model_spec(route.embedding_model or name)
            formatted = format_embedding_input(
                body.input, spec, body.input_type, body.instruction, body.title
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if (
            isinstance(body.input, list)
            and body.input
            and isinstance(body.input[0], (str, list))
            and len(body.input) > engine.settings.max_batch_items
        ):
            raise HTTPException(400, "Too many embedding inputs")
        payload = body.model_dump(exclude_none=True, exclude={"input_type", "instruction", "title"})
        payload.update(model=route.upstream_model or name, input=formatted)
        return await forward(engine, route, "/v1/embeddings", payload, body.model)

    @api.post("/rerank", tags=["inference"])
    @api.post("/v1/rerank", tags=["inference"])
    @api.post("/v2/rerank", tags=["inference"])
    async def rerank(body: RerankRequest, request: Request):
        engine = request.app.state.engine
        name, route = resolve_route(engine, body.model, "rerank")
        if len(body.documents) > engine.settings.max_batch_items:
            raise HTTPException(400, "Too many rerank documents")
        if body.top_n is not None and body.top_n > len(body.documents):
            raise HTTPException(400, "top_n must not exceed the number of documents")
        if any(isinstance(doc, str) and not doc for doc in body.documents):
            raise HTTPException(400, "documents must not contain empty strings")
        payload = body.model_dump(exclude_none=True)
        payload["model"] = route.upstream_model or name
        return await forward(engine, route, "/v1/rerank", payload, body.model)
