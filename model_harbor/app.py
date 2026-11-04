import asyncio
import hmac
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from .chat import complete
from .config import Settings
from .engine import EngineClient
from .images import load_image
from .observability import (
    RequestLoggingMiddleware,
    configure_logging,
    error_fields,
    event,
    mark_failed,
    request_context,
)
from .schemas import BatchRequest, ChatRequest, ResponsesRequest, TranslateRequest


class BodyLimitMiddleware:
    """Bound actual received bytes even when Content-Length is absent or incorrect."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        chunks, size = [], 0
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            size += len(event.get("body", b""))
            if size > self.limit:
                response = JSONResponse({"detail": "Request body too large"}, status_code=413)
                return await response(scope, receive, send)
            chunks.append(event.get("body", b""))
            if not event.get("more_body", False):
                break
        delivered = False

        async def bounded_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        await self.app(scope, bounded_receive, send)


def parse_metrics(text: str) -> dict:
    values = {"waiting": 0.0, "swapped": 0.0, "gpu_cache_usage": 0.0}
    names = {
        "vllm:num_requests_waiting": "waiting",
        "vllm:num_requests_swapped": "swapped",
        "vllm:gpu_cache_usage_perc": "gpu_cache_usage",
        "vllm:kv_cache_usage_perc": "gpu_cache_usage",
    }
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = names.get(parts[0].split("{")[0])
        if key and len(parts) > 1:
            try:
                value = float(parts[1])
            except ValueError:
                continue
            # Sum queue sizes across workers; use worst cache utilization.
            values[key] = (
                max(values[key], value) if key == "gpu_cache_usage" else values[key] + value
            )
    return values


def create_app(settings: Settings | None = None, *, transport=None) -> FastAPI:
    settings = settings or Settings()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            timeout=settings.timeout_seconds,
            transport=transport,
            trust_env=False,
            limits=httpx.Limits(max_connections=settings.max_concurrency + 8),
            follow_redirects=False,
        ) as client:
            app.state.engine = EngineClient(settings, client)
            if settings.management_enabled:
                from .manager import ModelManager

                app.state.manager = ModelManager(settings, client)
                app.state.manager.claim()
            try:
                yield
            finally:
                if settings.management_enabled:
                    await app.state.manager.close()

    app = FastAPI(title="Model Harbor", version="0.1.0", lifespan=lifespan)
    app.add_middleware(BodyLimitMiddleware, limit=settings.max_request_bytes)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID"],
        )

    async def authenticate(request: Request):
        if not settings.api_keys:
            return
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        valid = any(hmac.compare_digest(token.encode(), key.encode()) for key in settings.api_keys)
        if scheme.lower() != "bearer" or not valid:
            raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "Bearer"})

    app.add_middleware(RequestLoggingMiddleware, service="gateway")

    @app.exception_handler(HTTPException)
    async def inference_http_error(request: Request, exc):
        if request.method == "POST" and not request.url.path.startswith("/admin/"):
            mark_failed(exc)
            context = request_context.get() or {}
            event(
                "inference_http_error",
                level=logging.ERROR,
                path=request.url.path,
                **{**context.get("telemetry", {}), **error_fields(exc)},
            )
        return JSONResponse(
            {"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers
        )

    @app.get("/health/live", tags=["health"])
    async def live():
        return {"status": "ok", "service": "model-harbor"}

    api = APIRouter(dependencies=[Depends(authenticate)])

    from .pooling import add_pooling_routes

    add_pooling_routes(api)

    @api.get("/v1/models", tags=["models"])
    async def models(capability: Literal["chat", "embedding", "rerank"] | None = None):
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": route.owned_by,
                    "capability": route.capability,
                }
                for name, route in settings.models.items()
                if capability is None or route.capability == capability
            ],
        }

    @api.post("/v1/chat/completions", tags=["inference"])
    async def chat(body: ChatRequest, request: Request):
        if body.stream:
            from .streaming import chat_response

            return await chat_response(body, request.app.state.engine)
        return await complete(body, request.app.state.engine)

    @api.post("/v1/responses", tags=["inference"])
    async def responses(body: ResponsesRequest, request: Request):
        messages = []
        if body.instructions:
            messages.append({"role": "system", "content": body.instructions})
        if isinstance(body.input, str):
            messages.append({"role": "user", "content": body.input})
        else:
            for item in body.input:
                if item.get("type", "message") != "message":
                    raise HTTPException(400, "Only message input items are supported")
                content = item.get("content")
                if isinstance(content, list):
                    converted = []
                    for part in content:
                        if not isinstance(part, dict):
                            raise HTTPException(400, "Invalid Responses content item")
                        if part.get("type") == "input_text":
                            converted.append({"type": "text", "text": part.get("text")})
                        elif part.get("type") == "input_image":
                            converted.append(
                                {"type": "image_url", "image_url": {"url": part.get("image_url")}}
                            )
                        else:
                            raise HTTPException(400, "Unsupported Responses content type")
                    content = converted
                messages.append({"role": item.get("role", "user"), "content": content})
        # Construct inside a request handler: turn Pydantic errors into client errors explicitly.
        from pydantic import ValidationError

        try:
            chat_body = ChatRequest(
                model=body.model,
                messages=messages,
                max_tokens=body.max_output_tokens,
                temperature=body.temperature,
                top_p=body.top_p,
                stream=body.stream,
            )
        except ValidationError as exc:
            raise HTTPException(422, "Invalid Responses messages") from exc
        if body.stream:
            from .streaming import responses_response

            return await responses_response(chat_body, request.app.state.engine)
        result = await complete(chat_body, request.app.state.engine)
        text = result["choices"][0]["message"]["content"]
        incomplete = result["choices"][0]["finish_reason"] == "length"
        return {
            "id": f"resp_{uuid4().hex}",
            "object": "response",
            "created_at": result["created"],
            "status": "incomplete" if incomplete else "completed",
            "error": None,
            "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
            "model": result["model"],
            "store": False,
            "output": [
                {
                    "id": f"msg_{uuid4().hex}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": result["usage"]["prompt_tokens"],
                "output_tokens": result["usage"]["completion_tokens"],
                "total_tokens": result["usage"]["total_tokens"],
            },
        }

    async def run_many(engine, model, payloads, width):
        results = []
        for offset in range(0, len(payloads), width):
            # Wait for all started work before propagating errors; never leave orphan tasks.
            chunk = await asyncio.gather(
                *(engine.generate(model, payload) for payload in payloads[offset : offset + width]),
                return_exceptions=True,
            )
            for item in chunk:
                if isinstance(item, BaseException):
                    raise item
                results.append(item.get("raw_text", item.get("parsed_text", "")))
        return results

    def base_payload(body):
        return {
            "max_tokens": body.max_new_tokens,
            "top_p": body.top_p,
            "temperature": body.temperature,
            "do_sample": body.temperature > 0,
            "enable_thinking": False,
        }

    @api.post("/api/qwen_vl/generate_batch", tags=["legacy"])
    async def batch(body: BatchRequest, request: Request):
        started = time.perf_counter()
        engine = request.app.state.engine
        model = body.model or settings.default_model
        engine.route(model)
        sources = body.image_base64_list or [None]
        if len(sources) > settings.max_batch_items:
            raise HTTPException(413, "Too many batch images")
        payloads, pixels_total = [], 0
        for encoded in sources:
            conversation = []
            if body.system_prompt:
                conversation.append({"role": "system", "content": body.system_prompt})
            content = body.user_prompt
            if encoded is not None:
                encoded, pixels = await load_image(
                    "data:image/jpeg;base64," + encoded, settings, engine.client
                )
                pixels_total += pixels
                if pixels_total > settings.max_request_pixels:
                    raise HTTPException(413, "Images exceed request pixel limit")
                content = [
                    {"type": "image", "image_base64": encoded},
                    {"type": "text", "text": body.user_prompt},
                ]
            conversation.append({"role": "user", "content": content})
            payloads.append({**base_payload(body), "conversation": conversation})
        results = await run_many(engine, model, payloads, settings.max_concurrency)
        return {
            "status": "success",
            "error": None,
            "responses": results,
            "generation_time": time.perf_counter() - started,
        }

    @api.post("/api/inference/qwen_translate", tags=["legacy"])
    async def translate(body: TranslateRequest, request: Request):
        engine = request.app.state.engine
        model = body.model or settings.default_model
        engine.route(model)
        if len(body.texts_to_translate) > settings.max_batch_items:
            raise HTTPException(413, "Too many translation items")
        payloads = [
            {
                **base_payload(body),
                "top_k": body.top_k,
                "do_sample": body.do_sample,
                "repetition_penalty": body.repetition_penalty,
                "conversation": [{"role": "user", "content": body.translate_prompt + text}],
            }
            for text in body.texts_to_translate
        ]
        results = await run_many(
            engine, model, payloads, min(body.batch_size, settings.max_concurrency)
        )
        return {"status": "success", "error": None, "responses": results}

    @api.get("/api/qwen_vl/metrics", tags=["legacy"])
    async def metrics(request: Request, model: str | None = None):
        upstream = await request.app.state.engine.metrics(model or settings.default_model)
        return Response(content=upstream.content, media_type="text/plain")

    @api.get("/api/qwen_vl/health", tags=["legacy"])
    async def health(request: Request, model: str | None = None):
        upstream = await request.app.state.engine.metrics(model or settings.default_model)
        values = parse_metrics(upstream.text)
        overloaded = (
            values["waiting"] > 20 or values["swapped"] > 0 or values["gpu_cache_usage"] > 0.95
        )
        return JSONResponse(
            {"status": "overloaded" if overloaded else "healthy", **values},
            status_code=503 if overloaded else 200,
        )

    @api.get("/health/ready", tags=["health"])
    async def ready(request: Request):
        engine = request.app.state.engine
        # Probe each engine once, even when several aliases point to it.
        representatives = {route.url: name for name, route in settings.models.items()}
        results = await asyncio.gather(
            *(engine.metrics(name) for name in representatives.values()), return_exceptions=True
        )
        status_by_url = {
            url: not isinstance(result, BaseException)
            for url, result in zip(representatives, results)
        }
        statuses = {name: status_by_url[route.url] for name, route in settings.models.items()}
        healthy = bool(statuses) and all(statuses.values())
        return JSONResponse(
            {"status": "ready" if healthy else "degraded", "models": statuses},
            status_code=200 if healthy else 503,
        )

    async def admin_auth(request: Request):
        if not settings.management_enabled:
            raise HTTPException(404, "Model management is disabled")
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied.encode(), f"Bearer {settings.management_key}".encode()):
            raise HTTPException(401, "Invalid management key")

    from .runtime.config import EngineSpec

    admin = APIRouter(
        prefix="/admin/engines", tags=["management"], dependencies=[Depends(admin_auth)]
    )

    @admin.post("", status_code=202)
    async def start_engine(body: EngineSpec, request: Request):
        return await request.app.state.manager.start(body)

    @admin.get("")
    async def list_engines(request: Request):
        return {"data": [entry.public() for entry in request.app.state.manager.engines.values()]}

    @admin.get("/{engine_id}")
    async def engine_status(engine_id: str, request: Request):
        return request.app.state.manager.get(engine_id).public()

    @admin.get("/{engine_id}/logs")
    async def engine_logs(engine_id: str, request: Request):
        return Response(request.app.state.manager.logs(engine_id), media_type="text/plain")

    @admin.delete("/{engine_id}")
    async def stop_engine(engine_id: str, request: Request):
        return await request.app.state.manager.stop(engine_id)

    app.include_router(admin)
    app.include_router(api)
    return app
