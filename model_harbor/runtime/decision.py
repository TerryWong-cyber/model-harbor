"""Single-GPU Transformers runtime for LiquidAI's System One API."""

import base64
import hmac
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response
from PIL import Image
from starlette.concurrency import run_in_threadpool

from ..config import Settings
from ..decision import DecisionRequest
from ..images import decode_image
from ..observability import (
    RequestLoggingMiddleware,
    configure_logging,
    error_fields,
    event,
    mark_failed,
    stack_frames,
)


class DecisionRuntime:
    def __init__(self, spec):
        self.spec = spec
        self.model = None
        # Keep the lock in the worker thread even if the HTTP caller disconnects.
        self.lock = threading.Lock()
        self.limits = Settings(_env_file=None)

    def start(self):
        import torch
        from packaging.version import Version
        from transformers import AutoModel, __version__

        if Version(__version__) < Version("5.19"):
            raise RuntimeError("LiquidAI d1-2B requires transformers>=5.19")
        if not torch.cuda.is_available():
            raise RuntimeError("Decision engine requires a CUDA-enabled PyTorch environment")
        dtype_name = {"auto": "bfloat16", "half": "float16", "float": "float32"}.get(
            self.spec.dtype, self.spec.dtype
        )
        if dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Selected GPU does not support BF16; select another dtype")
        self.model = (
            AutoModel.from_pretrained(
                self.spec.model_path,
                trust_remote_code=self.spec.trust_remote_code,
                local_files_only=True,
                dtype=getattr(torch, dtype_name),
            )
            .to("cuda")
            .eval()
        )
        if not callable(getattr(self.model, "system_one", None)):
            raise RuntimeError("Model does not implement LiquidAI system_one")

    def close(self):
        with self.lock:
            self.model = None

    def decide(self, body):
        import torch

        if len(body.images) > self.spec.max_images_per_prompt:
            raise HTTPException(400, "Too many images")
        media, pixels = [], 0
        for url in body.images:
            header, separator, encoded = url.partition(",")
            if (
                not separator
                or not header.startswith("data:image/")
                or not header.endswith(";base64")
            ):
                raise HTTPException(400, "Engine requires Base64 image data URLs")
            normalized, count = decode_image(encoded, self.limits)
            pixels += count
            if pixels > self.limits.max_request_pixels:
                raise HTTPException(413, "Images exceed request pixel limit")
            with Image.open(io.BytesIO(base64.b64decode(normalized))) as image:
                media.append(image.convert("RGB"))
        questions = {key: value.model_dump() for key, value in body.questions.items()}
        with self.lock, torch.inference_mode():
            started = time.monotonic()
            try:
                result = self.model.system_one(body.state, questions, media=media or None)
            except (ValueError, TypeError) as exc:
                event(
                    "decision_input_failed",
                    level=logging.ERROR,
                    **error_fields(exc),
                    stack_frames=stack_frames(exc),
                )
                raise HTTPException(400, "Invalid decision questions or input") from exc
            except Exception as exc:
                event(
                    "decision_failed",
                    level=logging.ERROR,
                    **error_fields(exc),
                    stack_frames=stack_frames(exc),
                )
                raise HTTPException(500, "Decision inference failed") from exc
            inference_ms = (time.monotonic() - started) * 1000
            event(
                "decision_completed",
                model=self.spec.name,
                inference_ms=inference_ms,
            )
        return {**result, "model": self.spec.name, "timing": {"inference_ms": inference_ms}}


def create_decision_app(spec, *, runtime=None, token=None, instance_id=None):
    configure_logging()
    runtime = runtime or DecisionRuntime(spec)
    token = token if token is not None else os.environ.get("HARBOR_ENGINE_TOKEN", "")
    instance_id = instance_id or os.environ.get("HARBOR_ENGINE_INSTANCE_ID", "standalone")

    @asynccontextmanager
    async def lifespan(app):
        try:
            await run_in_threadpool(runtime.start)
            yield
        finally:
            await run_in_threadpool(runtime.close)

    async def authenticate(request: Request):
        if token and not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()
        ):
            raise HTTPException(401, "Invalid engine token")

    from ..app import BodyLimitMiddleware

    app = FastAPI(
        title="Model Harbor Decision Engine",
        lifespan=lifespan,
        dependencies=[Depends(authenticate)],
    )
    app.add_middleware(BodyLimitMiddleware, limit=96 * 1024 * 1024)
    app.add_middleware(RequestLoggingMiddleware, service="decision-engine")

    @app.get("/internal/health")
    async def health():
        return {"status": "ready", "model": spec.name, "instance_id": instance_id}

    @app.get("/internal/metrics")
    async def metrics():
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.post("/v1/systemone")
    def decide(body: DecisionRequest):
        if body.model != spec.name:
            raise HTTPException(404, "Unknown decision model")
        try:
            return runtime.decide(body)
        except HTTPException as exc:
            mark_failed(exc)
            raise

    return app
