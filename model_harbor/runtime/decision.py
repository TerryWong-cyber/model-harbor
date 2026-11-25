"""Single-GPU Transformers runtime for LiquidAI's System One API."""

import base64
import io
import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import HTTPException
from PIL import Image
from starlette.concurrency import run_in_threadpool

from ..config import Settings
from ..images import decode_image
from ..observability import (
    configure_logging,
    error_fields,
    event,
    mark_failed,
    stack_frames,
)
from ..schemas import DecisionRequest
from .http import create_internal_app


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

    @asynccontextmanager
    async def lifespan(app):
        try:
            await run_in_threadpool(runtime.start)
            yield
        finally:
            await run_in_threadpool(runtime.close)

    app = create_internal_app(
        spec,
        title="Model Harbor Decision Engine",
        service="decision-engine",
        lifespan=lifespan,
        token=token,
        instance_id=instance_id,
    )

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
