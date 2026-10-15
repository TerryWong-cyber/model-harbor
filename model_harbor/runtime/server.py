import asyncio
import base64
import copy
import hmac
import inspect
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

import anyio
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .config import EngineSpec
from .parsing import parse_qwen_tool_calls, split_qwen_reasoning

logger = logging.getLogger(__name__)


class InternalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation: list[dict] = Field(min_length=1)
    tools: list[dict] | None = None
    max_tokens: int = Field(1024, ge=1)
    temperature: float = Field(1, ge=0, le=2)
    top_p: float = Field(0.95, gt=0, le=1)
    top_k: int = Field(64, ge=-1)
    do_sample: bool = False
    presence_penalty: float = Field(0, ge=-2, le=2)
    repetition_penalty: float = Field(1, gt=0)
    seed: int | None = None
    enable_thinking: bool = False


class VLLMRuntime:
    def __init__(self, spec: EngineSpec):
        self.spec = spec
        self.engine = None
        self.processor = None

    async def start(self):
        # These must be set before importing torch, transformers or vLLM.
        os.environ["CUDA_VISIBLE_DEVICES"] = self.spec.gpu_id
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        try:
            from transformers import AutoProcessor, AutoTokenizer
            from vllm import AsyncEngineArgs, AsyncLLMEngine
        except ImportError as exc:
            raise RuntimeError(
                "GPU dependencies are missing; install model-harbor[gpu] in a compatible Linux/CUDA environment"
            ) from exc

        if self.spec.processor_mode == "tokenizer":
            self.processor = AutoTokenizer.from_pretrained(
                self.spec.model_path, trust_remote_code=self.spec.trust_remote_code
            )
        else:
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.spec.model_path, trust_remote_code=self.spec.trust_remote_code
                )
            except (ValueError, OSError):
                if self.spec.processor_mode == "processor":
                    raise
                self.processor = AutoTokenizer.from_pretrained(
                    self.spec.model_path, trust_remote_code=self.spec.trust_remote_code
                )
        args = self.spec.engine_args()
        if not hasattr(self.processor, "image_processor"):
            args.pop("limit_mm_per_prompt", None)
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**args))

    async def close(self):
        if self.engine is not None:
            shutdown = getattr(self.engine, "shutdown", None) or getattr(
                self.engine, "shutdown_background_loop", None
            )
            if shutdown:
                result = shutdown()
                if inspect.isawaitable(result):
                    await result

    def prepare(self, request: InternalRequest):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        images = []
        conversation = copy.deepcopy(request.conversation)
        total_pixels = 0
        for msg in conversation:
            content = msg.get("content")
            if isinstance(content, str):
                continue
            if not isinstance(content, list):
                raise HTTPException(400, "Invalid internal message content")
            for item in content:
                if item.get("type") == "image":
                    encoded = item.pop("image_base64", None)
                    if not isinstance(encoded, str) or len(encoded) > 90 * 1024 * 1024:
                        raise HTTPException(413, "Invalid or oversized internal image")
                    try:
                        with Image.open(
                            io.BytesIO(base64.b64decode(encoded, validate=True))
                        ) as image:
                            total_pixels += image.width * image.height
                            if total_pixels > 64 * 1024 * 1024:
                                raise HTTPException(413, "Internal images exceed pixel limit")
                            images.append(image.convert("RGB"))
                    except (ValueError, OSError) as exc:
                        raise HTTPException(400, "Invalid internal image") from exc
        if len(images) > self.spec.max_images_per_prompt:
            raise HTTPException(400, "Too many images")
        kwargs = dict(
            conversation=conversation,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=request.enable_thinking,
        )
        if request.tools:
            kwargs["tools"] = request.tools
        text = self.processor.apply_chat_template(**kwargs)
        prompt = {"prompt": text}
        if images:
            prompt["multi_modal_data"] = {"image": images[0] if len(images) == 1 else images}
        sampling = SamplingParams(
            max_tokens=request.max_tokens,
            temperature=request.temperature if request.do_sample else 0,
            top_p=request.top_p if request.do_sample else 1,
            top_k=request.top_k if request.do_sample else -1,
            presence_penalty=request.presence_penalty,
            repetition_penalty=request.repetition_penalty,
            seed=request.seed,
            output_kind=RequestOutputKind.CUMULATIVE,
        )
        return prompt, sampling

    def packet(self, request, output, started):
        raw = output.outputs[0].text
        reasoning, final, status = split_qwen_reasoning(
            raw, enable_thinking=request.enable_thinking
        )
        if status in {"missing_end_tag", "missing_final_answer"}:
            raise HTTPException(502, f"Invalid thinking response: {status}")
        parsed, tools = parse_qwen_tool_calls(final)
        if "<tool_call>" in parsed or "</tool_call>" in parsed:
            raise HTTPException(502, "Malformed model tool call")
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        prompt_tokens = len(output.prompt_token_ids or [])
        completion_tokens = len(output.outputs[0].token_ids)
        return {
            "raw_text": raw,
            "parsed_text": parsed,
            "reasoning_content": reasoning,
            "reasoning_parse_status": status,
            "tool_calls": tools,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "reasoning_tokens": len(tokenizer.encode(reasoning, add_special_tokens=False)),
            "answer_tokens": len(tokenizer.encode(parsed, add_special_tokens=False)),
            "finish_reason": output.outputs[0].finish_reason or "stop",
            "inference_ms": (time.perf_counter() - started) * 1000,
        }

    async def events(self, request: InternalRequest):
        prompt, sampling = await asyncio.to_thread(self.prepare, request)
        request_id = uuid4().hex
        started, previous, final = time.perf_counter(), "", None
        try:
            async for output in self.engine.generate(
                prompt=prompt, sampling_params=sampling, request_id=request_id
            ):
                text = output.outputs[0].text
                if not text.startswith(previous):
                    raise HTTPException(502, "Engine output is not cumulative")
                delta, previous, final = text[len(previous) :], text, output
                if delta:
                    yield {"type": "delta", "text": delta}
            if final is None:
                raise HTTPException(502, "Engine produced no output")
            yield {"type": "done", "result": self.packet(request, final, started)}
        finally:
            # Also runs when the HTTP stream is cancelled by a disconnected caller.
            with anyio.CancelScope(shield=True):
                with suppress(Exception):
                    await self.engine.abort(request_id)


def create_engine_app(
    spec: EngineSpec, *, runtime=None, token: str | None = None, instance_id: str | None = None
):
    runtime = runtime or VLLMRuntime(spec)
    token = token if token is not None else os.environ.get("HARBOR_ENGINE_TOKEN", "")
    instance_id = instance_id or os.environ.get("HARBOR_ENGINE_INSTANCE_ID", "standalone")

    @asynccontextmanager
    async def lifespan(app):
        try:
            await runtime.start()
            yield
        finally:
            await runtime.close()

    async def authenticate(request: Request):
        if token and not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()
        ):
            raise HTTPException(401, "Invalid engine token")

    app = FastAPI(
        title="Model Harbor Engine", lifespan=lifespan, dependencies=[Depends(authenticate)]
    )
    # Import here to avoid a circular import when the gateway starts without GPU dependencies.
    from model_harbor.app import BodyLimitMiddleware

    app.add_middleware(BodyLimitMiddleware, limit=96 * 1024 * 1024)

    @app.get("/internal/health")
    async def health():
        return {"status": "ready", "model": spec.name, "instance_id": instance_id}

    @app.get("/internal/metrics")
    async def metrics():
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.post("/internal/generate")
    async def generate(body: InternalRequest):
        from contextlib import aclosing

        async with aclosing(runtime.events(body)) as events:
            async for event in events:
                if event["type"] == "done":
                    return event["result"]
        raise HTTPException(502, "Engine produced no final result")

    @app.post("/internal/generate_stream")
    async def stream(body: InternalRequest):
        async def content():
            from contextlib import aclosing

            try:
                async with aclosing(runtime.events(body)) as events:
                    async for event in events:
                        yield json.dumps(event, ensure_ascii=False) + "\n"
            except Exception:
                logger.exception("Engine generation failed")
                yield json.dumps({"type": "error", "message": "Engine generation failed"}) + "\n"

        return StreamingResponse(
            content(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
