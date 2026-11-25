import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from model_harbor.cli import main
from model_harbor.runtime.config import EngineSpec
from model_harbor.runtime.server import InternalRequest, VLLMRuntime, create_engine_app


def spec(tmp_path, **kwargs):
    return EngineSpec(name="test", model_path=str(tmp_path), **kwargs)


def test_engine_spec_parameters_and_paths(tmp_path):
    config = spec(
        tmp_path,
        gpu_id="0,1",
        tensor_parallel_size=2,
        quantization="fp8",
        max_num_batched_tokens=8192,
    )
    assert config.resolve_path().model_path == str(tmp_path.resolve())
    args = config.engine_args()
    assert args["quantization"] == "fp8"
    assert args["tensor_parallel_size"] == 2
    assert args["max_num_batched_tokens"] == 8192
    with pytest.raises(ValueError):
        config.resolve_path([str(tmp_path / "other")])
    with pytest.raises(ValueError):
        spec(tmp_path / "missing").resolve_path()
    with pytest.raises(ValidationError):
        spec(tmp_path, tensor_parallel_size=2)
    with pytest.raises(ValidationError):
        spec(tmp_path, gpu_id="0; echo bad")


def test_runtime_cumulative_deltas_and_abort(tmp_path):
    class Engine:
        def __init__(self):
            self.aborted = []

        async def generate(self, **kwargs):
            for text in ("a", "ab", "abc"):
                yield SimpleNamespace(
                    prompt_token_ids=[1, 2],
                    outputs=[
                        SimpleNamespace(
                            text=text, token_ids=list(range(len(text))), finish_reason="stop"
                        )
                    ],
                )

        async def abort(self, request_id):
            self.aborted.append(request_id)

    runtime = VLLMRuntime(spec(tmp_path))
    runtime.engine = Engine()
    runtime.processor = SimpleNamespace(encode=lambda text, **kwargs: list(text))
    runtime.prepare = lambda request: ({"prompt": "hi"}, None)

    async def run():
        packets = [
            event
            async for event in runtime.events(
                InternalRequest(conversation=[{"role": "user", "content": "hi"}])
            )
        ]
        assert [p["text"] for p in packets if p["type"] == "delta"] == ["a", "b", "c"]
        assert packets[-1]["result"]["parsed_text"] == "abc"
        assert packets[-1]["result"]["completion_tokens"] == 3
        assert len(runtime.engine.aborted) == 1

    asyncio.run(run())


def test_cancelled_runtime_aborts_generation(tmp_path):
    class Engine:
        async def generate(self, **kwargs):
            yield SimpleNamespace(outputs=[SimpleNamespace(text="a")])
            await asyncio.Event().wait()

        async def abort(self, request_id):
            await asyncio.sleep(0)
            aborted.set()

    async def run():
        nonlocal aborted
        aborted = asyncio.Event()
        runtime = VLLMRuntime(spec(tmp_path))
        runtime.engine = Engine()
        runtime.prepare = lambda request: ({"prompt": "hi"}, None)
        events = runtime.events(InternalRequest(conversation=[{"role": "user", "content": "hi"}]))
        await anext(events)
        waiting = asyncio.create_task(anext(events))
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert aborted.is_set()

    aborted = None
    asyncio.run(run())


@pytest.mark.parametrize("family,images", [("qwen", 10), ("gemma4", 10), ("gemma4", 0)])
def test_runtime_imports_are_lazy_and_args_are_forwarded(tmp_path, monkeypatch, family, images):
    captured = {}

    class Processor:
        @staticmethod
        def from_pretrained(path, **kwargs):
            captured["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
            return SimpleNamespace(image_processor=object())

    class Engine:
        @staticmethod
        def from_engine_args(args):
            return SimpleNamespace(shutdown=lambda: captured.update(closed=True))

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoProcessor=Processor, AutoTokenizer=Processor),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            AsyncEngineArgs=lambda **kwargs: captured.update(kwargs), AsyncLLMEngine=Engine
        ),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    runtime = VLLMRuntime(
        spec(
            tmp_path,
            gpu_id="2",
            quantization="fp8",
            model_family=family,
            max_images_per_prompt=images,
        )
    )

    async def run():
        await runtime.start()
        await runtime.close()

    asyncio.run(run())
    assert captured["gpu"] == "2"
    assert captured["quantization"] == "fp8"
    assert captured["closed"]
    if family == "gemma4":
        assert captured["limit_mm_per_prompt"] == {"image": images, "video": 0, "audio": 0}
    else:
        assert captured["limit_mm_per_prompt"] == {"image": images}


def test_engine_http_protocol_and_auth(tmp_path):
    class Runtime:
        async def start(self):
            pass

        async def close(self):
            pass

        async def events(self, body):
            yield {"type": "delta", "text": "hello"}
            yield {"type": "done", "result": {"parsed_text": "hello"}}

    app = create_engine_app(
        spec(tmp_path), runtime=Runtime(), token="internal", instance_id="owned"
    )
    with TestClient(app) as client:
        assert client.get("/internal/health").status_code == 401
        client.headers["Authorization"] = "Bearer internal"
        assert client.get("/internal/health").json()["instance_id"] == "owned"
        payload = {"conversation": [{"role": "user", "content": "hi"}]}
        assert client.post("/internal/generate", json=payload).json()["parsed_text"] == "hello"
        lines = client.post("/internal/generate_stream", json=payload).text.splitlines()
        assert [json.loads(line)["type"] for line in lines] == ["delta", "done"]
        assert client.get("/internal/metrics").status_code == 200


def test_cli_no_gpu_needed_for_help_and_invalid_path(tmp_path):
    with pytest.raises(SystemExit) as exit:
        main(["engine", "--help"])
    assert exit.value.code == 0
    with pytest.raises(SystemExit) as exit:
        main(["engine", "--model-path", str(tmp_path / "missing")])
    assert exit.value.code == 2


@pytest.mark.parametrize("family, image_format", [("qwen", "JPEG"), ("gemma4", "PNG")])
def test_prompt_preparation_preserves_image_and_tool_history(
    tmp_path, monkeypatch, family, image_format
):
    import base64
    import io

    from PIL import Image

    captured = {}
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(SamplingParams=lambda **kwargs: captured.update(sampling=kwargs)),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(RequestOutputKind=SimpleNamespace(CUMULATIVE="cumulative")),
    )

    def template(**kwargs):
        captured["template"] = kwargs
        return "rendered prompt"

    output = io.BytesIO()
    Image.new("RGB", (28, 28)).save(output, image_format)
    encoded = base64.b64encode(output.getvalue()).decode()
    request = InternalRequest(
        conversation=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_old",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": {"q": "x"}},
                    }
                ],
            },
            {"role": "tool", "content": "found", "tool_call_id": "call_old"},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image_base64": encoded},
                    {"type": "text", "text": "describe"},
                ],
            },
        ],
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        do_sample=True,
    )
    runtime = VLLMRuntime(spec(tmp_path, model_family=family))
    runtime.processor = SimpleNamespace(apply_chat_template=template)
    prompt, _ = runtime.prepare(request)
    assert prompt["prompt"] == "rendered prompt"
    assert prompt["multi_modal_data"]["image"].size == (28, 28)
    assert captured["sampling"]["output_kind"] == "cumulative"
    assert captured["template"]["tools"] == request.tools
    history = captured["template"]["conversation"]
    assert history[0]["tool_calls"] == request.conversation[0]["tool_calls"]
    assert history[1]["tool_call_id"] == "call_old"
    assert history[2]["content"][0] == {"type": "image"}
    assert request.conversation[2]["content"][0]["image_base64"] == encoded
