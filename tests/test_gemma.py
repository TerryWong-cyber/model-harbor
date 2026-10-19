import asyncio
import base64
import io
import json
import sys
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from model_harbor.app import create_app
from model_harbor.cli import build_parser
from model_harbor.config import ModelRoute, Settings
from model_harbor.runtime.config import EngineSpec
from model_harbor.runtime.gemma import (
    THOUGHT,
    GemmaIncrementalParser,
    parse_gemma_output,
    parse_tool_call,
)
from model_harbor.runtime.server import InternalRequest, VLLMRuntime, create_engine_app

CALL = 'call:lookup{q:<|"|>香港<|"|>,count:2,exact:true,missing:null}'
RAW = THOUGHT + "分析一下<channel|>查询：<|tool_call>" + CALL + "<tool_call|>"
EXPECTED_CALL = {
    "name": "lookup",
    "arguments": {"q": "香港", "count": 2, "exact": True, "missing": None},
}


def collected(events):
    return (
        "".join(value for kind, value in events if kind == "reasoning_content").strip(),
        "".join(value for kind, value in events if kind == "content").strip(),
        [value for kind, value in events if kind == "tool"],
    )


def test_gemma_protocol_is_consistent_at_every_chunk_boundary():
    expected = ("分析一下", "查询：", [EXPECTED_CALL])
    assert parse_gemma_output(RAW, thinking=True) == expected
    for boundary in range(len(RAW) + 1):
        parser = GemmaIncrementalParser(thinking=True)
        events = parser.feed(RAW[:boundary]) + parser.feed(RAW[boundary:])
        events += parser.feed("", final=True)
        assert collected(events) == expected
    parser = GemmaIncrementalParser(thinking=True)
    events = [event for char in RAW for event in parser.feed(char)]
    events += parser.feed("", final=True)
    assert collected(events) == expected


def test_gemma_prompt_can_already_open_thought_channel():
    raw = "分析<channel|>答案<turn|>"
    assert parse_gemma_output(raw, True, True) == ("分析", "答案", [])
    assert parse_gemma_output("直接回答", True) == ("", "直接回答", [])
    assert parse_gemma_output("答案<eos>") == ("", "答案", [])


def test_gemma_nested_arguments_and_protocol_tokens_inside_strings():
    raw = (
        '<|tool_call>call:f{nested:{<|"|>a:b<|"|>:[1,-2.5e2,false,null,'
        '{x:<|"|>a,} <tool_call|> <|channel>thought\n<|"|>}]},empty:{}}<tool_call|>'
        "<|tool_response>"
    )
    expected = {
        "name": "f",
        "arguments": {
            "nested": {
                "a:b": [1, -250.0, False, None, {"x": "a,} <tool_call|> <|channel>thought\n"}]
            },
            "empty": {},
        },
    }
    parser = GemmaIncrementalParser()
    events = [event for char in raw for event in parser.feed(char)]
    events += parser.feed("", final=True)
    assert collected(events) == ("", "", [expected])
    assert parse_gemma_output(raw) == ("", "", [expected])
    assert parse_tool_call('call:f{"q":"escaped \\"quote\\""}') == {
        "name": "f",
        "arguments": {"q": 'escaped "quote"'},
    }


@pytest.mark.parametrize(
    "raw",
    [
        THOUGHT + "unfinished",
        "<|tool_call>call:f{x:1}",
        "<|tool_call>call:f{x:1,x:2}<tool_call|>",
        "<|tool_call>call:f{x:[1,]}<tool_call|>",
        "<|tool_call>call:f{x:1e999}<tool_call|>",
        '"<tool_call|>"',
        "<|channel>unknown\ntext<channel|>",
        "<|tool_response>",
        "text<turn|>more",
    ],
)
def test_gemma_rejects_malformed_or_unclosed_protocol(raw):
    with pytest.raises(HTTPException):
        parse_gemma_output(raw, True)


@pytest.mark.parametrize("raw", ["<|tool_ca", "<|channel", "<|think|>", '<|"|>'])
def test_gemma_rejects_partial_or_unexpected_special_tokens(raw):
    parser = GemmaIncrementalParser()
    with pytest.raises(HTTPException):
        parser.feed(raw)
        parser.feed("", final=True)


def test_gemma_multiple_tools_are_withheld_until_complete():
    parser = GemmaIncrementalParser()
    assert parser.feed("<|tool_call>" + CALL) == []
    assert parser.feed("<tool_call|>") == [("tool", EXPECTED_CALL)]
    assert parser.feed("<|tool_call>call:other{}<tool_call|>") == [
        ("tool", {"name": "other", "arguments": {}})
    ]
    assert parser.feed("", final=True) == []


def test_model_family_uses_config_not_directory_name(tmp_path):
    spec = EngineSpec(name="alias", model_path=str(tmp_path))
    assert spec.resolve_model_family() == "qwen"
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
            }
        )
    )
    assert spec.resolve_model_family() == "gemma4"
    assert spec.model_copy(update={"model_family": "qwen"}).resolve_model_family() == "qwen"
    args = build_parser().parse_args(
        [
            "engine",
            "--model-path",
            str(tmp_path),
            "--model-family",
            "gemma4",
        ]
    )
    assert args.model_family == "gemma4"
    assert "model_family" not in spec.engine_args()


def test_gemma_template_sampling_and_final_packet(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            SamplingParams=lambda **kwargs: captured.update(sampling=kwargs),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(
            RequestOutputKind=SimpleNamespace(CUMULATIVE="cumulative"),
        ),
    )

    def template(**kwargs):
        captured["template"] = kwargs
        return "prompt" + THOUGHT

    runtime = VLLMRuntime(
        EngineSpec(
            name="gemma",
            model_path=str(tmp_path),
            model_family="gemma4",
        )
    )
    runtime.processor = SimpleNamespace(
        apply_chat_template=template,
        encode=lambda text, **kwargs: list(text),
    )
    request = InternalRequest(
        conversation=[{"role": "user", "content": "查询香港"}],
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        enable_thinking=True,
    )
    prompt, _ = runtime.prepare(request)
    assert prompt["prompt"].endswith(THOUGHT)
    assert captured["template"]["enable_thinking"] is True
    assert captured["template"]["tools"] == request.tools
    assert captured["sampling"]["skip_special_tokens"] is False
    assert "<|tool_response>" in captured["sampling"]["stop"]
    output = SimpleNamespace(
        prompt_token_ids=[1, 2],
        outputs=[
            SimpleNamespace(
                text=RAW.removeprefix(THOUGHT),
                token_ids=[3, 4, 5],
                finish_reason="stop",
            )
        ],
    )
    packet = runtime.packet(request, output, time.perf_counter(), reasoning_in_prompt=True)
    assert packet["reasoning_content"] == "分析一下"
    assert packet["parsed_text"] == "查询："
    assert packet["tool_calls"] == [EXPECTED_CALL]
    assert packet["total_tokens"] == 5

    class Engine:
        async def generate(self, **kwargs):
            yield output

        async def abort(self, request_id):
            captured["aborted"] = True

    runtime.engine = Engine()

    async def run():
        return [event async for event in runtime.events(request)]

    events = asyncio.run(run())
    assert all(event["model_family"] == "gemma4" for event in events)
    assert all(event["reasoning_in_prompt"] is True for event in events)
    assert events[-1]["result"]["tool_calls"] == [EXPECTED_CALL]
    assert captured["aborted"]


def test_gemma_image_and_tool_history_preparation(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: kw))
    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(
            RequestOutputKind=SimpleNamespace(CUMULATIVE="cumulative"),
        ),
    )
    output = io.BytesIO()
    Image.new("RGB", (28, 28)).save(output, "PNG")
    encoded = base64.b64encode(output.getvalue()).decode()
    history = [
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
        {"role": "tool", "tool_call_id": "call_old", "content": "found"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image", "image_base64": encoded},
            ],
        },
    ]
    runtime = VLLMRuntime(
        EngineSpec(
            name="gemma",
            model_path=str(tmp_path),
            model_family="gemma4",
        )
    )

    def template(**kwargs):
        captured.update(kwargs)
        return "image prompt"

    runtime.processor = SimpleNamespace(apply_chat_template=template)
    prompt, _ = runtime.prepare(InternalRequest(conversation=history))
    assert prompt["multi_modal_data"]["image"].size == (28, 28)
    assert captured["conversation"][0]["tool_calls"][0]["function"]["arguments"] == {"q": "x"}
    assert captured["conversation"][1]["tool_call_id"] == "call_old"
    assert captured["conversation"][2]["content"][1] == {"type": "image"}
    assert history[2]["content"][1]["image_base64"] == encoded


def test_gemma_internal_and_public_non_streaming_api(tmp_path):
    runtime = VLLMRuntime(
        EngineSpec(
            name="gemma",
            model_path=str(tmp_path),
            model_family="gemma4",
        )
    )
    runtime.processor = SimpleNamespace(encode=lambda text, **kwargs: list(text))
    output = SimpleNamespace(
        prompt_token_ids=[1, 2],
        outputs=[
            SimpleNamespace(
                text=RAW,
                token_ids=[3, 4, 5],
                finish_reason="stop",
            )
        ],
    )

    class Runtime:
        async def start(self):
            pass

        async def close(self):
            pass

        async def events(self, request):
            yield {"type": "done", "result": runtime.packet(request, output, time.perf_counter())}

    with TestClient(create_engine_app(runtime.spec, runtime=Runtime())) as internal:

        def upstream(request):
            response = internal.post(request.url.path, json=json.loads(request.content))
            return httpx.Response(response.status_code, json=response.json())

        settings = Settings(
            _env_file=None,
            models={"gemma": ModelRoute(url="http://engine")},
            default_model="gemma",
        )
        with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as public:
            response = public.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "lookup"}],
                    "enable_thinking": True,
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                },
            )
            assert response.status_code == 200, response.text
            choice = response.json()["choices"][0]
            assert choice["message"]["content"] == "查询："
            assert choice["message"]["reasoning_content"] == "分析一下"
            assert choice["finish_reason"] == "tool_calls"
            assert (
                json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"])
                == (EXPECTED_CALL["arguments"])
            )
