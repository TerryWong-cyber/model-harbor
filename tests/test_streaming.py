import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from model_harbor.app import create_app
from model_harbor.config import ModelRoute, Settings
from model_harbor.engine import EngineClient
from model_harbor.runtime.gemma import parse_gemma_output
from model_harbor.runtime.parsing import parse_qwen_tool_calls, split_qwen_reasoning
from model_harbor.schemas import ChatRequest
from model_harbor.streaming import IncrementalParser, chat_response


def result_for(raw, thinking=False):
    reasoning, answer, _ = split_qwen_reasoning(raw, enable_thinking=thinking)
    text, calls = parse_qwen_tool_calls(answer)
    return {
        "raw_text": raw,
        "parsed_text": text,
        "reasoning_content": reasoning,
        "tool_calls": calls,
        "prompt_tokens": 3,
        "completion_tokens": len(raw),
        "finish_reason": "stop",
    }


@pytest.fixture
def streaming_gateway():
    state = {"raw": "你好 hello", "thinking": False, "status": 200}
    calls = []

    async def upstream(request):
        calls.append(request)
        raw = state["raw"]
        metadata = state.get("metadata", {})
        events = [{"type": "delta", "text": char, **metadata} for char in raw]
        if state.get("error"):
            events.append({"type": "error", "message": "private internal error"})
        elif not state.get("truncated"):
            if metadata.get("model_family") == "gemma4":
                reasoning, text, parsed_calls = parse_gemma_output(
                    raw, state["thinking"], metadata.get("reasoning_in_prompt", False)
                )
                result = {
                    "parsed_text": text,
                    "reasoning_content": reasoning,
                    "tool_calls": parsed_calls,
                    "prompt_tokens": 3,
                    "completion_tokens": len(raw),
                    "finish_reason": "stop",
                }
            else:
                result = result_for(raw, state["thinking"])
            result.update(state.get("result_update", {}))
            events.append({"type": "done", "result": result, **metadata})
        content = "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events).encode()

        class Fragmented(httpx.AsyncByteStream):
            async def __aiter__(self):
                for offset in range(0, len(content), 7):
                    yield content[offset : offset + 7]

        return httpx.Response(
            state["status"], stream=Fragmented(), headers={"content-type": "application/x-ndjson"}
        )

    settings = Settings(
        _env_file=None, models={"test": ModelRoute(url="http://engine")}, default_model="test"
    )
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        yield client, state, calls


def events(response):
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def chat(client, **kwargs):
    return client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "stream": True, **kwargs},
    )


def test_chat_stream_unicode_usage_and_finish(streaming_gateway):
    client, state, calls = streaming_gateway
    response = chat(client, stream_options={"include_usage": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    packets = events(response)
    text = "".join(
        choice["delta"].get("content", "") for packet in packets for choice in packet["choices"]
    )
    assert text == state["raw"]
    assert len({packet["id"] for packet in packets}) == 1
    assert packets[-2]["choices"][0]["finish_reason"] == "stop"
    assert packets[-1]["usage"]["prompt_tokens"] == 3
    assert packets[-1]["choices"] == []
    assert response.text.endswith("data: [DONE]\n\n")
    assert calls[0].url.path == "/internal/generate_stream"


def test_reasoning_and_split_tags(streaming_gateway):
    client, state, _ = streaming_gateway
    state.update(raw="<think>分析一下</think>答案", thinking=True)
    response = chat(client, enable_thinking=True)
    deltas = [p["choices"][0]["delta"] for p in events(response)]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "分析一下"
    assert "".join(d.get("content", "") for d in deltas) == "答案"
    assert "<think>" not in response.text


@pytest.mark.parametrize(
    "raw",
    [
        '<tool_call>{"name":"lookup","arguments":{"q":"x"}}</tool_call>',
        "<tool_call><function=lookup><parameter=q>x</parameter></function></tool_call>",
    ],
)
def test_tool_stream_withheld_until_valid_block(streaming_gateway, raw):
    client, state, _ = streaming_gateway
    state["raw"] = raw
    tool = {"type": "function", "function": {"name": "lookup"}}
    response = chat(client, tools=[tool])
    packets = events(response)
    deltas = [p["choices"][0]["delta"] for p in packets]
    call = next(d["tool_calls"][0] for d in deltas if "tool_calls" in d)
    assert json.loads(call["function"]["arguments"]) == {"q": "x"}
    assert call["index"] == 0
    assert packets[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert not any(d.get("content") for d in deltas)
    assert "<tool_call>" not in response.text


def test_structured_output_buffered_and_validated(streaming_gateway):
    client, state, _ = streaming_gateway
    state["raw"] = '{"answer":42}'
    response = chat(client, response_format={"type": "json_object"})
    content = [p["choices"][0]["delta"].get("content") for p in events(response)]
    assert [text for text in content if text] == ['{"answer": 42}']
    state["raw"] = "invalid json"
    packets = events(chat(client, response_format={"type": "json_object"}))
    assert packets[-1]["error"]["code"] == "stream_error"
    assert "invalid json" not in json.dumps(packets)


@pytest.mark.parametrize("option", ["error", "truncated"])
def test_stream_failure_has_no_success_finish(streaming_gateway, option):
    client, state, _ = streaming_gateway
    state[option] = True
    response = chat(client)
    packets = events(response)
    assert packets[-1]["error"]["code"] == "stream_error"
    assert "private internal error" not in response.text
    assert not any(choice["finish_reason"] for p in packets for choice in p.get("choices", []))


def test_early_engine_http_error(streaming_gateway):
    client, state, _ = streaming_gateway
    state["status"] = 429
    assert chat(client).status_code == 429


def test_responses_stream_event_sequence(streaming_gateway):
    client, state, _ = streaming_gateway
    response = client.post("/v1/responses", json={"input": "hi", "stream": True})
    packets = events(response)
    types = [packet["type"] for packet in packets]
    assert types[:4] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
    ]
    assert types[-4:] == [
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert [p["sequence_number"] for p in packets] == list(range(len(packets)))
    assert (
        "".join(p["delta"] for p in packets if p["type"] == "response.output_text.delta")
        == state["raw"]
    )
    assert packets[-1]["response"]["output"][0]["content"][0]["text"] == state["raw"]
    assert packets[-1]["response"]["usage"]["input_tokens"] == 3


def test_responses_failure_and_incomplete(streaming_gateway):
    client, state, _ = streaming_gateway
    state["error"] = True
    response = client.post("/v1/responses", json={"input": "hi", "stream": True})
    assert events(response)[-1]["type"] == "response.failed"
    state.update(error=False, result_update={"finish_reason": "length"})
    response = client.post("/v1/responses", json={"input": "hi", "stream": True})
    assert events(response)[-1]["type"] == "response.incomplete"


def test_parser_requires_closed_thinking_and_tools():
    from fastapi import HTTPException

    parser = IncrementalParser(True)
    parser.feed("not finished")
    with pytest.raises(HTTPException):
        parser.feed("", final=True)
    parser = IncrementalParser()
    parser.feed("<tool_call>unfinished")
    with pytest.raises(HTTPException):
        parser.feed("", final=True)


def test_stream_is_incremental_and_close_releases_slot():
    async def run():
        closed = asyncio.Event()
        unblock = asyncio.Event()

        class Slow(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'{"type":"delta","text":"first"}\n'
                await unblock.wait()
                yield b'{"type":"delta","text":"second"}\n'

            async def aclose(self):
                closed.set()

        async def upstream(request):
            return httpx.Response(
                200, stream=Slow(), headers={"content-type": "application/x-ndjson"}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            engine = EngineClient(Settings(_env_file=None, max_concurrency=1), client)
            response = await asyncio.wait_for(
                chat_response(
                    ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=True), engine
                ),
                1,
            )
            assert engine.slots.locked()
            iterator = response.body_iterator
            assert '"role": "assistant"' in await anext(iterator)
            assert '"content": "first"' in await asyncio.wait_for(anext(iterator), 1)
            # Second token has not been produced: proves no full-response buffering.
            assert not unblock.is_set()
            await iterator.aclose()
            assert closed.is_set()
            assert not engine.slots.locked()

    asyncio.run(run())


@pytest.mark.parametrize("reasoning_in_prompt", [False, True])
def test_gemma_chat_stream_reasoning_and_tools(streaming_gateway, reasoning_in_prompt):
    client, state, _ = streaming_gateway
    state.update(
        raw=("" if reasoning_in_prompt else "<|channel>thought\n")
        + '分析<channel|>查询：<|tool_call>call:lookup{q:<|"|>香港<|"|>,n:2}<tool_call|>',
        thinking=True,
        metadata={"model_family": "gemma4", "reasoning_in_prompt": reasoning_in_prompt},
    )
    tool = {"type": "function", "function": {"name": "lookup"}}
    response = chat(client, enable_thinking=True, tools=[tool])
    packets = events(response)
    deltas = [packet["choices"][0]["delta"] for packet in packets]
    assert "".join(delta.get("reasoning_content", "") for delta in deltas) == "分析"
    assert "".join(delta.get("content", "") for delta in deltas) == "查询："
    call = next(delta["tool_calls"][0] for delta in deltas if "tool_calls" in delta)
    assert json.loads(call["function"]["arguments"]) == {"q": "香港", "n": 2}
    assert packets[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert "<|" not in response.text


def test_gemma_responses_stream_and_literal_qwen_markup(streaming_gateway):
    client, state, _ = streaming_gateway
    state.update(raw="Gemma 正文 <think> literal<turn|>", metadata={"model_family": "gemma4"})
    response = client.post("/v1/responses", json={"input": "hi", "stream": True})
    packets = events(response)
    assert packets[-1]["type"] == "response.completed"
    assert packets[-1]["response"]["output"][0]["content"][0]["text"] == (
        "Gemma 正文 <think> literal"
    )


def test_gemma_stream_final_result_mismatch_is_rejected(streaming_gateway):
    client, state, _ = streaming_gateway
    state.update(
        raw="答案",
        metadata={"model_family": "gemma4"},
        result_update={"parsed_text": "different"},
    )
    packets = events(chat(client))
    assert packets[-1]["error"]["code"] == "stream_error"
