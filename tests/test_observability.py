import asyncio
import json
import logging
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from model_harbor.app import create_app
from model_harbor.config import ModelRoute, Settings
from model_harbor.observability import JsonFormatter, diagnostics, request_context
from model_harbor.runtime.config import EngineSpec
from model_harbor.runtime.server import InternalRequest, VLLMRuntime, create_engine_app


@pytest.fixture
def logs(caplog):
    logger = logging.getLogger("model_harbor")
    caplog.set_level(logging.INFO, logger="model_harbor")
    logger.addHandler(caplog.handler)
    try:
        yield lambda name: [
            record.event_fields
            for record in caplog.records
            if getattr(record, "event_fields", {}).get("event") == name
        ]
    finally:
        logger.removeHandler(caplog.handler)


def settings(**kwargs):
    return Settings(
        _env_file=None,
        models={"test": ModelRoute(url="http://engine")},
        default_model="test",
        **kwargs,
    )


def chat(client, **kwargs):
    return client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "private prompt"}], **kwargs},
        headers={"X-Request-ID": "diagnostic-123"},
    )


@pytest.mark.parametrize("stream", [False, True])
def test_success_logs_exact_usage_and_propagates_request_id(logs, stream):
    result = {
        "parsed_text": "hello",
        "raw_text": "hello",
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
        "inference_ms": 12.5,
        "finish_reason": "stop",
    }

    def upstream(request):
        assert request.headers["x-request-id"] == "diagnostic-123"
        if stream:
            return httpx.Response(
                200,
                text=json.dumps({"type": "delta", "text": "hello"})
                + "\n"
                + json.dumps({"type": "done", "result": result})
                + "\n",
                headers={"content-type": "application/x-ndjson"},
            )
        return httpx.Response(200, json=result)

    with TestClient(create_app(settings(), transport=httpx.MockTransport(upstream))) as client:
        response = chat(client, stream=stream)
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "diagnostic-123"
    record = logs("engine_request_finished")[-1]
    assert record["outcome"] == "completed"
    assert record["prompt_tokens"] == 3 and record["completion_tokens"] == 2
    assert record["total_tokens"] == 5 and record["usage_available"] is True
    assert record["inference_ms"] == 12.5
    assert record["upstream_ms"] >= record["queue_ms"] >= 0
    assert logs("http_request_finished")[-1]["outcome"] == "completed"
    assert "private prompt" not in json.dumps(record)


def test_old_engine_failure_is_logged_without_inventing_tokens(logs):
    def upstream(request):
        return httpx.Response(
            200,
            text='{"type":"delta","text":"private output"}\n'
            '{"type":"error","message":"private upstream error"}\n',
            headers={"content-type": "application/x-ndjson"},
        )

    with TestClient(create_app(settings(), transport=httpx.MockTransport(upstream))) as client:
        response = chat(client, stream=True)
    assert response.status_code == 200
    assert "stream_error" in response.text
    assert '"request_id": "diagnostic-123"' in response.text
    record = logs("engine_request_finished")[-1]
    assert record["outcome"] == "failed"
    assert record["usage_available"] is False
    assert record["prompt_tokens"] is None and record["completion_tokens"] is None
    assert record["received_chars"] == len("private output")
    assert logs("stream_failed")[-1]["request_id"] == "diagnostic-123"
    finished = logs("http_request_finished")[-1]
    assert finished["http_status"] == 200 and finished["outcome"] == "failed"
    assert "private upstream error" not in json.dumps(record)


@pytest.mark.parametrize("finish,max_tokens,limit", [("length", 8, True), ("stop", 32, False)])
def test_thinking_failure_keeps_real_token_counts_across_both_services(
    tmp_path, logs, finish, max_tokens, limit
):
    runtime = VLLMRuntime(EngineSpec(name="test", model_path=str(tmp_path)))
    runtime.prepare = lambda body: ({"prompt": "hidden template"}, None)

    class Engine:
        async def generate(self, **kwargs):
            yield SimpleNamespace(
                prompt_token_ids=[1, 2, 3],
                outputs=[
                    SimpleNamespace(
                        text="<think>private reasoning",
                        token_ids=list(range(8)),
                        finish_reason=finish,
                    )
                ],
            )

        async def abort(self, request_id):
            pass

    runtime.engine = Engine()
    runtime.processor = SimpleNamespace(encode=lambda text, **kwargs: list(text))
    engine_app = create_engine_app(runtime.spec, runtime=runtime, token="")

    async def upstream(request):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=engine_app), base_url="http://engine"
        ) as internal:
            return await internal.post(
                request.url.path, content=request.content, headers=dict(request.headers)
            )

    with TestClient(create_app(settings(), transport=httpx.MockTransport(upstream))) as client:
        response = chat(client, stream=True, enable_thinking=True, max_tokens=max_tokens)
    assert "missing_end_tag" in response.text
    for name in (
        "runtime_request_failed",
        "runtime_stream_failed",
        "engine_request_finished",
        "stream_failed",
    ):
        record = logs(name)[-1]
        assert record["request_id"] == "diagnostic-123"
        assert record["prompt_tokens"] == 3
        assert record["completion_tokens"] == 8
        assert record["total_tokens"] == 11
        assert record["finish_reason"] == finish
        assert record["output_limit_reached"] == limit
        assert record["max_tokens"] == max_tokens
        assert record["inference_ms"] >= 0
        assert "private reasoning" not in json.dumps(record)
    summaries = logs("http_request_finished")
    assert {record["service"] for record in summaries} == {"gateway", "engine"}
    assert all(record["outcome"] == "failed" for record in summaries)


def test_non_stream_thinking_failure_retains_statistics(tmp_path, logs):
    runtime = VLLMRuntime(EngineSpec(name="test", model_path=str(tmp_path)))
    request = InternalRequest(
        conversation=[{"role": "user", "content": "hi"}], enable_thinking=True
    )
    output = SimpleNamespace(
        prompt_token_ids=[1],
        outputs=[SimpleNamespace(text="unclosed", token_ids=[2, 3], finish_reason="length")],
    )
    with pytest.raises(Exception) as caught:
        runtime.packet(request, output, time.perf_counter())
    exc = caught.value
    assert exc.diagnostics["completion_tokens"] == 2
    assert exc.diagnostics["reasoning_parse_status"] == "missing_end_tag"

    def upstream(request):
        return httpx.Response(502, json={"detail": exc.detail, "diagnostics": exc.diagnostics})

    with TestClient(create_app(settings(), transport=httpx.MockTransport(upstream))) as client:
        assert chat(client).status_code == 502
    assert logs("engine_request_finished")[-1]["completion_tokens"] == 2


def test_request_context_is_isolated_for_concurrent_streams(logs):
    async def upstream(request):
        await asyncio.sleep(0.01)
        return httpx.Response(
            200,
            text='{"type":"delta","text":"a"}\n'
            '{"type":"done","result":{"parsed_text":"a","prompt_tokens":1,"completion_tokens":1}}\n',
            headers={"content-type": "application/x-ndjson"},
        )

    async def run():
        app = create_app(settings(), transport=httpx.MockTransport(upstream))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                await asyncio.gather(
                    *(
                        client.post(
                            "/v1/responses",
                            json={"input": "hi", "stream": True},
                            headers={"X-Request-ID": f"parallel-{index}"},
                        )
                        for index in range(3)
                    )
                )
        assert request_context.get() is None

    asyncio.run(run())
    records = logs("engine_request_finished")
    assert {record["request_id"] for record in records} == {
        "parallel-0",
        "parallel-1",
        "parallel-2",
    }
    assert all(record["outcome"] == "completed" for record in records)


def test_console_format_is_single_json_line_and_filters_payloads():
    formatter = JsonFormatter()
    record = logging.LogRecord("model_harbor", logging.INFO, "file", 1, "name", (), None)
    record.event_fields = {"event": "example", "request_id": "safe-id", "completion_tokens": 42}
    formatted = formatter.format(record)
    assert "\n" not in formatted
    assert json.loads(formatted)["completion_tokens"] == 42
    assert (
        diagnostics(
            {
                "prompt": "secret",
                "api_key": "secret",
                "finish_reason": ["bad"],
                "completion_tokens": 10**300,
                "inference_ms": float("nan"),
            }
        )
        == {}
    )
