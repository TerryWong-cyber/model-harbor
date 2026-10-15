import asyncio
import base64
import io
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from model_harbor.app import create_app, parse_metrics
from model_harbor.config import ModelRoute, Settings


@pytest.fixture
def gateway():
    calls = []
    state = {
        "result": {
            "parsed_text": "hello",
            "raw_text": "hello",
            "prompt_tokens": 4,
            "completion_tokens": 2,
        },
        "status": 200,
    }

    async def upstream(request):
        if request.url.path == "/internal/metrics":
            return httpx.Response(state.get("metrics_status", 200), text=state.get("metrics", ""))
        calls.append((str(request.url), json.loads(request.content)))
        if state.get("timeout"):
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(state["status"], json=state["result"])

    settings = Settings(
        _env_file=None,
        models={
            "test": ModelRoute(url="http://engine:8000"),
            "alias": ModelRoute(url="http://engine:8000"),
        },
        default_model="test",
        api_keys=["secret"],
        max_request_pixels=1000,
        max_image_pixels=800,
        max_image_bytes=2048,
        max_batch_items=3,
    )
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        client.headers["Authorization"] = "Bearer secret"
        yield client, calls, state


def chat(client, **kwargs):
    return client.post(
        "/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], **kwargs}
    )


def image(width=10, height=10):
    output = io.BytesIO()
    Image.new("RGB", (width, height), "red").save(output, "PNG")
    return base64.b64encode(output.getvalue()).decode()


def test_auth_models_and_liveness(gateway):
    client, _, _ = gateway
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == ["test", "alias"]
    del client.headers["Authorization"]
    assert client.get("/v1/models").status_code == 401
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 401


def test_routing_usage_and_unique_ids(gateway):
    client, calls, _ = gateway
    first = chat(client, model="alias")
    assert first.status_code == 200
    assert first.json()["model"] == "alias"
    assert first.json()["usage"]["total_tokens"] == 6
    assert first.json()["id"] != chat(client).json()["id"]
    assert calls[0][0] == "http://engine:8000/internal/generate"
    count = len(calls)
    assert chat(client, model="missing").status_code == 404
    assert len(calls) == count


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {"messages": []},
        {"messages": "bad"},
        {"messages": [{"role": "unknown", "content": "hi"}]},
        {"messages": [{"role": "user", "content": [{"type": "input_text", "text": "x"}]}]},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": -1},
        {"messages": [{"role": "user", "content": "hi"}], "unsupported": 1},
    ],
)
def test_invalid_requests(gateway, body):
    client, calls, _ = gateway
    assert client.post("/v1/chat/completions", json=body).status_code == 422
    assert not calls


def test_stream_rejects_old_non_streaming_engine(gateway):
    assert chat(gateway[0], stream=True).status_code == 502


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"enable_thinking": True}, True),
        ({"chat_template_kwargs": {"enable_thinking": True}}, True),
        ({"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}, True),
        ({"enable_thinking": False, "extra_body": {"enable_thinking": True}}, False),
    ],
)
def test_thinking_precedence(gateway, kwargs, expected):
    client, calls, state = gateway
    state["result"]["reasoning_content"] = "reasoning"
    response = chat(client, **kwargs)
    assert response.status_code == 200
    assert calls[-1][1]["enable_thinking"] is expected
    assert ("reasoning_content" in response.json()["choices"][0]["message"]) == expected


TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}


def test_tool_history_and_response(gateway):
    client, calls, state = gateway
    state["result"].update(parsed_text="", tool_calls=[{"name": "lookup", "arguments": {"q": "x"}}])
    response = client.post(
        "/v1/chat/completions",
        json={
            "tools": [TOOL],
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "old",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"q":"before"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "old", "content": "result"},
            ],
        },
    )
    assert response.status_code == 200
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"q": "x"}
    conversation = calls[-1][1]["conversation"]
    assert conversation[0]["tool_calls"][0]["function"]["arguments"] == {"q": "before"}
    assert conversation[1]["tool_call_id"] == "old"


def test_required_and_unavailable_tools(gateway):
    client, _, state = gateway
    assert chat(client, tools=[TOOL], tool_choice="required").status_code == 502
    state["result"]["tool_calls"] = [{"name": "unknown", "arguments": {}}]
    assert chat(client, tools=[TOOL]).status_code == 502
    assert chat(client, tools=[TOOL], tool_choice="none").status_code == 502


def test_structured_output_validated(gateway):
    client, _, state = gateway
    fmt = {
        "type": "json_schema",
        "json_schema": {
            "name": "test",
            "schema": {
                "type": "object",
                "required": ["answer"],
                "properties": {"answer": {"type": "integer"}},
            },
        },
    }
    state["result"]["parsed_text"] = '```json\n{"answer": 42}\n```'
    assert json.loads(
        chat(client, response_format=fmt).json()["choices"][0]["message"]["content"]
    ) == {"answer": 42}
    state["result"]["parsed_text"] = '{"answer": "wrong type"}'
    assert chat(client, response_format=fmt).status_code == 502
    state["result"]["parsed_text"] = "no JSON"
    assert chat(client, response_format={"type": "json_object"}).status_code == 502


def test_images_padding_and_limits(gateway):
    client, calls, _ = gateway
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + image()}}]
    assert chat(client, messages=[{"role": "user", "content": content}]).status_code == 200
    encoded = calls[-1][1]["conversation"][0]["content"][0]["image_base64"]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
        assert decoded.size == (28, 28)
    content[0]["image_url"]["url"] = "data:image/png;base64," + image(30, 30)
    assert chat(client, messages=[{"role": "user", "content": content}]).status_code == 413
    content[0]["image_url"]["url"] = "http://127.0.0.1/private"
    assert chat(client, messages=[{"role": "user", "content": content}]).status_code == 400
    content[0]["image_url"]["url"] = "data:image/png;base64,broken"
    assert chat(client, messages=[{"role": "user", "content": content}]).status_code == 400


def test_image_count_before_decode_and_total_pixels(gateway):
    client, _, _ = gateway
    item = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image(20, 20)}}
    assert chat(client, messages=[{"role": "user", "content": [item] * 11}]).status_code == 400
    assert chat(client, messages=[{"role": "user", "content": [item] * 3}]).status_code == 413


@pytest.mark.parametrize("status,expected", [(500, 502), (429, 429), (413, 413)])
def test_engine_errors(gateway, status, expected):
    client, _, state = gateway
    state["status"] = status
    state["result"] = {"detail": "private prompt"}
    response = chat(client)
    assert response.status_code == expected
    assert "private prompt" not in response.text


def test_timeout_and_bad_engine_response(gateway):
    client, _, state = gateway
    state["timeout"] = True
    assert chat(client).status_code == 504
    state["timeout"] = False
    state["result"] = []
    assert chat(client).status_code == 502


def test_batch_and_translation_failure_not_hidden(gateway):
    client, calls, state = gateway
    response = client.post("/api/qwen_vl/generate_batch", json={"user_prompt": "describe"})
    assert response.status_code == 200
    assert response.json()["responses"] == ["hello"]
    assert (
        client.post(
            "/api/qwen_vl/generate_batch",
            json={"user_prompt": "describe", "image_base64_list": [image()] * 4},
        ).status_code
        == 413
    )
    assert client.post(
        "/api/inference/qwen_translate",
        json={
            "translate_prompt": "translate:",
            "texts_to_translate": ["a", "b"],
            "batch_size": 2,
            "model": "alias",
        },
    ).json()["responses"] == ["hello", "hello"]
    assert calls[-1][1]["conversation"][0]["content"] == "translate:b"
    state["status"] = 500
    assert (
        client.post(
            "/api/inference/qwen_translate",
            json={"translate_prompt": "translate:", "texts_to_translate": ["a"]},
        ).status_code
        == 502
    )


def test_health_and_metrics(gateway):
    client, _, state = gateway
    assert client.get("/health/ready").status_code == 200
    state["metrics"] = 'vllm:num_requests_waiting{model_name="a"} 21\nvllm:gpu_cache_usage_perc 0.5'
    assert client.get("/api/qwen_vl/health").status_code == 503
    assert client.get("/api/qwen_vl/metrics").text == state["metrics"]
    state["metrics_status"] = 500
    assert client.get("/health/ready").status_code == 503


def test_responses_has_responses_shape(gateway):
    client, calls, _ = gateway
    response = client.post(
        "/v1/responses", json={"input": "hi", "instructions": "be concise", "max_output_tokens": 50}
    )
    assert response.status_code == 200
    assert response.json()["object"] == "response"
    assert response.json()["output"][0]["content"][0]["text"] == "hello"
    assert "choices" not in response.json()
    assert calls[-1][1]["max_tokens"] == 50
    assert client.post("/v1/responses", json={"input": "hi", "store": True}).status_code == 422
    assert client.post("/v1/responses", json={"input": []}).status_code == 422


def test_request_body_limit():
    settings = Settings(_env_file=None, max_request_bytes=20)
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/chat/completions", content=b"a" * 21)
        assert response.status_code == 413


def test_metrics_multiple_workers():
    values = parse_metrics(
        'vllm:num_requests_waiting{worker="1"} 12\n'
        'vllm:num_requests_waiting{worker="2"} 11\n'
        'vllm:kv_cache_usage_perc{worker="1"} 0.96\n'
    )
    assert values["waiting"] == 23
    assert values["gpu_cache_usage"] == 0.96


def test_shared_concurrency_limit():
    active, peak = 0, 0

    async def upstream(request):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0.01)
        active -= 1
        return httpx.Response(200, json={"parsed_text": "done"})

    async def run():
        app = create_app(
            Settings(_env_file=None, max_concurrency=2), transport=httpx.MockTransport(upstream)
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                results = await asyncio.gather(
                    *(
                        client.post(
                            "/v1/chat/completions",
                            json={"messages": [{"role": "user", "content": "hi"}]},
                        )
                        for _ in range(8)
                    )
                )
                assert all(result.status_code == 200 for result in results)

    asyncio.run(run())
    assert peak == 2


@pytest.mark.parametrize(
    "options",
    [
        {"extra_body": {"chat_template_kwargs": 1}},
        {"extra_body": {"unknown": True}},
        {"extra_body": {"enable_thinking": "false"}},
        {"chat_template_kwargs": {"unknown": True}},
    ],
)
def test_invalid_extension_options(gateway, options):
    assert chat(gateway[0], **options).status_code == 422


def test_invalid_and_external_schema_refs(gateway):
    client, _, state = gateway
    state["result"]["parsed_text"] = "{}"
    fmt = {"type": "json_schema", "json_schema": {"schema": {"$ref": "https://example.org/schema"}}}
    assert chat(client, response_format=fmt).status_code == 400
    fmt["json_schema"]["schema"] = {"$ref": "#/$defs/missing"}
    assert chat(client, response_format=fmt).status_code == 502


def test_remote_image_allowlist_redirect_and_download_size():
    async def run():
        from fastapi import HTTPException

        from model_harbor.images import load_image

        settings = Settings(
            _env_file=None, image_allowed_hosts=["images.example"], max_image_bytes=10
        )
        state = {"status": 302, "body": b"", "location": "http://127.0.0.1/private"}

        def upstream(request):
            assert request.url.host == "images.example"
            return httpx.Response(
                state["status"], content=state["body"], headers={"location": state["location"]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            with pytest.raises(HTTPException) as error:
                await load_image("https://images.example/a.png", settings, client)
            assert error.value.status_code == 400
            state.update(status=200, body=b"a" * 11)
            with pytest.raises(HTTPException) as error:
                await load_image("https://images.example/a.png", settings, client)
            assert error.value.status_code == 413

    asyncio.run(run())


def test_chunked_request_body_limit():
    with TestClient(create_app(Settings(_env_file=None, max_request_bytes=10))) as client:

        def content():
            yield b"123456"
            yield b"78901"

        assert client.post("/v1/chat/completions", content=content()).status_code == 413
