import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from model_harbor.app import create_app
from model_harbor.config import ModelRoute, Settings
from model_harbor.runtime.config import EngineSpec
from model_harbor.runtime.pooling import pooling_command


@pytest.fixture
def pooling_gateway():
    calls = []

    async def upstream(request):
        calls.append(request)
        if request.url.path == "/metrics":
            return httpx.Response(200, text="")
        return httpx.Response(
            200, json={"model": "internal", "results": [{"index": 0, "relevance_score": 0.8}]}
        )

    settings = Settings(
        _env_file=None,
        default_model="chat",
        api_keys=["client"],
        models={
            "chat": ModelRoute(url="http://chat"),
            "qwen3-embedding-4b": ModelRoute(
                url="http://embedding", capability="embedding", api_key="secret"
            ),
            "custom": ModelRoute(
                url="http://embedding",
                capability="embedding",
                upstream_model="internal",
                embedding_model="embeddinggemma-300m",
            ),
            "qwen3-reranker-8b": ModelRoute(url="http://rerank", capability="rerank"),
        },
    )
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        client.headers["Authorization"] = "Bearer client"
        yield client, calls


def test_embedding_alias_format_and_auth(pooling_gateway):
    client, calls = pooling_gateway
    response = client.post(
        "/v1/embeddings",
        json={"model": "Qwen/Qwen3-Embedding-4B", "input": "hello", "input_type": "query"},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "Qwen/Qwen3-Embedding-4B"
    request = calls[-1]
    assert request.headers["authorization"] == "Bearer secret"
    body = json.loads(request.content)
    assert body["model"] == "qwen3-embedding-4b"
    assert body["input"].endswith("\nQuery:hello")
    assert "input_type" not in body
    assert (
        client.post(
            "/v1/embeddings",
            json={"model": "custom", "input": "x", "input_type": "document", "title": "T"},
        ).status_code
        == 200
    )
    assert json.loads(calls[-1].content)["input"] == "title: T | text: x"
    assert (
        client.post(
            "/v1/embeddings", json={"model": "custom", "input": [1, 2], "input_type": "query"}
        ).status_code
        == 400
    )
    assert client.post("/v1/embeddings", json={"model": "chat", "input": "x"}).status_code == 400
    assert (
        client.post(
            "/v1/chat/completions",
            json={"model": "custom", "messages": [{"role": "user", "content": "hi"}]},
        ).status_code
        == 400
    )
    del client.headers["Authorization"]
    assert client.post("/v1/embeddings", json={"input": "x"}).status_code == 401


def test_rerank_paths_and_validation(pooling_gateway):
    client, calls = pooling_gateway
    for path in ("/rerank", "/v1/rerank", "/v2/rerank"):
        response = client.post(path, json={"query": "q", "texts": ["a", "b"], "top_n": 1})
        assert response.status_code == 200
        assert response.json()["results"][0]["relevance_score"] == 0.8
        assert json.loads(calls[-1].content)["documents"] == ["a", "b"]
    assert (
        client.post("/rerank", json={"query": "q", "texts": ["a"], "top_n": 2}).status_code == 400
    )
    assert client.get("/health/ready").status_code == 200
    assert {r.url.path for r in calls} >= {"/metrics", "/internal/metrics"}


def test_pooling_command_template_and_settings(tmp_path):
    spec = EngineSpec(
        name="rerank",
        model_path=str(tmp_path),
        capability="rerank",
        max_model_len=8192,
        dtype="bfloat16",
    )
    cmd = pooling_command(spec, "internal-secret")
    assert cmd[cmd.index("--runner") + 1] == "pooling"
    assert json.loads(cmd[cmd.index("--hf-overrides") + 1])["classifier_from_token"] == [
        "no",
        "yes",
    ]
    assert cmd[cmd.index("--api-key") + 1] == "internal-secret"
    assert Path(cmd[cmd.index("--chat-template") + 1]).is_file()


def test_model_listing_filters_capabilities(pooling_gateway):
    client, _ = pooling_gateway
    models = client.get("/v1/models").json()["data"]
    assert {item["id"]: item["capability"] for item in models} == {
        "chat": "chat",
        "qwen3-embedding-4b": "embedding",
        "custom": "embedding",
        "qwen3-reranker-8b": "rerank",
    }
    for capability, expected in [
        ("chat", {"chat"}),
        ("embedding", {"custom", "qwen3-embedding-4b"}),
        ("rerank", {"qwen3-reranker-8b"}),
    ]:
        response = client.get("/v1/models", params={"capability": capability})
        assert {item["id"] for item in response.json()["data"]} == expected
    assert client.get("/v1/models?capability=unknown").status_code == 422
