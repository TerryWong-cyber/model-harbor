import base64
import io
import json
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from model_harbor.app import create_app
from model_harbor.cli import main
from model_harbor.config import ModelRoute, Settings
from model_harbor.runtime.config import EngineSpec
from model_harbor.runtime.decision import DecisionRuntime, create_decision_app


def payload(**overrides):
    return {
        "model": "d1-2b",
        "state": {"text": "请退款"},
        "questions": {"refund": {"type": "noul", "instructions": "是否退款？"}},
        **overrides,
    }


def test_gateway_decision_auth_routing_images_and_health():
    calls = []
    engine_timing = {"timing": {"inference_ms": 12.5}}

    def upstream(request):
        calls.append(request)
        if request.url.path == "/internal/metrics":
            return httpx.Response(200, text="")
        assert request.headers["authorization"] == "Bearer internal"
        return httpx.Response(
            200,
            json={
                "answers": {"refund": {"noul": 0.9}},
                "usage": {"input_tokens": 20, "output_tokens": 0},
                **engine_timing,
            },
        )

    settings = Settings(
        _env_file=None,
        default_model="d1-2b",
        api_keys=["client"],
        models={
            "d1-2b": ModelRoute(
                url="http://decision",
                capability="decision",
                upstream_model="liquid",
                api_key="internal",
            )
        },
    )
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        assert client.post("/v1/systemone", json=payload()).status_code == 401
        client.headers["Authorization"] = "Bearer client"
        image = io.BytesIO()
        Image.new("RGB", (32, 32)).save(image, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
        result = client.post("/v1/systemone", json=payload(images=[url]))
        assert result.status_code == 200
        assert result.json()["answers"]["refund"]["noul"] == 0.9
        assert result.json()["model"] == "d1-2b"
        assert result.json()["usage"] == {"input_tokens": 20, "output_tokens": 0}
        timing = result.json()["timing"]
        assert timing["inference_ms"] == 12.5
        assert timing["gateway_ms"] > 0
        sent = json.loads(calls[-1].content)
        assert sent["model"] == "liquid"
        assert sent["state"] == {"text": "请退款"}
        assert sent["images"][0].startswith("data:image/jpeg;base64,")
        engine_timing.clear()
        timing = client.post("/v1/systemone", json=payload()).json()["timing"]
        assert timing["inference_ms"] is None
        assert timing["gateway_ms"] > 0
        assert client.get("/health/ready").status_code == 200
        assert client.get("/v1/models?capability=decision").json()["data"][0]["id"] == "d1-2b"
        assert (
            client.post("/v1/systemone", json=payload(images=["file:///etc/passwd"])).status_code
            == 400
        )
        assert client.post("/v1/systemone", json=payload(stream=True)).status_code == 422
        assert client.post("/v1/systemone", json=payload(questions={})).status_code == 422
        assert (
            client.post(
                "/v1/chat/completions",
                json={"model": "d1-2b", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 400
        )


def test_engine_local_loading_and_system_one(tmp_path, monkeypatch):
    import sys

    calls = []
    model = SimpleNamespace()
    model.to = lambda device: model
    model.eval = lambda: model
    model.system_one = lambda state, questions, media: (
        calls.append((state, questions, media)) or {"answers": {"refund": {"noul": 0.9}}}
    )

    def load(path, **kwargs):
        assert path == str(tmp_path)
        assert kwargs == {"local_files_only": True, "trust_remote_code": True, "dtype": "bf16"}
        return model

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            bfloat16="bf16",
            inference_mode=nullcontext,
            cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(__version__="5.21.0", AutoModel=SimpleNamespace(from_pretrained=load)),
    )
    spec = EngineSpec(
        name="d1-2b", model_path=str(tmp_path), capability="decision", trust_remote_code=True
    )
    runtime = DecisionRuntime(spec)
    with TestClient(
        create_decision_app(spec, runtime=runtime, token="secret", instance_id="test")
    ) as client:
        assert client.get("/internal/health").status_code == 401
        client.headers["Authorization"] = "Bearer secret"
        assert client.get("/internal/health").json()["instance_id"] == "test"
        result = client.post("/v1/systemone", json=payload())
        assert result.status_code == 200
        assert result.json()["timing"]["inference_ms"] >= 0
        assert calls[0] == ({"text": "请退款"}, payload()["questions"], None)
        assert client.post("/v1/systemone", json=payload(model="wrong")).status_code == 404
    assert runtime.model is None


@pytest.mark.parametrize("port_args, expected_port", [([], 5091), (["--port", "5092"], 5092)])
def test_cli_dispatches_decision_without_pooling(tmp_path, monkeypatch, port_args, expected_port):
    import uvicorn

    import model_harbor.runtime.decision as module

    captured = []
    monkeypatch.setattr(module, "create_decision_app", lambda spec: captured.append(spec) or "app")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: captured.append(app))
    main(
        [
            "engine",
            "--name",
            "d1-2b",
            "--model-path",
            str(tmp_path),
            "--capability",
            "decision",
            "--trust-remote-code",
        ]
        + port_args
    )
    assert captured[0].capability == "decision"
    assert captured[0].port == expected_port
    assert captured[1] == "app"
    with pytest.raises(ValueError, match="trust_remote_code"):
        EngineSpec(name="d1-2b", model_path=str(tmp_path), capability="decision")
