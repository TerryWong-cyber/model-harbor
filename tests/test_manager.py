import asyncio
import json
import signal
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from model_harbor.app import create_app
from model_harbor.config import Settings
from model_harbor.manager import ModelManager


@pytest.fixture
def managed(tmp_path, monkeypatch):
    state = {"children": {}, "ready": True, "wrong_identity": False, "signals": []}

    class Process:
        def __init__(self, args, kwargs):
            self.pid = 900000 + len(state["children"])
            self.returncode = None
            self.args, self.kwargs = args, kwargs
            self.finished = asyncio.Event()

        async def wait(self):
            await self.finished.wait()
            return self.returncode

    async def spawn(*args, **kwargs):
        process = Process(args, kwargs)
        state["children"][process.pid] = process
        kwargs["stdout"].write(b"test engine starting\n")
        return process

    def killpg(pid, sig):
        state["signals"].append((pid, sig))
        process = state["children"][pid]
        process.returncode = -int(sig)
        process.finished.set()

    def ensure_port_available(port):
        from fastapi import HTTPException

        if state.get("port_busy"):
            raise HTTPException(409, "Engine port is unavailable")

    import model_harbor.manager as module

    monkeypatch.setattr(module.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(module, "ensure_port_available", ensure_port_available)
    monkeypatch.setattr(module.os, "killpg", killpg)

    async def upstream(request):
        if request.url.path in {"/internal/health", "/v1/models"}:
            if not state["ready"]:
                return httpx.Response(503)
            for process in state["children"].values():
                spec = json.loads(process.args[-1])
                if spec["port"] == request.url.port:
                    env = process.kwargs["env"]
                    assert (
                        request.headers["Authorization"] == "Bearer " + env["HARBOR_ENGINE_TOKEN"]
                    )
                    if request.url.path == "/v1/models":
                        return httpx.Response(
                            200,
                            json={
                                "data": [
                                    {"id": "wrong" if state["wrong_identity"] else spec["name"]}
                                ]
                            },
                        )
                    return httpx.Response(
                        200,
                        json={
                            "status": "ready",
                            "instance_id": (
                                "foreign"
                                if state["wrong_identity"]
                                else env["HARBOR_ENGINE_INSTANCE_ID"]
                            ),
                        },
                    )
            return httpx.Response(503)
        if request.url.path == "/internal/generate":
            return httpx.Response(200, json={"parsed_text": "managed answer"})
        return httpx.Response(200, text="")

    settings = Settings(
        _env_file=None,
        management_enabled=True,
        management_key="admin",
        api_keys=["infer"],
        runtime_dir=str(tmp_path / "runtime"),
        model_roots=[str(tmp_path)],
        engine_poll_seconds=0.01,
        engine_stop_timeout_seconds=0.01,
    )
    state["settings"] = settings
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        client.headers["Authorization"] = "Bearer admin"
        yield client, state, tmp_path


def start(client, tmp_path, **kwargs):
    return client.post(
        "/admin/engines",
        json={"name": "managed", "model_path": str(tmp_path), "port": 25058, **kwargs},
    )


def wait_status(client, engine_id, expected):
    for _ in range(100):
        response = client.get(f"/admin/engines/{engine_id}")
        if response.json()["status"] == expected:
            return response.json()
        time.sleep(0.01)
    raise AssertionError(response.text)


def test_api_lifecycle_registers_after_ready_and_stops(managed):
    client, state, tmp_path = managed
    response = start(client, tmp_path, quantization="fp8", gpu_id="1")
    assert response.status_code == 202
    engine_id = response.json()["id"]
    wait_status(client, engine_id, "ready")
    child = next(iter(state["children"].values()))
    assert child.args[1:5] == ("-m", "model_harbor", "engine", "--config-json")
    assert json.loads(child.args[-1])["quantization"] == "fp8"
    assert child.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert child.kwargs["start_new_session"] is True
    assert "test engine starting" in client.get(f"/admin/engines/{engine_id}/logs").text
    assert len(client.get("/admin/engines").json()["data"]) == 1
    assert "HARBOR_ENGINE_TOKEN" not in client.get("/admin/engines").text
    assert start(client, tmp_path).status_code == 409
    client.headers["Authorization"] = "Bearer infer"
    assert "managed" in [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert (
        client.post(
            "/v1/chat/completions",
            json={"model": "managed", "messages": [{"role": "user", "content": "hi"}]},
        ).json()["choices"][0]["message"]["content"]
        == "managed answer"
    )
    assert client.delete(f"/admin/engines/{engine_id}").status_code == 401
    client.headers["Authorization"] = "Bearer admin"
    assert client.delete(f"/admin/engines/{engine_id}").json()["status"] == "stopped"
    count = len(state["signals"])
    assert client.delete(f"/admin/engines/{engine_id}").status_code == 200
    assert len(state["signals"]) == count
    assert "managed" not in state["settings"].models
    assert state["signals"][-1][1] == signal.SIGKILL


def test_management_auth_and_disabled(managed):
    client, _, tmp_path = managed
    client.headers["Authorization"] = "Bearer infer"
    assert start(client, tmp_path).status_code == 401
    with TestClient(create_app(Settings(_env_file=None))) as disabled:
        assert disabled.get("/admin/engines").status_code == 404
    with pytest.raises(ValueError):
        Settings(_env_file=None, management_enabled=True)


def test_startup_timeout_and_foreign_identity(managed):
    client, state, tmp_path = managed
    state["wrong_identity"] = True
    response = start(client, tmp_path, startup_timeout_seconds=0.03)
    entry = wait_status(client, response.json()["id"], "failed")
    assert "timed out" in entry["error"]
    assert "managed" not in state["settings"].models
    assert state["signals"]


def test_missing_path_busy_port_and_name_conflict(managed):
    client, state, tmp_path = managed
    assert start(client, tmp_path / "missing").status_code == 400
    assert start(client, tmp_path, name="qwen3-8b").status_code == 409
    assert start(client, tmp_path, host="0.0.0.0").status_code == 400
    state["port_busy"] = True
    assert start(client, tmp_path).status_code == 409
    assert not state["children"]


def test_early_exit_is_failed(managed):
    client, state, tmp_path = managed
    state["ready"] = False
    response = start(client, tmp_path)
    process = next(iter(state["children"].values()))
    process.returncode = 1
    process.finished.set()
    entry = wait_status(client, response.json()["id"], "failed")
    assert "exited with code 1" in entry["error"]


def test_model_root_restriction(managed):
    client, state, tmp_path = managed
    state["settings"].model_roots = [str(tmp_path / "restricted")]
    assert start(client, tmp_path).status_code == 400


def test_single_owner_lock(tmp_path):
    settings = Settings(_env_file=None, runtime_dir=str(tmp_path))
    first = ModelManager(settings, None)
    second = ModelManager(settings, None)
    first.claim()
    try:
        with pytest.raises(RuntimeError):
            second.claim()
    finally:
        first.owner_file.close()


def test_empty_registry_is_supported_for_management_but_not_ready(tmp_path):
    settings = Settings(
        _env_file=None,
        management_enabled=True,
        management_key="admin",
        models={},
        runtime_dir=str(tmp_path),
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/v1/models").json()["data"] == []
        assert client.get("/health/ready").status_code == 503


def test_existing_aliases_get_internal_auth_and_restore(managed):
    client, state, tmp_path = managed
    settings = state["settings"]
    original = settings.models["qwen3-8b"]
    alias = settings.models["qwen3-vl-8b-instruct"]
    response = start(client, tmp_path, name="qwen3-8b", port=5058)
    engine_id = response.json()["id"]
    wait_status(client, engine_id, "ready")
    assert settings.models["qwen3-8b"].api_key
    assert settings.models["qwen3-8b"].api_key == settings.models["qwen3-vl-8b-instruct"].api_key
    client.delete(f"/admin/engines/{engine_id}")
    assert settings.models["qwen3-8b"] is original
    assert settings.models["qwen3-vl-8b-instruct"] is alias


def test_managed_pooling_lifecycle(managed):
    client, state, tmp_path = managed
    response = start(
        client, tmp_path, name="embed", capability="embedding", embedding_model="qwen3-embedding-4b"
    )
    assert response.status_code == 202
    engine_id = response.json()["id"]
    wait_status(client, engine_id, "ready")
    route = state["settings"].models["embed"]
    assert route.capability == "embedding"
    assert route.upstream_model == "embed"
    assert route.embedding_model == "qwen3-embedding-4b"
    assert client.delete(f"/admin/engines/{engine_id}").status_code == 200
    assert "embed" not in state["settings"].models


def test_managed_pooling_rejects_unknown_format_model(managed):
    client, _, tmp_path = managed
    response = start(client, tmp_path, name="custom", capability="embedding")
    assert response.status_code == 400


def test_decision_manager_identity_registration_and_stop(managed):
    client, state, tmp_path = managed
    response = start(client, tmp_path, capability="decision", trust_remote_code=True)
    assert response.status_code == 202
    engine_id = response.json()["id"]
    wait_status(client, engine_id, "ready")
    assert state["settings"].models["managed"].capability == "decision"
    assert client.delete(f"/admin/engines/{engine_id}").status_code == 200
    assert "managed" not in state["settings"].models
