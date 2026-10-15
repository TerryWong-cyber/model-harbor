"""Real HTTP/process smoke without CUDA: python tests/http_smoke.py.

The child uses the production internal API with a fake token generator.
"""

import asyncio
import json
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

import httpx
import uvicorn

from model_harbor.app import create_app
from model_harbor.config import Settings
from model_harbor.runtime.config import EngineSpec
from model_harbor.runtime.server import create_engine_app


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeRuntime:
    async def start(self):
        pass

    async def close(self):
        pass

    async def events(self, body):
        cancelled = body.conversation[-1]["content"] == "cancel"
        try:
            raw = "x" if cancelled else "hello你好"
            for char in raw:
                yield {"type": "delta", "text": char}
                await asyncio.sleep(30 if cancelled else 0.08)
            yield {
                "type": "done",
                "result": {
                    "parsed_text": raw,
                    "raw_text": raw,
                    "prompt_tokens": 2,
                    "completion_tokens": len(raw),
                    "tool_calls": [],
                },
            }
        finally:
            if cancelled:
                print("cancel observed in engine", flush=True)


async def smoke():
    with tempfile.TemporaryDirectory(prefix="harbor-http-") as directory:
        gateway_port, engine_port = free_port(), free_port()
        original_spawn = asyncio.create_subprocess_exec

        async def spawn(*args, **kwargs):
            assert args[1:5] == ("-m", "model_harbor", "engine", "--config-json")
            return await original_spawn(
                sys.executable, str(Path(__file__).resolve()), "--fake-engine", args[-1], **kwargs
            )

        asyncio.create_subprocess_exec = spawn
        settings = Settings(
            _env_file=None,
            port=gateway_port,
            models={},
            default_model="managed",
            management_enabled=True,
            management_key="admin",
            api_keys=["infer"],
            runtime_dir=directory,
            max_concurrency=1,
            engine_poll_seconds=0.05,
        )
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(settings), host="127.0.0.1", port=gateway_port, log_level="warning"
            )
        )
        task = asyncio.create_task(server.serve())
        try:
            for _ in range(100):
                if server.started:
                    break
                if task.done():
                    await task
                await asyncio.sleep(0.02)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{gateway_port}", timeout=10, trust_env=False
            ) as client:
                admin = {"Authorization": "Bearer admin"}
                infer = {"Authorization": "Bearer infer"}
                assert (await client.get("/health/ready", headers=infer)).status_code == 503
                launch = await client.post(
                    "/admin/engines",
                    headers=admin,
                    json={
                        "name": "managed",
                        "model_path": directory,
                        "port": engine_port,
                        "startup_timeout_seconds": 10,
                    },
                )
                assert launch.status_code == 202, launch.text
                engine_id = launch.json()["id"]
                for _ in range(200):
                    status = (await client.get(f"/admin/engines/{engine_id}", headers=admin)).json()
                    if status["status"] == "ready":
                        break
                    assert status["status"] != "failed", status
                    await asyncio.sleep(0.05)
                assert status["status"] == "ready", status
                assert (await client.get("/health/ready", headers=infer)).status_code == 200
                payload = {
                    "model": "managed",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
                first_at, final_at, output = None, None, ""
                started = time.monotonic()
                async with client.stream(
                    "POST", "/v1/chat/completions", headers=infer, json=payload
                ) as response:
                    assert response.status_code == 200
                    async for line in response.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        packet = json.loads(line[6:])
                        assert "error" not in packet, packet
                        for choice in packet["choices"]:
                            text = choice["delta"].get("content", "")
                            if text:
                                first_at = first_at or time.monotonic()
                                output += text
                            if choice["finish_reason"]:
                                final_at = time.monotonic()
                assert output == "hello你好"
                assert final_at - first_at > 0.3
                print(
                    f"Live SSE incrementality passed: first={first_at - started:.2f}s, complete={final_at - started:.2f}s"
                )
                payload["messages"][0]["content"] = "cancel"
                async with client.stream(
                    "POST", "/v1/chat/completions", headers=infer, json=payload
                ) as response:
                    async for line in response.aiter_lines():
                        if line.startswith("data: ") and '"content": "x"' in line:
                            break
                for _ in range(100):
                    logs = (
                        await client.get(f"/admin/engines/{engine_id}/logs", headers=admin)
                    ).text
                    if "cancel observed in engine" in logs:
                        break
                    await asyncio.sleep(0.02)
                assert "cancel observed in engine" in logs, logs
                print("Live client disconnect propagated to the engine")
                response = await client.post(
                    "/v1/responses",
                    headers=infer,
                    json={"model": "managed", "input": "hi", "stream": True},
                )
                assert "event: response.completed" in response.text, response.text
                assert "event: response.failed" not in response.text
                print("Live Responses stream passed after cancellation (slot released)")
                stopped = await client.delete(f"/admin/engines/{engine_id}", headers=admin)
                assert stopped.json()["status"] == "stopped"
                assert (await client.get("/v1/models", headers=infer)).json()["data"] == []
                try:
                    os.kill(status["pid"], 0)
                except ProcessLookupError:
                    pass
                else:
                    raise AssertionError("Engine process survived stop")
                print("Real child process start → ready → route → stop → unregister passed")
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 10)
            asyncio.create_subprocess_exec = original_spawn


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fake-engine":
        config = EngineSpec.model_validate_json(sys.argv[2])
        uvicorn.run(
            create_engine_app(config, runtime=FakeRuntime()),
            host=config.host,
            port=config.port,
            log_level="warning",
        )
    else:
        asyncio.run(smoke())
