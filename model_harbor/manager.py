"""Single-process supervisor for locally owned engine processes."""

import asyncio
import os
import secrets
import signal
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import HTTPException

from .config import ModelRoute, Settings
from .runtime.config import EngineSpec


def ensure_port_available(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise HTTPException(409, "Engine port is unavailable") from exc


@dataclass
class ManagedEngine:
    id: str
    spec: EngineSpec
    process: object
    token: str
    log_path: Path
    previous_routes: dict[str, ModelRoute]
    group_closed: bool = False
    status: str = "starting"
    error: str | None = None
    task: asyncio.Task | None = None

    def public(self):
        return {
            "id": self.id,
            "name": self.spec.name,
            "status": self.status,
            "pid": self.process.pid,
            "exit_code": self.process.returncode,
            "error": self.error,
            "config": self.spec.model_dump(),
        }


class ModelManager:
    def __init__(self, settings: Settings, client, *, spawn=None):
        self.settings, self.client = settings, client
        self.spawn = spawn or asyncio.create_subprocess_exec
        self.engines: dict[str, ManagedEngine] = {}
        self.lock = asyncio.Lock()
        self.directory = Path(settings.runtime_dir).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.owner_file = None

    def claim(self):
        import fcntl

        self.owner_file = (self.directory / "manager.lock").open("a+")
        try:
            fcntl.flock(self.owner_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.owner_file.close()
            self.owner_file = None
            raise RuntimeError(
                "Model management requires a single gateway worker per runtime_dir"
            ) from exc

    def get(self, engine_id):
        if engine_id not in self.engines:
            raise HTTPException(404, "Unknown managed engine")
        return self.engines[engine_id]

    async def start(self, spec: EngineSpec):
        try:
            spec = spec.resolve_path(self.settings.model_roots)
        except (ValueError, OSError) as exc:
            raise HTTPException(400, "Invalid or inaccessible local model path") from exc
        if spec.capability == "embedding":
            from .pooling_models import get_model_spec, infer_model_spec

            try:
                try:
                    model = get_model_spec(spec.embedding_model or spec.name)
                except ValueError:
                    if spec.embedding_model:
                        raise
                    model = infer_model_spec(spec.model_path)
                spec = spec.model_copy(update={"embedding_model": model.name})
            except ValueError as exc:
                raise HTTPException(400, "Specify a supported embedding_model") from exc
        if spec.host != "127.0.0.1":
            raise HTTPException(400, "Managed engines must bind to 127.0.0.1")
        if spec.port == self.settings.port:
            raise HTTPException(409, "Engine port conflicts with gateway port")
        async with self.lock:
            for entry in self.engines.values():
                if entry.status in {"starting", "ready", "stopping"} and (
                    entry.spec.name == spec.name or entry.spec.port == spec.port
                ):
                    raise HTTPException(409, "Model name or port is already managed")
            url = f"http://127.0.0.1:{spec.port}"
            previous = self.settings.models.get(spec.name)
            if previous is not None and previous.capability != spec.capability:
                raise HTTPException(409, "Model name has a different capability")
            if previous is not None and previous.url != url:
                raise HTTPException(409, "Model name is registered to a different engine URL")
            # Fail quickly for occupied ports; startup probes additionally check engine identity.
            ensure_port_available(spec.port)
            engine_id, token = uuid4().hex, secrets.token_urlsafe(32)
            log_path = self.directory / f"{engine_id}.log"
            env = {
                **os.environ,
                "HARBOR_ENGINE_TOKEN": token,
                "HARBOR_ENGINE_INSTANCE_ID": engine_id,
                "CUDA_VISIBLE_DEVICES": spec.gpu_id,
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            }
            # Fixed executable/module and validated JSON; never invoke a shell or user commands.
            with log_path.open("xb") as log:
                try:
                    process = await self.spawn(
                        sys.executable,
                        "-m",
                        "model_harbor",
                        "engine",
                        "--config-json",
                        spec.model_dump_json(),
                        env=env,
                        stdout=log,
                        stderr=asyncio.subprocess.STDOUT,
                        start_new_session=True,
                    )
                except OSError as exc:
                    raise HTTPException(500, "Could not start engine process") from exc
            previous_routes = {
                name: route
                for name, route in self.settings.models.items()
                if route.url == url and route.capability == spec.capability
            }
            entry = ManagedEngine(engine_id, spec, process, token, log_path, previous_routes)
            self.engines[engine_id] = entry
            entry.task = asyncio.create_task(self.watch(entry))
            return entry.public()

    def unregister(self, entry):
        # Restore all aliases that shared this engine, but only while we still own them.
        for name, current in list(self.settings.models.items()):
            if current.api_key == entry.token:
                if name in entry.previous_routes:
                    self.settings.models[name] = entry.previous_routes[name]
                else:
                    self.settings.models.pop(name, None)

    async def terminate(self, entry):
        if entry.group_closed:
            return
        # Kill the process group: tensor-parallel workers must not outlive the launcher.
        try:
            os.killpg(entry.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(
                entry.process.wait(), timeout=self.settings.engine_stop_timeout_seconds
            )
        except asyncio.TimeoutError:
            pass
        # Even if the leader exited promptly, terminate any remaining GPU workers.
        try:
            os.killpg(entry.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await entry.process.wait()
        entry.group_closed = True

    async def watch(self, entry):
        deadline = time.monotonic() + entry.spec.startup_timeout_seconds
        try:
            while entry.process.returncode is None:
                if entry.status == "starting":
                    try:
                        response = await self.client.get(
                            f"http://127.0.0.1:{entry.spec.port}"
                            + (
                                "/internal/health"
                                if entry.spec.capability in {"chat", "decision"}
                                else "/v1/models"
                            ),
                            headers={"Authorization": f"Bearer {entry.token}"},
                            timeout=2,
                        )
                        health = response.json() if response.status_code == 200 else {}
                        chat_ready = (
                            isinstance(health, dict)
                            and health.get("status") == "ready"
                            and health.get("instance_id") == entry.id
                        )
                        pooling_ready = (
                            isinstance(health, dict)
                            and isinstance(health.get("data"), list)
                            and any(
                                isinstance(item, dict) and item.get("id") == entry.spec.name
                                for item in health["data"]
                            )
                        )
                        if (
                            chat_ready
                            if entry.spec.capability in {"chat", "decision"}
                            else pooling_ready
                        ):
                            for name in set(entry.previous_routes) | {entry.spec.name}:
                                previous = entry.previous_routes.get(name)
                                self.settings.models[name] = ModelRoute(
                                    url=f"http://127.0.0.1:{entry.spec.port}",
                                    api_key=entry.token,
                                    owned_by=previous.owned_by if previous else "local",
                                    capability=entry.spec.capability,
                                    upstream_model=entry.spec.name,
                                    embedding_model=entry.spec.embedding_model,
                                )
                            entry.status = "ready"
                    except (ValueError, OSError, httpx.HTTPError):
                        pass
                    if entry.status == "starting" and time.monotonic() >= deadline:
                        entry.error = "Engine startup timed out; inspect logs"
                        entry.status = "failed"
                        await self.terminate(entry)
                        return
                await asyncio.sleep(self.settings.engine_poll_seconds)
            entry.status = "failed"
            entry.error = f"Engine exited with code {entry.process.returncode}; inspect logs"
            # The leader may have exited while GPU workers remain alive.
            await self.terminate(entry)
        except asyncio.CancelledError:
            raise
        except Exception:
            entry.status, entry.error = "failed", "Engine supervisor failed; inspect logs"
            await self.terminate(entry)
        finally:
            self.unregister(entry)

    async def stop(self, engine_id):
        async with self.lock:
            return await self._stop(engine_id)

    async def _stop(self, engine_id):
        entry = self.get(engine_id)
        if entry.status == "stopped":
            return entry.public()
        entry.status = "stopping"
        if entry.task:
            entry.task.cancel()
            await asyncio.gather(entry.task, return_exceptions=True)
        self.unregister(entry)
        await self.terminate(entry)
        entry.status = "stopped"
        return entry.public()

    def logs(self, engine_id):
        entry = self.get(engine_id)
        with entry.log_path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 32768))
            return stream.read().decode("utf-8", errors="replace")

    async def close(self):
        try:
            await asyncio.gather(
                *(self.stop(entry.id) for entry in self.engines.values() if not entry.group_closed)
            )
        finally:
            if self.owner_file:
                self.owner_file.close()
