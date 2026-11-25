"""HTTP endpoints and middleware shared by Model Harbor's engine processes."""

import hmac
import os

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..middleware import BodyLimitMiddleware
from ..observability import RequestLoggingMiddleware
from .config import EngineSpec


def create_internal_app(
    spec: EngineSpec,
    *,
    title: str,
    service: str,
    lifespan,
    token: str | None,
    instance_id: str | None,
) -> FastAPI:
    if token is None:
        token = os.environ.get("HARBOR_ENGINE_TOKEN", "")
    instance_id = instance_id or os.environ.get("HARBOR_ENGINE_INSTANCE_ID", "standalone")

    async def authenticate(request: Request):
        if token and not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()
        ):
            raise HTTPException(401, "Invalid engine token")

    app = FastAPI(title=title, lifespan=lifespan, dependencies=[Depends(authenticate)])
    app.add_middleware(BodyLimitMiddleware, limit=96 * 1024 * 1024)
    app.add_middleware(RequestLoggingMiddleware, service=service)

    @app.get("/internal/health")
    async def health():
        return {"status": "ready", "model": spec.name, "instance_id": instance_id}

    @app.get("/internal/metrics")
    async def metrics():
        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    return app
