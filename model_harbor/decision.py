"""Public LiquidAI decision endpoint."""

from fastapi import APIRouter, HTTPException, Request

from .images import load_image
from .schemas import DecisionQuestion, DecisionRequest

__all__ = ["DecisionQuestion", "DecisionRequest", "add_decision_routes"]


def add_decision_routes(api: APIRouter):
    @api.post("/v1/systemone", tags=["inference"])
    async def decide(body: DecisionRequest, request: Request):
        engine = request.app.state.engine
        route = engine.route_for(body.model, "decision")
        settings = engine.settings
        if len(body.questions) > settings.max_batch_items:
            raise HTTPException(400, "Too many decision questions")
        if len(body.images) > settings.max_images_per_prompt:
            raise HTTPException(400, "Too many images")
        images, pixels = [], 0
        for url in body.images:
            encoded, count = await load_image(url, settings, engine.client)
            pixels += count
            if pixels > settings.max_request_pixels:
                raise HTTPException(413, "Images exceed request pixel limit")
            images.append(f"data:image/jpeg;base64,{encoded}")
        payload = body.model_dump()
        payload.update(model=route.upstream_model or body.model, images=images)
        return await engine.forward(
            route, "/v1/systemone", payload, body.model, include_timing=True
        )
