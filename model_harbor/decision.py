"""Typed decision requests shared by the gateway and LiquidAI engine."""

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from .images import load_image
from .pooling import forward


class DecisionQuestion(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: Literal["noul", "choice", "score", "text", "number", "date", "box", "boxes"]
    instructions: str | dict[str, Any] | list[Any]


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = "d1-2b"
    state: JsonValue
    questions: dict[str, DecisionQuestion] = Field(min_length=1, max_length=256)
    images: list[str] = Field(default_factory=list)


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
        return await forward(engine, route, "/v1/systemone", payload, body.model, include_timing=True)
