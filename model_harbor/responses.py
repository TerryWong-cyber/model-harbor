"""Translate between the stateless Responses API and Chat Completions."""

from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError

from .schemas import ChatRequest, ResponsesRequest


def _chat_part(part) -> dict:
    if not isinstance(part, dict):
        raise HTTPException(400, "Invalid Responses content item")
    if part.get("type") == "input_text":
        return {"type": "text", "text": part.get("text")}
    if part.get("type") == "input_image":
        return {"type": "image_url", "image_url": {"url": part.get("image_url")}}
    raise HTTPException(400, "Unsupported Responses content type")


def to_chat_request(body: ResponsesRequest) -> ChatRequest:
    messages = []
    if body.instructions:
        messages.append({"role": "system", "content": body.instructions})
    if isinstance(body.input, str):
        messages.append({"role": "user", "content": body.input})
    else:
        for item in body.input:
            if item.get("type", "message") != "message":
                raise HTTPException(400, "Only message input items are supported")
            content = item.get("content")
            if isinstance(content, list):
                content = [_chat_part(part) for part in content]
            messages.append({"role": item.get("role", "user"), "content": content})
    try:
        return ChatRequest(
            model=body.model,
            messages=messages,
            max_tokens=body.max_output_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
            stream=body.stream,
        )
    except ValidationError as exc:
        raise HTTPException(422, "Invalid Responses messages") from exc


def new_response(model: str, created_at: int) -> dict:
    return {
        "id": f"resp_{uuid4().hex}",
        "object": "response",
        "created_at": created_at,
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "model": model,
        "store": False,
        "output": [],
    }


def finish_response(response: dict, completion: dict, *, message_id: str, text: str) -> dict:
    incomplete = completion["choices"][0]["finish_reason"] == "length"
    usage = completion["usage"]
    return {
        **response,
        "status": "incomplete" if incomplete else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
        "output": [
            {
                "id": message_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        },
    }
