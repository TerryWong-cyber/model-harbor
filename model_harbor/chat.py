import json
import time
from dataclasses import dataclass
from uuid import uuid4

from fastapi import HTTPException
from jsonschema import validators
from jsonschema.exceptions import SchemaError, ValidationError
from referencing.exceptions import Unresolvable

from .engine import EngineClient
from .images import load_image
from .schemas import ChatRequest, Message


def thinking_enabled(body: ChatRequest) -> bool:
    value = body.enable_thinking
    if value is None:
        value = body.chat_template_kwargs.get("enable_thinking")
    if value is None:
        value = body.extra_body.get("chat_template_kwargs", {}).get("enable_thinking")
    if value is None:
        value = body.extra_body.get("enable_thinking", False)
    if not isinstance(value, bool):
        raise HTTPException(400, "enable_thinking must be a boolean")
    return value


@dataclass
class PreparedChat:
    model: str
    payload: dict
    schema: dict | None
    tools: list[dict]
    required_name: str | None
    enabled: bool


async def _prepare_messages(messages: list[Message], engine: EngineClient) -> list[dict]:
    settings = engine.settings
    images = sum(
        1
        for msg in messages
        if isinstance(msg.content, list)
        for item in msg.content
        if item["type"] == "image_url"
    )
    if images > settings.max_images_per_prompt:
        raise HTTPException(400, "Too many images in one prompt")
    conversation = []
    total_pixels = 0
    for message in messages:
        msg = message.model_dump(exclude_none=True)
        if message.role == "developer":
            msg["role"] = "system"
        if message.tool_calls:
            msg["content"] = message.content or ""
            for call in msg["tool_calls"]:
                args = call["function"].get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError as exc:
                        raise HTTPException(400, "Invalid tool arguments JSON in history") from exc
                if not isinstance(args, dict):
                    raise HTTPException(400, "Tool arguments must be an object")
                call["function"]["arguments"] = args
        if isinstance(message.content, list):
            content = []
            for item in message.content:
                if item["type"] == "text":
                    content.append(item)
                else:
                    encoded, pixels = await load_image(
                        item["image_url"]["url"], settings, engine.client
                    )
                    total_pixels += pixels
                    if total_pixels > settings.max_request_pixels:
                        raise HTTPException(413, "Images exceed request pixel limit")
                    content.append({"type": "image", "image_base64": encoded})
            msg["content"] = content
        conversation.append(msg)
    return conversation


def _select_tools(body: ChatRequest) -> tuple[list[dict], str | None]:
    tools = [] if body.tool_choice == "none" else body.tools
    required_name = None
    if isinstance(body.tool_choice, dict):
        function = body.tool_choice.get("function")
        if body.tool_choice.get("type") != "function" or not isinstance(function, dict):
            raise HTTPException(400, "Invalid tool_choice")
        required_name = function.get("name")
        tools = [tool for tool in tools if tool["function"]["name"] == required_name]
        if not required_name or not tools:
            raise HTTPException(400, "tool_choice references an unknown tool")
    return tools, required_name


def _check_local_refs(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if (
                key in {"$ref", "$dynamicRef"}
                and isinstance(value, str)
                and not value.startswith("#")
            ):
                raise HTTPException(400, "Only local JSON schema references are supported")
            if key == "$id":
                raise HTTPException(400, "JSON schema $id is not supported")
            _check_local_refs(value)
    elif isinstance(node, list):
        for value in node:
            _check_local_refs(value)


def _response_schema(fmt: dict) -> dict | None:
    if fmt.get("type") == "json_object":
        return None
    if fmt.get("type") != "json_schema":
        raise HTTPException(400, "Unsupported response_format")
    option = fmt.get("json_schema")
    schema = option.get("schema") if isinstance(option, dict) else None
    if not isinstance(schema, dict):
        raise HTTPException(400, "json_schema requires a schema object")
    _check_local_refs(schema)
    try:
        validators.validator_for(schema).check_schema(schema)
    except SchemaError as exc:
        raise HTTPException(400, "Invalid JSON schema") from exc
    return schema


async def prepare(body: ChatRequest, engine: EngineClient) -> PreparedChat:
    model = body.model or engine.settings.default_model
    engine.route(model)
    conversation = await _prepare_messages(body.messages, engine)
    tools, required_name = _select_tools(body)
    schema = None
    if body.response_format:
        schema = _response_schema(body.response_format)
        instruction = "Return only valid JSON, without Markdown fences."
        if schema is not None:
            instruction += " Match this JSON schema: " + json.dumps(schema, ensure_ascii=False)
        conversation.insert(0, {"role": "system", "content": instruction})

    enabled = thinking_enabled(body)
    payload = body.model_dump(
        include={
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "presence_penalty",
            "repetition_penalty",
            "seed",
        }
    )
    payload.update(
        conversation=conversation,
        tools=tools,
        do_sample=body.temperature > 0,
        enable_thinking=enabled,
    )
    return PreparedChat(model, payload, schema, tools, required_name, enabled)


async def complete(body: ChatRequest, engine: EngineClient) -> dict:
    prepared = await prepare(body, engine)
    started = time.perf_counter()
    result = await engine.generate(prepared.model, prepared.payload)
    return format_completion(body, prepared, result, (time.perf_counter() - started) * 1000)


def format_tool_call(call: dict) -> dict:
    return {
        "id": f"call_{uuid4().hex}",
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": json.dumps(call["arguments"], ensure_ascii=False),
        },
    }


def format_completion(
    body: ChatRequest, prepared: PreparedChat, result: dict, gateway_ms=0
) -> dict:
    text = result.get("parsed_text", result.get("raw_text", ""))
    message = {"role": "assistant", "content": text}
    finish = "length" if result.get("finish_reason") == "length" else "stop"
    calls = result.get("tool_calls") or []
    if not isinstance(calls, list):
        raise HTTPException(502, "Invalid model tool calls")
    if calls:
        offered = {tool["function"]["name"] for tool in prepared.tools}
        formatted = []
        for call in calls:
            if (
                not isinstance(call, dict)
                or call.get("name") not in offered
                or not isinstance(call.get("arguments"), dict)
            ):
                raise HTTPException(502, "Model returned an invalid or unavailable tool call")
            formatted.append(format_tool_call(call))
        message.update(content=text or None, tool_calls=formatted)
        finish = "tool_calls"
    elif body.tool_choice == "required" or prepared.required_name:
        raise HTTPException(502, "Model did not produce the required tool call")
    elif body.response_format:
        clean = text.strip()
        if clean.startswith("```") and clean.endswith("```"):
            clean = clean.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            value = json.loads(clean)
            if prepared.schema is not None:
                validators.validator_for(prepared.schema)(prepared.schema).validate(value)
            elif not isinstance(value, dict):
                raise ValueError()
        except (ValueError, ValidationError, Unresolvable) as exc:
            raise HTTPException(
                502, "Model output does not satisfy the requested JSON format"
            ) from exc
        message["content"] = json.dumps(value, ensure_ascii=False)
    if prepared.enabled:
        message["reasoning_content"] = result.get("reasoning_content", "")
    prompt, completion = result.get("prompt_tokens", 0), result.get("completion_tokens", 0)
    if not all(isinstance(count, int) and count >= 0 for count in (prompt, completion)):
        raise HTTPException(502, "Invalid model token usage")
    return {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": prepared.model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "completion_tokens_details": {
                "reasoning_tokens": result.get("reasoning_tokens", 0),
                "answer_tokens": result.get("answer_tokens", 0),
            },
        },
        "timing": {
            "inference_ms": result.get("inference_ms", 0),
            "gateway_ms": gateway_ms,
        },
    }
