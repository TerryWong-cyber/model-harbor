"""Incremental model markup parsing and public SSE encoders."""

import json
import time
from contextlib import aclosing
from uuid import uuid4

import anyio
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from .chat import format_completion, prepare
from .observability import log_stream_failure, request_context
from .runtime.gemma import GemmaIncrementalParser
from .runtime.parsing import parse_qwen_tool_calls


class IncrementalParser:
    markers = ("<think>", "</think>", "<tool_call>")

    def __init__(self, thinking=False):
        self.thinking = thinking
        self.channel = "reasoning_content" if thinking else "content"
        self.buffer = ""
        self.in_tool = False
        self.closed_thinking = not thinking

    def feed(self, text, final=False):
        self.buffer += text
        events = []
        while self.buffer:
            if self.in_tool:
                end = self.buffer.find("</tool_call>")
                if end < 0:
                    if final:
                        raise HTTPException(502, "Incomplete model tool call")
                    break
                end += len("</tool_call>")
                raw, self.buffer = self.buffer[:end], self.buffer[end:]
                _, calls = parse_qwen_tool_calls("<tool_call>" + raw)
                if not calls:
                    raise HTTPException(502, "Malformed model tool call")
                events.append(("tool", calls[0]))
                self.in_tool = False
                continue
            matches = [
                (self.buffer.find(marker), marker)
                for marker in self.markers
                if marker in self.buffer
            ]
            if matches:
                position, marker = min(matches)
                if position:
                    events.append((self.channel, self.buffer[:position]))
                self.buffer = self.buffer[position + len(marker) :]
                if marker == "<tool_call>":
                    if self.channel == "reasoning_content":
                        raise HTTPException(502, "Tool call appeared inside reasoning")
                    self.in_tool = True
                elif marker == "<think>":
                    if not self.thinking or self.closed_thinking:
                        raise HTTPException(502, "Unexpected reasoning block")
                else:
                    if not self.thinking or self.closed_thinking:
                        raise HTTPException(502, "Unexpected reasoning delimiter")
                    self.closed_thinking = True
                    self.channel = "content"
                continue
            keep = 0
            if not final:
                for marker in self.markers:
                    for length in range(1, len(marker)):
                        if self.buffer.endswith(marker[:length]):
                            keep = max(keep, length)
            safe = self.buffer[:-keep] if keep else self.buffer
            if safe:
                events.append((self.channel, safe))
            self.buffer = self.buffer[-keep:] if keep else ""
            break
        if final and self.in_tool:
            raise HTTPException(502, "Incomplete model tool call")
        if final and not self.closed_thinking:
            raise HTTPException(502, "Incomplete model thinking response")
        return events


def sse(value, event=None):
    prefix = f"event: {event}\n" if event else ""
    return prefix + "data: " + json.dumps(value, ensure_ascii=False) + "\n\n"


async def decoded_events(body, engine, prepared, upstream, first):
    family = first.get("model_family", "qwen")
    reasoning_in_prompt = first.get("reasoning_in_prompt", False)
    if family not in {"qwen", "gemma4"} or not isinstance(reasoning_in_prompt, bool):
        raise HTTPException(502, "Invalid engine model protocol")
    if reasoning_in_prompt and not prepared.enabled:
        raise HTTPException(502, "Unexpected model reasoning")
    parser = (
        GemmaIncrementalParser(prepared.enabled, reasoning_in_prompt)
        if family == "gemma4"
        else IncrementalParser(prepared.enabled)
    )
    offered = {tool["function"]["name"] for tool in prepared.tools}
    tool_index = 0
    seen_text, seen_calls = "", []

    def convert(items):
        nonlocal tool_index, seen_text
        for channel, value in items:
            if channel == "tool":
                if value["name"] not in offered:
                    raise HTTPException(502, "Model selected an unavailable tool")
                seen_calls.append(value)
                yield {
                    "tool_calls": [
                        {
                            "index": tool_index,
                            "id": f"call_{uuid4().hex}",
                            "type": "function",
                            "function": {
                                "name": value["name"],
                                "arguments": json.dumps(value["arguments"], ensure_ascii=False),
                            },
                        }
                    ]
                }
                tool_index += 1
            elif channel == "content":
                seen_text += value
                # Structured text is withheld until the complete JSON passes validation.
                if not body.response_format:
                    yield {channel: value}
            else:
                yield {channel: value}

    async with aclosing(upstream):
        event = first
        while True:
            if (
                event.get("model_family", "qwen") != family
                or event.get("reasoning_in_prompt", False) != reasoning_in_prompt
            ):
                raise HTTPException(502, "Engine changed model protocol during generation")
            if event["type"] == "delta":
                for delta in convert(parser.feed(event["text"])):
                    yield {"delta": delta}
            else:
                for delta in convert(parser.feed("", final=True)):
                    yield {"delta": delta}
                result = event["result"]
                packet = format_completion(body, prepared, result)
                expected = packet["choices"][0]["message"]["content"] or ""
                if seen_text.strip() != result.get(
                    "parsed_text", result.get("raw_text", "")
                ).strip() or seen_calls != (result.get("tool_calls") or []):
                    raise HTTPException(502, "Engine stream and final result disagree")
                if body.response_format and expected:
                    yield {"delta": {"content": expected}}
                yield {"done": packet}
                return
            try:
                event = await anext(upstream)
            except StopAsyncIteration as exc:
                raise HTTPException(502, "Engine stream ended before completion") from exc


async def open_events(body, engine):
    prepared = await prepare(body, engine)
    upstream = engine.stream(prepared.model, prepared.payload)
    try:
        first = await anext(upstream)
    except BaseException:
        await upstream.aclose()
        raise
    return prepared, upstream, decoded_events(body, engine, prepared, upstream, first)


def stream_error(exc):
    return {
        "message": exc.detail if isinstance(exc, HTTPException) else "Model stream failed",
        "type": "server_error",
        "code": "stream_error",
        "request_id": (request_context.get() or {}).get("request_id"),
    }


async def chat_response(body, engine):
    prepared, upstream, events = await open_events(body, engine)
    response_id, created = f"chatcmpl-{uuid4().hex}", int(time.time())

    def packet(delta, finish=None):
        return {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": prepared.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    async def content():
        try:
            async with aclosing(events):
                yield sse(packet({"role": "assistant", "content": ""}))
                async for event in events:
                    if "delta" in event:
                        yield sse(packet(event["delta"]))
                    else:
                        result = event["done"]
                        yield sse(packet({}, result["choices"][0]["finish_reason"]))
                        if body.stream_options and body.stream_options.include_usage:
                            usage = packet({})
                            usage.update(choices=[], usage=result["usage"])
                            yield sse(usage)
        except Exception as exc:
            log_stream_failure(exc, model=prepared.model, endpoint="/v1/chat/completions")
            yield sse({"error": stream_error(exc)})
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        content(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(upstream.aclose),
    )


async def responses_response(body, engine):
    prepared, upstream, events = await open_events(body, engine)
    response_id, message_id = f"resp_{uuid4().hex}", f"msg_{uuid4().hex}"
    response = {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "model": prepared.model,
        "output": [],
        "store": False,
        "error": None,
        "incomplete_details": None,
    }
    item = {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "status": "in_progress",
        "content": [],
    }
    part = {"type": "output_text", "text": "", "annotations": []}

    async def content():
        sequence = 0
        text = ""

        def emit(kind, **fields):
            nonlocal sequence
            result = sse({"type": kind, "sequence_number": sequence, **fields}, kind)
            sequence += 1
            return result

        ref = {"item_id": message_id, "output_index": 0, "content_index": 0}
        try:
            async with aclosing(events):
                yield emit("response.created", response=response)
                yield emit("response.in_progress", response=response)
                yield emit("response.output_item.added", output_index=0, item=item)
                yield emit("response.content_part.added", **ref, part=part)
                async for event in events:
                    if "delta" in event:
                        delta = event["delta"].get("content", "")
                        if delta:
                            text += delta
                            yield emit("response.output_text.delta", **ref, delta=delta)
                    else:
                        packet = event["done"]
                        part["text"] = text
                        item.update(status="completed", content=[part])
                        usage = packet["usage"]
                        incomplete = packet["choices"][0]["finish_reason"] == "length"
                        response.update(
                            status="incomplete" if incomplete else "completed",
                            output=[item],
                            usage={
                                "input_tokens": usage["prompt_tokens"],
                                "output_tokens": usage["completion_tokens"],
                                "total_tokens": usage["total_tokens"],
                            },
                        )
                        if incomplete:
                            response["incomplete_details"] = {"reason": "max_output_tokens"}
                        yield emit("response.output_text.done", **ref, text=text)
                        yield emit("response.content_part.done", **ref, part=part)
                        yield emit("response.output_item.done", output_index=0, item=item)
                        yield emit(
                            "response.incomplete" if incomplete else "response.completed",
                            response=response,
                        )
        except Exception as exc:
            log_stream_failure(exc, model=prepared.model, endpoint="/v1/responses")
            response.update(status="failed", error=stream_error(exc))
            yield emit("response.failed", response=response)
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()

    return StreamingResponse(
        content(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(upstream.aclose),
    )
