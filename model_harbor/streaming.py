"""Incremental model markup parsing and public SSE encoders."""

import json
import time
from contextlib import aclosing
from uuid import uuid4

import anyio
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from .chat import format_completion, format_tool_call, prepare
from .observability import log_inference_failure, request_context
from .responses import finish_response, new_response
from .runtime.gemma import GemmaIncrementalParser
from .runtime.parsing import MarkerMatcher, parse_qwen_tool_calls


class IncrementalParser:
    markers = ("<think>", "</think>", "<tool_call>")
    matcher = MarkerMatcher(markers)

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
            match = self.matcher.search(self.buffer)
            if match:
                position, marker = match.start(), match.group()
                if position:
                    events.append((self.channel, self.buffer[:position]))
                self.buffer = self.buffer[match.end() :]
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
            keep = 0 if final else self.matcher.partial_suffix_length(self.buffer)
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


async def decoded_events(body, prepared, upstream, first):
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
    seen_text, seen_calls = [], []

    def convert(items):
        for channel, value in items:
            if channel == "tool":
                if value["name"] not in offered:
                    raise HTTPException(502, "Model selected an unavailable tool")
                call = {"index": len(seen_calls), **format_tool_call(value)}
                seen_calls.append(value)
                yield {"tool_calls": [call]}
            elif channel == "content":
                seen_text.append(value)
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
                text = "".join(seen_text)
                final_text = result.get("parsed_text", result.get("raw_text", ""))
                if text.strip() != final_text.strip() or seen_calls != (
                    result.get("tool_calls") or []
                ):
                    raise HTTPException(502, "Engine stream and final result disagree")
                if body.response_format:
                    text = packet["choices"][0]["message"]["content"] or ""
                    if text:
                        yield {"delta": {"content": text}}
                yield {"done": packet, "text": text}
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
    return prepared, upstream, decoded_events(body, prepared, upstream, first)


def stream_error(exc):
    return {
        "message": exc.detail if isinstance(exc, HTTPException) else "Model stream failed",
        "type": "server_error",
        "code": "stream_error",
        "request_id": (request_context.get() or {}).get("request_id"),
    }


def sse_response(content, upstream):
    return StreamingResponse(
        content,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(upstream.aclose),
    )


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
            log_inference_failure(
                "stream_failed", exc, model=prepared.model, endpoint="/v1/chat/completions"
            )
            yield sse({"error": stream_error(exc)})
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()
        yield "data: [DONE]\n\n"

    return sse_response(content(), upstream)


async def responses_response(body, engine):
    prepared, upstream, events = await open_events(body, engine)
    response = new_response(prepared.model, int(time.time()))
    message_id = f"msg_{uuid4().hex}"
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
                            yield emit("response.output_text.delta", **ref, delta=delta)
                    else:
                        text = event["text"]
                        finished = finish_response(
                            response, event["done"], message_id=message_id, text=text
                        )
                        finished_item = finished["output"][0]
                        yield emit("response.output_text.done", **ref, text=text)
                        yield emit(
                            "response.content_part.done", **ref, part=finished_item["content"][0]
                        )
                        yield emit("response.output_item.done", output_index=0, item=finished_item)
                        yield emit(f"response.{finished['status']}", response=finished)
        except Exception as exc:
            log_inference_failure(
                "stream_failed", exc, model=prepared.model, endpoint="/v1/responses"
            )
            response.update(status="failed", error=stream_error(exc))
            yield emit("response.failed", response=response)
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()

    return sse_response(content(), upstream)
