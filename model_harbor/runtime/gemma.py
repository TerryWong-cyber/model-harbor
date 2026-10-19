"""Gemma 4 text protocol, shared by the GPU runtime and the CPU-only gateway.

Format reference: google/gemma-4-26B-A4B-it's canonical chat_template.jinja.
Tool calls are withheld until their closing delimiter and arguments are valid.
"""

import json
import math
import re

from fastapi import HTTPException

STRING = '<|"|>'
THOUGHT = "<|channel>thought\n"
CHANNEL_END = "<channel|>"
TOOL_START = "<|tool_call>"
TOOL_END = "<tool_call|>"


class ArgumentReader:
    """Read native Gemma objects, arrays, strings and JSON scalar values."""

    def __init__(self, text):
        self.text = text
        self.position = 0

    def whitespace(self):
        while self.position < len(self.text) and self.text[self.position].isspace():
            self.position += 1

    def take(self, token):
        self.whitespace()
        if self.text.startswith(token, self.position):
            self.position += len(token)
            return True
        return False

    def value(self, depth=0):
        self.whitespace()
        if depth > 64 or self.position >= len(self.text):
            raise ValueError("Missing or deeply nested argument")
        if self.take(STRING):
            end = self.text.find(STRING, self.position)
            if end < 0:
                raise ValueError("Unclosed argument string")
            value = self.text[self.position : end]
            self.position = end + len(STRING)
            return value
        if self.text[self.position] == '"':
            value, size = json.JSONDecoder().raw_decode(self.text[self.position :])
            self.position += size
            return value
        if self.take("{"):
            result = {}
            if self.take("}"):
                return result
            while True:
                self.whitespace()
                if self.text.startswith(STRING, self.position) or self.text.startswith(
                    '"', self.position
                ):
                    key = self.value(depth + 1)
                else:
                    match = re.match(r"[^\s:{}\[\],]+", self.text[self.position :])
                    if not match:
                        raise ValueError("Invalid argument key")
                    key = match[0]
                    self.position += len(key)
                if key in result or not self.take(":"):
                    raise ValueError("Duplicate key or missing colon")
                result[key] = self.value(depth + 1)
                if self.take("}"):
                    return result
                if not self.take(","):
                    raise ValueError("Missing object separator")
        if self.take("["):
            result = []
            if self.take("]"):
                return result
            while True:
                result.append(self.value(depth + 1))
                if self.take("]"):
                    return result
                if not self.take(","):
                    raise ValueError("Missing array separator")
        start = self.position
        while self.position < len(self.text) and self.text[self.position] not in ",}]":
            self.position += 1
        raw = self.text[start : self.position].strip()
        if not raw or "<|" in raw or "|>" in raw:
            raise ValueError("Invalid argument value")
        if raw in {"true", "false", "null"} or re.fullmatch(
            r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", raw
        ):
            value = json.loads(raw)
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Non-finite argument number")
            return value
        return raw


def parse_tool_call(text):
    match = re.match(r"\s*call:([A-Za-z0-9_.:-]+)\s*", text)
    if not match:
        raise ValueError("Missing function name")
    reader = ArgumentReader(text[match.end() :])
    arguments = reader.value()
    reader.whitespace()
    if not isinstance(arguments, dict) or reader.position != len(reader.text):
        raise ValueError("Invalid function arguments")
    return {"name": match[1], "arguments": arguments}


class ToolScanner:
    """Scan each new character once, retaining quote state across chunks."""

    def __init__(self):
        self.position = 0
        self.quote = None
        self.escaped = False

    def end(self, text):
        while self.position < len(text):
            position = self.position
            if self.quote == STRING:
                end = text.find(STRING, position)
                if end < 0:
                    self.position = max(position, len(text) - len(STRING) + 1)
                    return -1
                self.position = end + len(STRING)
                self.quote = None
            elif self.quote == '"':
                char = text[position]
                if self.escaped:
                    self.escaped = False
                elif char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.quote = None
                self.position += 1
            elif text.startswith(TOOL_END, position):
                return position
            elif text.startswith(STRING, position):
                self.quote = STRING
                self.position += len(STRING)
            elif len(text) - position < len(TOOL_END) and (
                STRING.startswith(text[position:]) or TOOL_END.startswith(text[position:])
            ):
                return -1
            elif text[position] == '"':
                self.quote = '"'
                self.position += 1
            else:
                self.position += 1
        return -1


class GemmaIncrementalParser:
    markers = (
        THOUGHT,
        CHANNEL_END,
        TOOL_START,
        TOOL_END,
        "<turn|>",
        "<eos>",
        "<|tool_response>",
        "<|channel>",
        "<|turn>",
        "<|think|>",
        "<|tool>",
        "<tool|>",
        "<tool_response|>",
        STRING,
    )

    def __init__(self, thinking=False, reasoning_in_prompt=False):
        self.thinking = thinking
        self.channel = "reasoning_content" if reasoning_in_prompt else "content"
        self.in_reasoning = reasoning_in_prompt
        self.reasoned = reasoning_in_prompt
        self.in_tool = False
        self.ended = False
        self.buffer = ""
        self.tool_count = 0
        self.tool_scanner = None

    def feed(self, text, final=False):
        self.buffer += text
        events = []
        while self.buffer:
            if self.in_tool:
                end = self.tool_scanner.end(self.buffer)
                if end < 0:
                    if final:
                        raise HTTPException(502, "Incomplete Gemma tool call")
                    break
                try:
                    call = parse_tool_call(self.buffer[:end])
                except (ValueError, RecursionError) as exc:
                    raise HTTPException(502, "Malformed Gemma tool call") from exc
                self.buffer = self.buffer[end + len(TOOL_END) :]
                self.in_tool = False
                self.tool_count += 1
                events.append(("tool", call))
                continue
            matches = [(self.buffer.find(m), m) for m in self.markers if m in self.buffer]
            if matches:
                # THOUGHT and its shorter channel prefix start at the same position.
                position, marker = min(matches, key=lambda item: (item[0], -len(item[1])))
                if (
                    marker == "<|channel>"
                    and not final
                    and THOUGHT.startswith(self.buffer[position:])
                ):
                    if position:
                        events.append((self.channel, self.buffer[:position]))
                        self.buffer = self.buffer[position:]
                    break
                if position:
                    if self.ended and self.buffer[:position].strip():
                        raise HTTPException(502, "Unexpected Gemma output after turn end")
                    if not self.ended:
                        events.append((self.channel, self.buffer[:position]))
                self.buffer = self.buffer[position + len(marker) :]
                if marker == THOUGHT:
                    if not self.thinking or self.reasoned or self.ended:
                        raise HTTPException(502, "Unexpected Gemma reasoning block")
                    self.reasoned = self.in_reasoning = True
                    self.channel = "reasoning_content"
                elif marker == CHANNEL_END:
                    if not self.in_reasoning:
                        raise HTTPException(502, "Unexpected Gemma reasoning delimiter")
                    self.in_reasoning = False
                    self.channel = "content"
                elif marker == TOOL_START:
                    if self.in_reasoning or self.ended:
                        raise HTTPException(502, "Unexpected Gemma tool call")
                    self.in_tool = True
                    self.tool_scanner = ToolScanner()
                elif marker in {"<turn|>", "<eos>", "<|tool_response>"}:
                    if self.in_reasoning or (marker == "<|tool_response>" and not self.tool_count):
                        raise HTTPException(502, "Unexpected Gemma turn end")
                    self.ended = True
                else:
                    raise HTTPException(502, "Unexpected Gemma protocol delimiter")
                continue
            keep = 0
            for marker in self.markers:
                for size in range(1, len(marker)):
                    if self.buffer.endswith(marker[:size]):
                        keep = max(keep, size)
            if final:
                if keep >= 2:
                    raise HTTPException(502, "Incomplete Gemma protocol delimiter")
                keep = 0
            safe = self.buffer[:-keep] if keep else self.buffer
            if safe:
                if self.ended and safe.strip():
                    raise HTTPException(502, "Unexpected Gemma output after turn end")
                if not self.ended:
                    events.append((self.channel, safe))
            self.buffer = self.buffer[-keep:] if keep else ""
            break
        if final and (self.in_tool or self.in_reasoning or self.buffer):
            raise HTTPException(502, "Incomplete Gemma response")
        return events


def parse_gemma_output(raw, thinking=False, reasoning_in_prompt=False):
    parser = GemmaIncrementalParser(thinking, reasoning_in_prompt)
    events = parser.feed(raw, final=True)
    reasoning = "".join(value for channel, value in events if channel == "reasoning_content")
    content = "".join(value for channel, value in events if channel == "content")
    calls = [value for channel, value in events if channel == "tool"]
    return reasoning.strip(), content.strip(), calls
