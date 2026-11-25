"""Model protocol delimiter matching and Qwen chat output parsing."""

from __future__ import annotations

import html
import json
import re
from typing import Any

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>",
    flags=re.DOTALL,
)
_QWEN35_FUNCTION_RE = re.compile(
    r"<function=([A-Za-z0-9_.:-]+)>\s*(.*?)\s*</function>",
    flags=re.DOTALL,
)
_QWEN35_PARAMETER_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.:-]+)>\s*(.*?)\s*</parameter>",
    flags=re.DOTALL,
)


class MarkerMatcher:
    """Find full delimiters and hold back unfinished delimiters across chunks."""

    def __init__(self, markers: tuple[str, ...]):
        # Longer alternatives win when one marker starts with another.
        ordered = sorted(markers, key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(marker) for marker in ordered))
        self._prefixes = {marker[:size] for marker in markers for size in range(1, len(marker))}
        self._max_prefix = len(ordered[0]) - 1

    def search(self, text: str) -> re.Match[str] | None:
        return self._pattern.search(text)

    def partial_suffix_length(self, text: str) -> int:
        for size in range(min(len(text), self._max_prefix), 0, -1):
            if text[-size:] in self._prefixes:
                return size
        return 0


def _coerce_qwen35_parameter(value: str) -> Any:
    """Convert Qwen3.5 XML parameter scalars to JSON-compatible values."""

    cleaned = html.unescape(value.strip())
    lowered = cleaned.casefold()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return cleaned


def _parse_json_call(payload: str) -> dict[str, Any] | None:
    try:
        call = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict):
        return None

    name = call.get("name")
    arguments = call.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        return None
    return {"name": name, "arguments": arguments}


def _parse_qwen35_xml_call(payload: str) -> dict[str, Any] | None:
    function_match = _QWEN35_FUNCTION_RE.fullmatch(payload.strip())
    if function_match is None:
        return None

    name, parameter_block = function_match.groups()
    parameter_matches = list(_QWEN35_PARAMETER_RE.finditer(parameter_block))
    if _QWEN35_PARAMETER_RE.sub("", parameter_block).strip():
        return None

    arguments: dict[str, Any] = {}
    for match in parameter_matches:
        parameter_name, raw_value = match.groups()
        if parameter_name in arguments:
            return None
        arguments[parameter_name] = _coerce_qwen35_parameter(raw_value)
    return {"name": name, "arguments": arguments}


def parse_qwen_tool_calls(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Return user-facing text and parsed Hermes JSON or Qwen3.5 XML calls."""

    tool_calls: list[dict[str, Any]] = []

    def replace_tool_call(match: re.Match[str]) -> str:
        payload = match.group(1).strip()
        call = _parse_json_call(payload) or _parse_qwen35_xml_call(payload)
        if call is None:
            return match.group(0)
        tool_calls.append(call)
        return ""

    parsed_text = _TOOL_CALL_RE.sub(replace_tool_call, raw_text).strip()
    return parsed_text, tool_calls


def split_qwen_reasoning(
    raw_text: str,
    *,
    enable_thinking: bool,
) -> tuple[str, str, str]:
    """Separate Qwen thinking content from the user-facing final answer.

    The chat template may already place ``<think>`` at the end of the prompt,
    so generated text is allowed to contain only the closing ``</think>``
    delimiter. Splitting at the last closing delimiter also avoids exposing a
    partial reasoning trace as a final answer.
    """

    cleaned = raw_text.strip()
    if not enable_thinking:
        return "", cleaned, "disabled"

    reasoning_block, delimiter, final_text = cleaned.rpartition("</think>")
    if not delimiter:
        reasoning = cleaned.removeprefix("<think>").strip()
        return reasoning, "", "missing_end_tag"

    reasoning = reasoning_block.rsplit("<think>", 1)[-1].strip()
    final_text = final_text.strip()
    if not final_text:
        return reasoning, "", "missing_final_answer"
    return reasoning, final_text, "parsed"
