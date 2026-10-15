from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @model_validator(mode="after")
    def valid_content(self):
        if self.content is None and not (self.role == "assistant" and self.tool_calls):
            raise ValueError("content is required except for assistant tool calls")
        if isinstance(self.content, list):
            for item in self.content:
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    continue
                if (
                    item.get("type") == "image_url"
                    and isinstance(item.get("image_url"), dict)
                    and isinstance(item["image_url"].get("url"), str)
                ):
                    continue
                raise ValueError("content items must be text or image_url")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("tool messages require tool_call_id")
        return self


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_usage: bool = False


class ChatRequest(BaseModel):
    # Reject unsupported controls instead of silently pretending to honor them.
    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float = Field(0.9, ge=0, le=2)
    top_p: float = Field(1, gt=0, le=1)
    top_k: int = Field(20, ge=-1)
    max_tokens: int = Field(4096, ge=1)
    presence_penalty: float = Field(1.5, ge=-2, le=2)
    repetition_penalty: float = Field(1, gt=0)
    seed: int | None = None
    enable_thinking: bool | None = None
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    tools: list[dict[str, Any]] = Field(default_factory=list)
    tool_choice: str | dict[str, Any] = "auto"
    response_format: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_options(self):
        if isinstance(self.tool_choice, str) and self.tool_choice not in {
            "auto",
            "none",
            "required",
        }:
            raise ValueError("Unsupported tool_choice")
        for tool in self.tools:
            if (
                tool.get("type") != "function"
                or not isinstance(tool.get("function"), dict)
                or not isinstance(tool["function"].get("name"), str)
            ):
                raise ValueError("Expected function tools with a name")
        if self.tool_choice == "required" and not self.tools:
            raise ValueError("tool_choice=required needs tools")
        allowed = {"enable_thinking", "chat_template_kwargs"}
        if set(self.extra_body) - allowed or set(self.chat_template_kwargs) - {"enable_thinking"}:
            raise ValueError("Only enable_thinking is supported in extra_body/chat_template_kwargs")
        nested = self.extra_body.get("chat_template_kwargs", {})
        if not isinstance(nested, dict) or set(nested) - {"enable_thinking"}:
            raise ValueError("Invalid extra_body.chat_template_kwargs")
        for options in (self.extra_body, self.chat_template_kwargs, nested):
            if "enable_thinking" in options and not isinstance(options["enable_thinking"], bool):
                raise ValueError("enable_thinking must be a boolean")
        for message in self.messages:
            for call in message.tool_calls or []:
                function = call.get("function")
                if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                    raise ValueError("Invalid assistant tool call")
        return self


class SamplingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    max_new_tokens: int = Field(256, ge=1)
    top_p: float = Field(0.8, gt=0, le=1)
    temperature: float = Field(0.7, ge=0, le=2)


class BatchRequest(SamplingRequest):
    system_prompt: str | None = "You are a helpful assistant."
    user_prompt: str = Field(min_length=1)
    image_base64_list: list[str] | None = None


class TranslateRequest(SamplingRequest):
    translate_prompt: str = Field(min_length=1)
    texts_to_translate: list[str] = Field(min_length=1)
    max_new_tokens: int = Field(4096, ge=1)
    top_k: int = Field(50, ge=-1)
    temperature: float = Field(0.1, ge=0, le=2)
    repetition_penalty: float = Field(1.1, gt=0)
    do_sample: bool = False
    batch_size: int = Field(1, ge=1)
    # Retain historical defaults, reject unsupported beam-search settings.
    num_beams: Literal[1] = 1
    diversity_penalty: Literal[0.0] = 0.0


class ResponsesRequest(BaseModel):
    """Stateless Responses subset; unsupported fields are rejected."""

    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    max_output_tokens: int = Field(4096, ge=1)
    temperature: float = Field(0.9, ge=0, le=2)
    top_p: float = Field(1, gt=0, le=1)
    stream: bool = False
    store: Literal[False] = False
