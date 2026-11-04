"""Supported embedding model metadata and input formatting rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

InputType = Literal["raw", "query", "document"]


@dataclass(frozen=True)
class ModelSpec:
    """Deployment metadata for one public model name."""

    name: str
    model_id: str
    family: str
    port: int
    dimensions: int
    max_model_len: int
    aliases: tuple[str, ...] = ()
    default_dtype: str = "auto"


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="qwen3-embedding-8b",
        model_id="Qwen/Qwen3-Embedding-8B",
        family="qwen3",
        port=5071,
        dimensions=4096,
        max_model_len=32768,
        aliases=("qwen3-embedding-8b",),
    ),
    ModelSpec(
        name="qwen3-embedding-4b",
        model_id="Qwen/Qwen3-Embedding-4B",
        family="qwen3",
        port=5072,
        dimensions=2560,
        max_model_len=32768,
        aliases=("qwen3-embedding-4b",),
    ),
    ModelSpec(
        # Qwen does not publish a text-only Qwen3-Embedding-2B checkpoint.  The
        # official 2B embedding checkpoint is the multimodal Qwen3-VL model,
        # which also supports text-only inputs through /v1/embeddings.
        name="qwen3-embedding-2b",
        model_id="Qwen/Qwen3-VL-Embedding-2B",
        family="qwen3-vl",
        port=5073,
        dimensions=2048,
        max_model_len=32768,
        aliases=("qwen3-vl-embedding-2b",),
    ),
    ModelSpec(
        name="qwen3-embedding-0.6b",
        model_id="Qwen/Qwen3-Embedding-0.6B",
        family="qwen3",
        port=5074,
        dimensions=1024,
        max_model_len=32768,
        aliases=("qwen3-embedding-06b", "qwen3-embedding-600m"),
    ),
    ModelSpec(
        name="embeddinggemma-300m",
        model_id="google/embeddinggemma-300m",
        family="embeddinggemma",
        port=5075,
        dimensions=768,
        max_model_len=2048,
        aliases=("embedding-gemma-300m",),
        default_dtype="bfloat16",
    ),
    ModelSpec(
        name="bge-m3",
        model_id="BAAI/bge-m3",
        family="bge-m3",
        port=5076,
        dimensions=1024,
        max_model_len=8192,
        aliases=("baai/bge-m3",),
    ),
)


def _key(value: str) -> str:
    return value.strip().lower()


_MODEL_INDEX: dict[str, ModelSpec] = {}
for _spec in MODEL_SPECS:
    for _name in (_spec.name, _spec.model_id, *_spec.aliases):
        _MODEL_INDEX[_key(_name)] = _spec


def supported_model_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in MODEL_SPECS)


def get_model_spec(model: str) -> ModelSpec:
    """Resolve a canonical name, Hugging Face id, or documented alias."""

    try:
        return _MODEL_INDEX[_key(model)]
    except KeyError as exc:
        supported = ", ".join(supported_model_names())
        raise ValueError(
            f"Unsupported embedding model {model!r}; choose one of: {supported}"
        ) from exc


def infer_model_spec(model_path: str) -> ModelSpec:
    """Infer a registered model from a conventional local directory name."""

    normalized_path = model_path.rstrip("/\\")
    basename = normalized_path.replace("\\", "/").rsplit("/", 1)[-1]
    for candidate in (model_path, basename):
        try:
            return get_model_spec(candidate)
        except ValueError:
            pass
    raise ValueError(
        f"Cannot infer a supported model from model-path {model_path!r}; "
        "use a conventional model directory name or also pass --model"
    )


def default_routes(host: str = "127.0.0.1") -> dict[str, str]:
    return {spec.name: f"http://{host}:{spec.port}" for spec in MODEL_SPECS}


def validate_embedding_input(value: Any) -> None:
    """Validate the input shapes accepted by OpenAI's embeddings endpoint."""

    if isinstance(value, str):
        if not value:
            raise ValueError("input must not be empty")
        return
    if not isinstance(value, list) or not value:
        raise ValueError("input must be a non-empty string or list")

    if all(isinstance(item, str) for item in value):
        if any(not item for item in value):
            raise ValueError("input strings must not be empty")
        return
    if all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        return
    if all(
        isinstance(item, list)
        and item
        and all(isinstance(token, int) and not isinstance(token, bool) for token in item)
        for item in value
    ):
        return
    raise ValueError("input must contain only strings, token ids, or token-id arrays")


def format_embedding_input(
    value: Any,
    spec: ModelSpec,
    input_type: InputType = "raw",
    instruction: str | None = None,
    title: str | None = None,
) -> Any:
    """Apply model-recommended query/document prefixes to text inputs.

    Token-id inputs cannot be prefixed and are therefore accepted only in raw
    mode.  The shape of the input is preserved.
    """

    validate_embedding_input(value)
    if input_type == "raw":
        return value

    is_single = isinstance(value, str)
    if is_single:
        texts: Sequence[str] = [value]
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        texts = value
    else:
        raise ValueError("input_type=query/document requires string input, not token ids")

    formatted = [
        _format_text(text, spec, input_type=input_type, instruction=instruction, title=title)
        for text in texts
    ]
    return formatted[0] if is_single else formatted


def _format_text(
    text: str,
    spec: ModelSpec,
    input_type: InputType,
    instruction: str | None,
    title: str | None,
) -> str:
    if input_type == "document":
        if spec.family == "embeddinggemma":
            return f"title: {title or 'none'} | text: {text}"
        return text

    if spec.family in {"qwen3", "qwen3-vl"}:
        task = (
            instruction
            or "Given a web search query, retrieve relevant passages that answer the query"
        )
        return f"Instruct: {task}\nQuery:{text}"
    if spec.family == "embeddinggemma":
        task = instruction or "search result"
        return f"task: {task} | query: {text}"
    return text
