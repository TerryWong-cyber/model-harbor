import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..config import Capability


class EngineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/-]*$")
    capability: Capability = "chat"
    embedding_model: str | None = None
    model_path: str = Field(min_length=1, max_length=4096)
    host: Literal["127.0.0.1", "0.0.0.0"] = "127.0.0.1"
    port: int = Field(5058, ge=1, le=65535)
    gpu_id: str = Field("0", pattern=r"^(?:\d+|GPU-[A-Za-z0-9-]+)(?:,(?:\d+|GPU-[A-Za-z0-9-]+))*$")
    gpu_memory_utilization: float = Field(0.9, gt=0, le=1)
    tensor_parallel_size: int = Field(1, ge=1)
    pipeline_parallel_size: int = Field(1, ge=1)
    max_model_len: int = Field(64000, ge=1)
    max_num_seqs: int = Field(256, ge=1)
    max_num_batched_tokens: int | None = Field(None, ge=1)
    quantization: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]+$")
    dtype: Literal["auto", "half", "float16", "bfloat16", "float", "float32"] = "auto"
    trust_remote_code: bool = False
    enforce_eager: bool = False
    enable_prefix_caching: bool = True
    max_images_per_prompt: int = Field(10, ge=0)
    processor_mode: Literal["auto", "processor", "tokenizer"] = "auto"
    model_family: Literal["auto", "qwen", "gemma4"] = "auto"
    startup_timeout_seconds: float = Field(900, gt=0)

    @model_validator(mode="before")
    @classmethod
    def decision_default_port(cls, data):
        if isinstance(data, dict) and data.get("capability") == "decision" and "port" not in data:
            return {**data, "port": 5091}
        return data

    @model_validator(mode="after")
    def validate_parallelism(self):
        gpu_count = len(self.gpu_id.split(","))
        if self.tensor_parallel_size * self.pipeline_parallel_size > gpu_count:
            raise ValueError("Parallel workers exceed the number of visible GPU IDs")
        if self.capability == "decision":
            if gpu_count != 1:
                raise ValueError("Decision engines require a single GPU")
            if self.quantization is not None:
                raise ValueError("Decision engines do not support quantization")
            if not self.trust_remote_code:
                raise ValueError("LiquidAI decision engines require trust_remote_code=True")
        return self

    def resolve_path(self, roots: list[str] | None = None):
        path = Path(self.model_path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError("model_path must be an existing local model directory")
        if roots and not any(
            path.is_relative_to(Path(root).expanduser().resolve()) for root in roots
        ):
            raise ValueError("model_path is outside the allowed model roots")
        return self.model_copy(update={"model_path": str(path)})

    def engine_args(self) -> dict:
        args = {
            "model": self.model_path,
            "tensor_parallel_size": self.tensor_parallel_size,
            "pipeline_parallel_size": self.pipeline_parallel_size,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "dtype": self.dtype,
            "trust_remote_code": self.trust_remote_code,
            "enforce_eager": self.enforce_eager,
            "enable_prefix_caching": self.enable_prefix_caching,
        }
        if self.max_images_per_prompt and self.processor_mode != "tokenizer":
            args["limit_mm_per_prompt"] = {"image": self.max_images_per_prompt}
        if self.quantization is not None:
            args["quantization"] = self.quantization
        if self.max_num_batched_tokens is not None:
            args["max_num_batched_tokens"] = self.max_num_batched_tokens
        return args

    def resolve_model_family(self) -> str:
        if self.model_family != "auto":
            return self.model_family
        config_path = Path(self.model_path) / "config.json"
        if not config_path.is_file():
            return "qwen"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        architectures = config.get("architectures") or []
        if config.get("model_type") in {"gemma4", "gemma4_text"} or any(
            isinstance(architecture, str) and architecture.startswith("Gemma4")
            for architecture in architectures
        ):
            return "gemma4"
        return "qwen"
