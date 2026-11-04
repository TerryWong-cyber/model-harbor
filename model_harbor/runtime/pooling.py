"""Launch a vLLM pooling server in the current process."""

import json
import os
import sys
from pathlib import Path

from .config import EngineSpec


def pooling_command(spec: EngineSpec, token: str = "") -> list[str]:
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        spec.model_path,
        "--runner",
        "pooling",
        "--served-model-name",
        spec.name,
        "--host",
        spec.host,
        "--port",
        str(spec.port),
        "--tensor-parallel-size",
        str(spec.tensor_parallel_size),
        "--pipeline-parallel-size",
        str(spec.pipeline_parallel_size),
        "--gpu-memory-utilization",
        str(spec.gpu_memory_utilization),
        "--max-model-len",
        str(spec.max_model_len),
        "--max-num-seqs",
        str(spec.max_num_seqs),
        "--dtype",
        spec.dtype,
    ]
    if spec.max_num_batched_tokens is not None:
        command.extend(["--max-num-batched-tokens", str(spec.max_num_batched_tokens)])
    if spec.quantization:
        command.extend(["--quantization", spec.quantization])
    if spec.trust_remote_code:
        command.append("--trust-remote-code")
    if spec.enforce_eager:
        command.append("--enforce-eager")
    if spec.capability == "rerank":
        overrides = {
            "architectures": ["Qwen3ForSequenceClassification"],
            "classifier_from_token": ["no", "yes"],
            "is_original_qwen3_reranker": True,
        }
        command.extend(
            [
                "--hf-overrides",
                json.dumps(overrides, separators=(",", ":")),
                "--chat-template",
                str(Path(__file__).with_name("qwen3_reranker.jinja")),
            ]
        )
    if token:
        command.extend(["--api-key", token])
    return command


def launch_pooling(spec: EngineSpec):
    command = pooling_command(spec, os.environ.get("HARBOR_ENGINE_TOKEN", ""))
    os.execvpe(command[0], command, os.environ.copy())
