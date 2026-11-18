import argparse
import json
import logging
import os

from pydantic import ValidationError

from .runtime.config import EngineSpec


def build_parser():
    parser = argparse.ArgumentParser(prog="model-harbor")
    commands = parser.add_subparsers(dest="command", required=True)
    gateway = commands.add_parser("serve", help="Start the MaaS gateway")
    gateway.add_argument("--host", default=None)
    gateway.add_argument("--port", type=int, default=None)
    engine = commands.add_parser("engine", help="Start one foreground model engine")
    engine.add_argument("--config-json", help=argparse.SUPPRESS)
    engine.add_argument("--name", default="qwen-local")
    engine.add_argument("--model-path")
    engine.add_argument(
        "--capability", choices=["chat", "embedding", "rerank", "decision"], default="chat"
    )
    engine.add_argument("--embedding-model", help="Known embedding model name for input formatting")
    engine.add_argument("--model-family", choices=["auto", "qwen", "gemma4"], default="auto")
    engine.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
    engine.add_argument("--port", type=int, help="Default: 5091 for decision, 5058 otherwise")
    engine.add_argument("--gpu-id", default="0")
    engine.add_argument(
        "--gpu-util",
        "--gpu-memory-utilization",
        dest="gpu_memory_utilization",
        type=float,
        default=0.9,
    )
    engine.add_argument("--tensor-parallel-size", type=int, default=1)
    engine.add_argument("--pipeline-parallel-size", type=int, default=1)
    engine.add_argument("--max-model-len", type=int, default=64000)
    engine.add_argument("--max-num-seqs", type=int, default=256)
    engine.add_argument("--max-num-batched-tokens", type=int)
    engine.add_argument("--max-images-per-prompt", type=int, default=10)
    engine.add_argument("--quantization")
    engine.add_argument("--dtype", default="auto")
    engine.add_argument("--trust-remote-code", action="store_true")
    engine.add_argument("--enforce-eager", action="store_true")
    engine.add_argument(
        "--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True
    )
    engine.add_argument(
        "--processor-mode", choices=["auto", "processor", "tokenizer"], default="auto"
    )
    engine.add_argument("--startup-timeout-seconds", type=float, default=900)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    import uvicorn

    if args.command == "serve":
        from .app import create_app
        from .config import Settings

        settings = Settings()
        overrides = {
            key: value
            for key, value in {"host": args.host, "port": args.port}.items()
            if value is not None
        }
        settings = Settings.model_validate({**settings.model_dump(), **overrides})
        uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
        return
    data = vars(args).copy()
    data.pop("command")
    config = data.pop("config_json")
    if data.get("port") is None:
        data.pop("port", None)
    if config:
        try:
            data = json.loads(config)
        except ValueError:
            parser.error("Invalid config JSON")
    try:
        spec = EngineSpec.model_validate(data).resolve_path()
    except (ValidationError, ValueError, OSError) as exc:
        parser.error(str(exc))
    os.environ["CUDA_VISIBLE_DEVICES"] = spec.gpu_id
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if spec.capability == "decision":
        from .runtime.decision import create_decision_app

        uvicorn.run(create_decision_app(spec), host=spec.host, port=spec.port)
        return
    if spec.capability != "chat":
        from .runtime.pooling import launch_pooling

        launch_pooling(spec)
        return
    from .runtime.server import create_engine_app

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_engine_app(spec), host=spec.host, port=spec.port)
