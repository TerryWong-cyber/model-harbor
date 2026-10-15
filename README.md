# Model Harbor

本地 MaaS（Model as a Service）服务，包含网关、vLLM 引擎和本机模型进程管理。由 `qwen3_server.py`、`qwen3_vllm_engine.py` 和 `qwen_tool_calls.py` 迁移重构，原项目文件保持不变。

```text
外部调用方 / n8n / LangChain
        ↓ HTTP / SSE + 可选推理 API Key
Model Harbor 网关 :5057
        ├─ /v1/chat/completions、/v1/responses
        ├─ 旧批量 / 翻译接口
        └─ /admin/engines → 启动、监控、停止本机引擎子进程
        ↓ 模型路由 / 连接复用 / 并发限制
独立 vLLM 引擎 :5058 / :5059 / ...
        /internal/generate /internal/generate_stream
```

普通网关不需要安装 GPU 依赖；运行模型的环境需要兼容的 Linux、GPU、CUDA 和 vLLM。模型权重不包含在仓库内。当前内部适配器支持 Qwen 风格的聊天模板、thinking 和工具标记；不会自动适配任意模型的专有输出格式。

## 安装与启动网关

Python 3.11+，在项目根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
python -m model_harbor serve
```

也支持 `model-harbor serve --host 127.0.0.1 --port 5057`、`python main.py` 和 `uvicorn main:app --host 127.0.0.1 --port 5057`。监听地址由入口的命令行参数优先控制。API 文档为 `/docs`，OpenAPI 为 `/openapi.json`。

在运行模型的 Linux/CUDA 环境安装 GPU 可选依赖：

```bash
pip install -e '.[gpu]'
```

也可在已有且与 CUDA/模型版本兼容的 vLLM 环境中安装本项目。vLLM/Transformers 的版本需要支持实际模型架构；尤其新模型不能仅凭目录名称判断兼容性。当前 macOS 开发环境只验证了模拟引擎，不代表 GPU 加载已验证。

## 方式一：命令行启动模型

启动一个独立、前台运行的模型引擎：

```bash
python -m model_harbor engine \
  --name qwen-local \
  --model-path /data/models/Qwen3-VL-8B-Instruct \
  --port 5058 \
  --gpu-id 0 \
  --gpu-util 0.9 \
  --max-model-len 64000
```

兼容原参数 `--model-path`、`--port`、`--gpu-id`、`--gpu-util`、`--quantization`、`--max-model-len`。新入口也可以使用 `model-harbor engine ...`。GPU 可见设备在导入 vLLM/torch 前设置，不再强制旧的 `VLLM_USE_V1=0`。

多 GPU / 量化示例：

```bash
model-harbor engine \
  --name qwen-large --model-path /data/models/Qwen-Large \
  --port 5060 --gpu-id 0,1 --tensor-parallel-size 2 \
  --quantization fp8 --dtype bfloat16 --max-model-len 32768 \
  --max-num-seqs 64 --max-num-batched-tokens 8192
```

量化参数现在真正传入 `AsyncEngineArgs`，不再被注释忽略；具体量化格式必须与权重/硬件匹配。完整参数见 `python -m model_harbor engine --help`。

| 参数 | 默认值 / 用途 |
| --- | --- |
| `--name` | `qwen-local`，模型标识 |
| `--model-path` | 必填，本机模型目录；不接受自动下载的模型仓库 ID |
| `--host` / `--port` | `127.0.0.1` / `5058` |
| `--gpu-id` | `0`，多 GPU 用逗号分隔；也支持 GPU UUID |
| `--gpu-util` | `0.9` |
| `--tensor-parallel-size` / `--pipeline-parallel-size` | `1` / `1`，并行 worker 总数不能超过指定 GPU 数 |
| `--quantization` / `--dtype` | 不覆盖权重量化配置 / `auto` |
| `--max-model-len` | `64000` |
| `--max-num-seqs` | `256` |
| `--max-num-batched-tokens` | 不覆盖 vLLM 默认值 |
| `--max-images-per-prompt` | `10`，纯文本模式可设 `0` |
| `--processor-mode` | `auto`，也可指定 `processor` 或 `tokenizer` |
| `--trust-remote-code` | 默认关闭，只有显式指定才允许模型自定义代码 |
| `--enforce-eager` | 默认关闭 |
| `--no-enable-prefix-caching` | 关闭默认启用的 prefix caching |

纯文本模型可指定 `--processor-mode tokenizer --max-images-per-prompt 0`。auto 模式尝试 AutoProcessor，必要时回退 AutoTokenizer；无图像处理器时不传多模态限制参数。

独立 CLI 进程不会自动向另一个网关注册；配置对应路由后启动网关：

```dotenv
HARBOR_MODELS='{"qwen-local":{"url":"http://127.0.0.1:5058"}}'
HARBOR_DEFAULT_MODEL=qwen-local
```

内部接口默认只监听本机。跨机器部署时可通过 `HARBOR_ENGINE_TOKEN` 设置内部 Bearer 密钥，并在网关对应路由中添加 `"api_key":"相同密钥"`，随后才按需开放引擎地址。不要把未鉴权的引擎端口直接暴露给外部调用方。

## 方式二：管理 API 启动模型

管理 API 默认关闭。它与推理 API 使用独立密钥。管理进程必须运行在安装了 vLLM、可访问 GPU 与模型目录的同一环境，子进程复用网关的 Python 解释器。

可以从 `.env.gpu.example` 开始配置：

```dotenv
HARBOR_HOST=127.0.0.1
HARBOR_PORT=5057
HARBOR_MANAGEMENT_ENABLED=true
HARBOR_MANAGEMENT_KEY=replace-with-a-long-random-admin-secret
HARBOR_API_KEYS='["replace-with-a-different-inference-secret"]'
HARBOR_MODEL_ROOTS='["/data/models"]'
HARBOR_MODELS={}
HARBOR_DEFAULT_MODEL=qwen-local
```

空模型目录只在启用管理功能时允许。模型尚未注册时 `/health/ready` 返回 503，默认模型推理返回 404。

启动网关后提交：

```bash
curl -X POST http://127.0.0.1:5057/admin/engines \
  -H 'Authorization: Bearer replace-with-a-long-random-admin-secret' \
  -H 'Content-Type: application/json' \
  -d '{
    "name":"qwen-local",
    "model_path":"/data/models/Qwen3-VL-8B-Instruct",
    "port":5058,
    "gpu_id":"0",
    "gpu_memory_utilization":0.9,
    "max_model_len":64000,
    "startup_timeout_seconds":900
  }'
```

返回 HTTP 202 和 `id`，初始状态为 `starting`；**202 表示启动任务已受理，不表示模型已加载**。后台以随机内部密钥和实例 ID 探测子进程，确认就绪后变为 `ready`，自动注册到 `/v1/models`。随后用 `model=qwen-local` 调用。失败或超时变为 `failed`，通过日志接口检查原因。

API 参数名使用下划线，除 CLI 选项对应参数外，另支持 `startup_timeout_seconds`（默认 900 秒，监督器使用）。管理 API 固定绑定子引擎到 `127.0.0.1`。

| 方法与路径 | 功能 |
| --- | --- |
| `POST /admin/engines` | 启动模型，返回任务 ID |
| `GET /admin/engines` | 列出本进程管理的模型和状态 |
| `GET /admin/engines/{id}` | 查询配置、状态、PID 和退出码 |
| `GET /admin/engines/{id}/logs` | 读取最后 32 KiB 启动日志 |
| `DELETE /admin/engines/{id}` | 停止引擎及其进程组并清理动态路由 |

这些接口均需要管理密钥。普通推理 Key 不能管理模型。模型路径会解析真实路径并检查允许根目录（含符号链接）；API 不接受 shell 命令或任意可执行程序。`HARBOR_MODEL_ROOTS=[]` 表示允许任意本机模型目录，建议按部署目录限制。

端口占用、重复启动和冲突路由返回 409。允许使用与已配置静态路由完全相同的模型名和本机 URL，启动后临时替换鉴权配置，停止时恢复原静态路由；新动态路由则在停止/退出后移除。

管理功能仅支持 Unix 单网关 worker；相同 `runtime_dir` 的文件锁会拒绝第二个监督器。正常关闭网关会停止所管理的子进程；不接管独立 CLI 启动的进程。管理状态保存在内存，日志留在 `.harbor/`；网关重启不自动重建模型，强制 SIGKILL 网关时也无法保证清理子进程。部署时应由 systemd/容器管理整个进程组。当前没有 GPU 调度器、显存预留、自动重启或模型配置持久化。

## 对外推理接口与流式输出

| 路径 | 功能 |
| --- | --- |
| `GET /v1/models` | 列出配置模型和已就绪的动态模型 |
| `POST /v1/chat/completions` | 聊天、多图、工具调用、thinking、JSON 输出；支持 `stream=true` |
| `POST /v1/responses` | 无状态 Responses 子集；支持 `stream=true` |
| `POST /api/qwen_vl/generate_batch` | 旧批量接口，支持 `model`，非流式 |
| `POST /api/inference/qwen_translate` | 旧翻译接口，支持 `model`，非流式 |
| `GET /api/qwen_vl/metrics?model=...` | 指定模型的引擎指标 |
| `GET /api/qwen_vl/health?model=...` | 指标可达及过载阈值检查 |
| `GET /health/live` | 网关存活 |
| `GET /health/ready` | 所有已注册引擎的指标可达性，无模型时为 503 |

存活、文档和 OpenAPI 公开；其他接口在配置推理 API Key 后需 Bearer Key。就绪检查不执行推理，不能替代 GPU 模型实测。

### 聊天 SSE

```bash
curl -N http://127.0.0.1:5057/v1/chat/completions \
  -H 'Authorization: Bearer replace-with-a-different-inference-secret' \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen-local",
    "messages":[{"role":"user","content":"解释一下什么是MaaS"}],
    "stream":true,
    "stream_options":{"include_usage":true},
    "max_tokens":512,
    "chat_template_kwargs":{"enable_thinking":false}
  }'
```

返回 `Content-Type: text/event-stream`。事件使用 `chat.completion.chunk`，正文放在 `choices[].delta.content`，thinking 放在 `delta.reasoning_content`；结束发送 finish_reason、可选 usage 和 `data: [DONE]`。文本逐步产生，网关不会先生成完整回答再拆分。

- 支持跨片段的 `<think>` / `</think>` 和 Hermes JSON / Qwen3.5 XML 工具标记；原始标记不会直接作为正文输出。
- 工具调用会缓冲至单个调用完整且解析成功，再发送带 `index/id/function` 的 `delta.tool_calls`。工具参数不是逐 token 输出。
- `response_format=json_object/json_schema` 的正文会缓冲到完整输出通过校验再发送，避免把无效 JSON 当成成功答案；此类正文不提供逐 token 展示。
- 强制工具调用缺失、未知工具、流截断等都会显式失败。首个上游事件之前发现的问题返回 HTTP 错误；SSE 已开始后返回带 `error` 的流事件，再结束连接，不伪造成功 finish_reason。
- 客户端断开时，关闭网关到引擎的 HTTP 流，引擎取消对应生成任务；流的全生命周期占用并发名额，关闭后释放。
- 使用旧版未迁移引擎时，非流式仍可调用，流式会因缺少内部流协议返回 502，需要重启为本仓库引擎。

内部流协议为 `/internal/generate_stream` 的 NDJSON：`delta`（原始新增文本）、`done`（最终解析结果/用量）和 `error`。引擎显式要求累计输出，并计算差量，避免重复文本。

### Responses SSE 子集

```bash
curl -N http://127.0.0.1:5057/v1/responses \
  -H 'Authorization: Bearer replace-with-a-different-inference-secret' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-local","input":"你好","stream":true,"store":false}'
```

支持文本或 message 列表 input、`input_text` / `input_image` 内容项、`instructions`、`max_output_tokens`、temperature/top_p。非流式返回 `object=response` 和 `output`；流式发送 `response.created`、`response.output_text.delta`、`response.completed` 等带 sequence_number 的事件。达到生成长度上限使用 `response.incomplete`，流中失败使用 `response.failed`。Responses 不使用聊天格式的 `[DONE]`。

此子集不支持存储、previous_response_id、工具调用、thinking 开关或后台任务；`store=true` 和未支持字段被拒绝。工具调用与 thinking 请使用聊天接口。

### 输入与旧接口

图片使用 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`。保持 RGB/JPEG 转换、小尺寸补白、字节与源像素总额限制，不改变模型自身缩放策略。远程图片仅允许显式可信主机，禁止重定向；可信名单内的主机和 DNS 需要由部署方信任。

聊天支持 `tools`、`tool_choice`（auto/none/required/指定 function），保留工具历史、tool_call_id 和结果。JSON Schema 仅支持本地引用，不支持 `$id`。未支持字段返回 422，HTTP 错误体使用 FastAPI `detail`，并非 OpenAI 全协议实现。

thinking 优先级：顶层 `enable_thinking` → 顶层 `chat_template_kwargs` → 嵌套 `extra_body.chat_template_kwargs` → `extra_body.enable_thinking` → false。

旧接口迁移差异：原批量与翻译固定走 5060，现在统一按 `model` 路由；省略时用 `HARBOR_DEFAULT_MODEL`。要保持原行为，传 `"model":"qwen3.8-27b-fp8"`。保留该历史模型名作为路由标识，不代表已核验实际加载模型的版本。

批量按输入顺序返回，任一子任务失败会使整个 HTTP 请求失败，不再返回成功空字符串；已经完成的推理不会回滚，重试会重复执行。翻译 `batch_size` 生效且受全局并发限制；保留 num_beams=1/diversity_penalty=0，拒绝其他未实现的 beam-search 值。无消息不再自动填 Hello，旧聊天 `prompt` 字段请改为 messages。

## 环境配置

环境变量优先于工作目录的 `.env`，修改后重启。下表名称均省略 `HARBOR_` 前缀；映射和列表使用 JSON。

| 变量 | 默认值 / 说明 |
| --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `5057` |
| `MODELS` | 模型名 → `{"url":"http://...","api_key":null,"owned_by":"local"}`，默认保留原四条路由 |
| `DEFAULT_MODEL` | `qwen3-8b`，管理关闭时必须已注册 |
| `API_KEYS` / `CORS_ORIGINS` | `[]` / `[]` |
| `MANAGEMENT_ENABLED` / `MANAGEMENT_KEY` | false / 空，启用管理时必须设置密钥 |
| `RUNTIME_DIR` / `MODEL_ROOTS` | `.harbor` / `[]` |
| `ENGINE_POLL_SECONDS` / `ENGINE_STOP_TIMEOUT_SECONDS` | `1` / `15`，启动探测间隔及停止宽限时间 |
| `MAX_CONCURRENCY` / `MAX_BATCH_ITEMS` | `16` / `256` |
| `TIMEOUT_SECONDS` / `HEALTH_TIMEOUT_SECONDS` | `600` / `5`，HTTP 读写等操作超时（不是整个生成任务的绝对时限） |
| `MAX_REQUEST_BYTES` / `MAX_IMAGE_BYTES` | `100663296` / `67108864` |
| `MAX_IMAGE_PIXELS` / `MAX_REQUEST_PIXELS` | `67108864` / `67108864` |
| `MAX_IMAGES_PER_PROMPT` / `IMAGE_ALLOWED_HOSTS` | `10` / `[]` |

模型名精确匹配，未知模型返回 404。别名用独立配置条目指向相同 URL；静态目录不意味着模型就绪。同一 URL 的指标探测去重。旧健康检查保留 waiting > 20、swapped > 0、KV cache > 95% 的阈值。

默认只监听本机且无鉴权。对其他机器开放时设置推理/管理 Key，并通过 HTTPS 反向代理访问；代理需关闭 SSE 缓冲并配置足够的读取超时。并发限制按网关进程计算，当前是共享密钥模式，没有租户、计费、配额、持久任务队列或 GPU 资源调度。

## Docker

现有 Dockerfile 是轻量网关镜像，不包含 GPU 依赖。可连接已有 GPU 引擎；直接在镜像中启用模型启动 API 会因缺少 vLLM 而失败。要管理 GPU，建议先在主机兼容 vLLM 环境安装本项目，或自行使用匹配 CUDA/vLLM 的 GPU 基础镜像并安装本项目。

```bash
docker build -t model-harbor .
# Linux：使用宿主机网络连接默认 loopback 引擎。
docker run --rm --network host \
  -e HARBOR_API_KEYS='["replace-with-a-long-random-secret"]' model-harbor
```

macOS Docker Desktop 应将引擎路由改成 `http://host.docker.internal:5058`，使用 `-p 127.0.0.1:5057:5057`。容器内的 127.0.0.1 指向容器自身。引擎须监听容器可达地址并做好网络访问限制。

## 验证与代码组织

```bash
pytest -q
ruff check .
ruff format --check .
# 真实 loopback HTTP + 真实子进程；生成器为模拟实现，不需要 GPU。
python tests/http_smoke.py
```

常规测试覆盖路由、鉴权、历史兼容、图片限制、累计转增量、thinking/工具标记分片、结构化结果、SSE 错误、断开取消、管理生命周期/超时/身份探测/冲突/文件锁。HTTP smoke 验证实际分段到达、断开传播、并发名额释放，以及真实子进程启动到停止的链路。它们不代表真实 GPU、模型权重或生产部署已经验证。

- `runtime/config.py`、`runtime/server.py`、`runtime/parsing.py`：引擎参数、vLLM 推理服务和 Qwen 解析。
- `cli.py`、`__main__.py`：命令行入口。
- `manager.py`：本机模型子进程监督。
- `config.py`、`engine.py`：网关配置、引擎客户端与流协议。
- `chat.py`、`streaming.py`：消息转换、结果校验、增量解析与 SSE。
- `app.py`、`schemas.py`、`images.py`：HTTP 接口、请求校验和图片处理。

引擎接口实现参考 [vLLM AsyncLLM 官方文档](https://docs.vllm.ai/en/stable/api/vllm/v1/engine/async_llm/)；AsyncLLMEngine 在当前文档中作为兼容入口保留。本项目未在本机 GPU 实测具体 vLLM 版本。
