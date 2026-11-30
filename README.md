# Model Harbor

本地 MaaS（Model as a Service）网关，按模型名将聊天、向量、重排与决策请求统一路由到独立引擎，同时支持通过管理 API 启停本机模型进程。

```text
外部调用方 / n8n / LangChain
        │ HTTP / SSE（可选 Bearer API Key）
        ▼
Model Harbor 网关 (:5057)
        ├─ /v1/chat/completions、/v1/responses ──▶ vLLM 聊天引擎（Qwen / Gemma 4）
        ├─ /v1/embeddings、/v1/rerank          ──▶ vLLM Pooling 引擎
        ├─ /v1/systemone                       ──▶ Transformers 决策引擎（LiquidAI d1-2B）
        └─ /admin/engines                      ──▶ 本机引擎子进程管理（可选）
```

- **运行要求**：网关仅需 CPU（Python 3.10+）；推理引擎需兼容 CUDA 的 Linux GPU 环境与本机已下载的模型目录（仓库不含权重）。
- **内置适配**：聊天引擎内置 **Qwen** 与 **Gemma 4** 的模板、thinking 及工具调用解析，不自动适配任意模型的专有输出格式。

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
python -m model_harbor serve
```

网关默认监听 `127.0.0.1:5057`，文档地址为 `/docs` 与 `/openapi.json`。也可使用 `model-harbor serve --host ... --port ...`、`python main.py` 或 `uvicorn main:app` 启动（命令行 `--host` / `--port` 优先于 `.env`）。

按运行环境选择安装命令：

| 命令 | 说明 |
| --- | --- |
| `pip install -e .` | 仅安装网关，或在已有兼容 GPU 环境（如预装 vLLM / PyTorch / Transformers）中复用现有依赖 |
| `pip install -e '.[gpu]'` | Linux/CUDA 新环境，安装聊天、向量与重排所需的 vLLM 依赖 |
| `pip install -e '.[decision]'` | 新环境，安装 LiquidAI `d1-2B` 依赖（`transformers>=5.19`、`torch`、`torchvision`） |
| `pip install -e '.[dev]'` | 开发与测试环境（含 `pytest`、`ruff`） |

## 启动模型引擎

Model Harbor 提供两种引擎部署方式：

- **命令行启动（推荐多环境/跨机部署）**：进程独立运行，重启网关不影响已加载模型。
- **管理 API 动态启停（单机同环境）**：通过 HTTP 启停本机子进程，就绪后自动注册路由。

### 方式一：命令行启动

支持 `model-harbor engine` 或 `python -m model_harbor engine`，在导入 vLLM/PyTorch 前自动按 `--gpu-id` 设置 `CUDA_VISIBLE_DEVICES`。

```bash
# 1. Qwen 聊天引擎（单卡常规）
model-harbor engine --name qwen-local \
  --model-path /data/models/Qwen3-VL-8B-Instruct \
  --port 5058 --gpu-id 0 --gpu-util 0.9 --max-model-len 64000

# 2. Qwen FP8（按需指定 PCIe 序号并关闭 DeepGEMM）
CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_DEEP_GEMM=0 \
model-harbor engine --name qwen3.8-27b-fp8 \
  --model-path /data2/qwen3.8-27-fp8 \
  --port 5060 --gpu-id 3 --gpu-util 0.5 --max-model-len 64000

# 3. 多卡并行 + 量化（量化格式须与权重及硬件匹配）
model-harbor engine --name qwen-large --model-path /data/models/Qwen-Large \
  --port 5060 --gpu-id 0,1 --tensor-parallel-size 2 \
  --quantization fp8 --dtype bfloat16 --max-model-len 32768 \
  --max-num-seqs 64 --max-num-batched-tokens 8192

# 4. Gemma 4 聊天引擎（96GB 单卡 BF16 示例）
model-harbor engine --name gemma4-26b-a4b --model-family gemma4 \
  --model-path /data2/gemma-4-26B-A4B-it \
  --port 5061 --gpu-id 2 --dtype bfloat16 \
  --gpu-util 0.8 --max-model-len 32768 --max-num-seqs 16

# 5. Embedding / Reranker 引擎
model-harbor engine --capability embedding --name qwen3-embedding-4b \
  --model-path /data3/Qwen3-Embedding-4B --port 5072 --gpu-id 1 \
  --gpu-util 0.3 --max-model-len 32768 --max-images-per-prompt 0

model-harbor engine --capability rerank --name qwen3-reranker-8b \
  --model-path /data3/Qwen3-Reranker-8B --port 5081 --gpu-id 1 \
  --gpu-util 0.4 --max-model-len 8192 --dtype bfloat16 --max-images-per-prompt 0

# 6. LiquidAI d1-2B 决策引擎（在满足 transformers>=5.19 的环境，如 ocr_minicpm 中执行）
model-harbor engine --name d1-2b --capability decision \
  --model-path /data3/LiquidAI-d1-2B \
  --port 5091 --gpu-id 0 --dtype bfloat16 --trust-remote-code
```

#### 常用参数（完整列表见 `model-harbor engine --help`）

| 参数 | 默认值与说明 |
| --- | --- |
| `--name` / `--model-path` | `qwen-local` / **必填**（仅接受本机目录，不自动远程下载） |
| `--capability` | `chat`，可选 `chat`、`embedding`、`rerank`、`decision` |
| `--model-family` | `auto`（仅聊天）：按 `config.json` 识别 `gemma4`，其余走 `qwen`；可显式指定 `qwen` / `gemma4` |
| `--embedding-model` | 空（仅 embedding）：自定义路由名时指定对应的内置规范模型名 |
| `--host` / `--port` | `127.0.0.1` / `5058`（`decision` 默认 `5091`） |
| `--gpu-id` / `--gpu-util` | `0`（多卡逗号分隔，支持 UUID） / `0.9`（别名 `--gpu-memory-utilization`） |
| `--tensor-parallel-size` / `--pipeline-parallel-size` | `1` / `1`，二者乘积不能超过指定 GPU 数 |
| `--quantization` / `--dtype` | 不覆盖权重配置 / `auto`（决策引擎 `auto` 映射为 `bfloat16`） |
| `--max-model-len` / `--max-num-seqs` / `--max-num-batched-tokens` | `64000` / `256` / 沿用 vLLM 默认 |
| `--processor-mode` / `--max-images-per-prompt` | `auto`（`AutoProcessor` 失败回退 `AutoTokenizer`，可选 `processor`/`tokenizer`） / `10` |
| `--trust-remote-code` / `--enforce-eager` / `--no-enable-prefix-caching` | 前两项默认关闭（`decision` 必填 `--trust-remote-code`）；prefix caching 默认开启 |

#### 各引擎说明

- **纯文本聊天**：可指定 `--processor-mode tokenizer --max-images-per-prompt 0`；无图像处理器时不传多模态限制参数。
- **Gemma 4（如 `google/gemma-4-26B-A4B-it`）**：建议基线环境 vLLM `0.24.0`、PyTorch `2.11.0`、Transformers `>=5.5.3`。引擎自动将 `video`/`audio` 置 `0` 避免无用模态 profiling；首次启动耗时包含加载、编译、warmup 与 CUDA Graph 捕获（`--enforce-eager` 仅建议用于诊断）。接入时须同步更新网关与引擎代码。
- **Reranker**：启动器内置 Qwen3-Reranker 原始权重的序列分类覆盖与模板，并非任意 reranker 模型的通用适配。
- **LiquidAI d1-2B**：通过 `AutoModel.from_pretrained(..., trust_remote_code=True)` 加载本机完整目录并调用 `system_one()`（参考 [LiquidAI/d1-2B 模型卡](https://huggingface.co/LiquidAI/d1-2B#inference)）。仅支持单卡、单实例串行推理，拒绝量化与多卡，`--dtype` 支持 `bfloat16`（默认）/ `float16` / `float32`，vLLM 专属参数不生效；客户端断开时进行中的 GPU 调用会完成后释放锁。

#### 配置静态路由与跨机鉴权

独立 CLI 启动的引擎需写入 `.env` 后重启网关生效（不中断独立引擎）：

```dotenv
HARBOR_MODELS='{"qwen-local":{"url":"http://127.0.0.1:5058"},"gemma4-26b-a4b":{"url":"http://127.0.0.1:5061"},"qwen3-embedding-4b":{"url":"http://127.0.0.1:5072","capability":"embedding"},"qwen3-reranker-8b":{"url":"http://127.0.0.1:5081","capability":"rerank"},"d1-2b":{"url":"http://127.0.0.1:5091","capability":"decision"}}'
HARBOR_DEFAULT_MODEL=qwen-local
```

- `HARBOR_MODELS` 会**完整替换**静态路由表，新增模型请基于现有 JSON 追加（完整示例见 `.env.example`）；聊天路由无需指定 `model_family`。
- 单条路由支持字段：`url`（必填）、`capability`（默认 `chat`）、`owned_by`（默认 `local`）、`upstream_model`（上游名与网关名不同时）、`embedding_model`（自定义 embedding 路由名时指定格式规范名）、`api_key`。
- **跨机部署**：先在引擎侧设置 `HARBOR_ENGINE_TOKEN=<密钥>`，再在对应路由填写相同 `api_key`，最后按需开放引擎端口，切勿裸露未鉴权引擎。

### 方式二：管理 API 动态启停

管理 API 默认关闭，使用独立密钥。启用后允许 `HARBOR_MODELS={}` 空路由启动（模型就绪前 `/health/ready` 返回 `503`，默认模型推理返回 `404`）：

```dotenv
HARBOR_MANAGEMENT_ENABLED=true
HARBOR_MANAGEMENT_KEY=replace-with-a-long-random-admin-secret
HARBOR_API_KEYS='["replace-with-a-different-inference-secret"]'
HARBOR_MODEL_ROOTS='["/data/models"]'
HARBOR_MODELS={}
HARBOR_DEFAULT_MODEL=qwen-local
```

以下接口均需 `Authorization: Bearer <HARBOR_MANAGEMENT_KEY>`（普通推理 Key 不可访问）：

| 接口 | 功能 |
| --- | --- |
| `POST /admin/engines` | 异步启动引擎，返回 `202` 与任务 `id` |
| `GET /admin/engines` | 列出网关管理的所有引擎及状态 |
| `GET /admin/engines/{id}` | 查询配置、状态、PID 与退出码 |
| `GET /admin/engines/{id}/logs` | 读取最后 32 KiB 引擎日志 |
| `DELETE /admin/engines/{id}` | 停止引擎进程组并清理动态路由 |

请求体字段与 CLI 对应（改用下划线），另支持 `startup_timeout_seconds`（默认 `900`）；通过 `capability` 同样可启动 `embedding`、`rerank`、`decision`（`decision` 须传 `"trust_remote_code": true`）：

```bash
curl -X POST http://127.0.0.1:5057/admin/engines \
  -H 'Authorization: Bearer replace-with-a-long-random-admin-secret' \
  -H 'Content-Type: application/json' \
  -d '{"name":"qwen-local","model_path":"/data/models/Qwen3-VL-8B-Instruct","port":5058,"gpu_id":"0","gpu_memory_utilization":0.9,"max_model_len":64000}'
```

**机制与边界**：

- **异步就绪**：`202` 仅表示受理（`starting`），后台探测就绪后变为 `ready` 并自动注册至 `/v1/models`，超时或异常退出变为 `failed`。
- **运行环境**：子进程固定绑定 `127.0.0.1` 且复用网关 Python 解释器；跨环境混部（如 vLLM 与 `d1-2B`）请使用命令行方式。
- **安全与冲突**：校验解析软链接后的真实路径位于 `HARBOR_MODEL_ROOTS` 内（`[]` 不限，建议收紧），不接受 shell 命令；端口/路由冲突返回 `409`。与静态路由同名且同 URL 时临时接管鉴权，停止后恢复原路由。
- **探测差异**：`chat`/`decision` 用随机密钥与 `instance_id` 探测 `/internal/health`；`embedding`/`rerank` 探测 `/v1/models`，其内部密钥经命令行传给 vLLM，需限制同机进程查看权限。
- **生命周期**：仅限 Unix 单网关 worker（`runtime_dir/manager.lock` 互斥）；状态存内存、日志存 `.harbor/`；正常关闭网关会停止所管进程组（不接管 CLI 进程），`SIGKILL` 不保证清理。无状态持久化、自动重启或 GPU 调度，生产建议配合 systemd/容器管理进程组。

## 对外接口

| 接口 | 说明 |
| --- | --- |
| `GET /v1/models` | 列出已注册模型，支持 `?capability=chat\|embedding\|rerank\|decision` 筛选 |
| `POST /v1/chat/completions` | 聊天、多图、工具调用、thinking、JSON 输出；支持 `stream=true` |
| `POST /v1/responses` | 无状态 Responses 子集；支持 `stream=true` |
| `POST /v1/embeddings` | 向量生成，支持文本与 token ID |
| `POST /v1/rerank` | 文档重排（兼容 `/rerank`、`/v2/rerank`） |
| `POST /v1/systemone` | LiquidAI 决策推理（状态、问题集与可选图片） |
| `GET /health/live` | 网关存活探针（公开） |
| `GET /health/ready` | 探测所有唯一引擎 URL 的指标可达性，无模型返回 `503`（不执行推理） |

> `/health/live`、`/docs`、`/openapi.json` 公开；配置 `HARBOR_API_KEYS` 后，其余接口均需 `Authorization: Bearer <key>`。未支持字段返回 `422`（FastAPI `detail` 格式）。

### 聊天补全（`/v1/chat/completions`）

```bash
curl -N http://127.0.0.1:5057/v1/chat/completions \
  -H 'Authorization: Bearer YOUR_HARBOR_API_KEY' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-local","messages":[{"role":"user","content":"解释一下什么是 MaaS"}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":512,"enable_thinking":false}'
```

- **SSE 流式**：`text/event-stream`，`chat.completion.chunk` 事件中正文在 `delta.content`、思考在 `delta.reasoning_content`，结束返回 `finish_reason`、可选 `usage` 与 `data: [DONE]`。客户端断开会取消上游生成并释放并发名额。
- **Thinking**：开关优先级为顶层 `enable_thinking` → `chat_template_kwargs.enable_thinking` → `extra_body.chat_template_kwargs.enable_thinking` → `extra_body.enable_thinking` → `false`。跨片段解析 Qwen（`<think>...</think>`）与 Gemma 4（`<|channel>thought...<channel|>`），不向正文泄漏原始标记。
- **工具调用与 JSON**：支持 `tools`、`tool_choice`（`auto`/`none`/`required`/指定函数）及多轮历史，解析 Hermes JSON、Qwen3.5 XML 与 Gemma 4 格式。单个工具调用及 `response_format`（`json_object`/`json_schema`，仅支持本地 `$ref`、不支持 `$id`）均在完整校验通过后输出，不逐 token 透出。
- **图片输入**：支持 `image_url`（Base64 Data URL 或 `HARBOR_IMAGE_ALLOWED_HOSTS` 白名单 URL，禁止重定向），统一转 RGB/JPEG、小图（边长 `<28`）补白并校验字节与像素上限。
- **错误处理**：首事件前出错返回 HTTP 错误；SSE 已开始后遇截断、未闭合协议块或无效工具调用，发送含 `error` 的事件并结束，不伪造成功 `finish_reason`。批量聊天与翻译由调用方并发调用本接口。

### Responses 子集（`/v1/responses`）

```bash
curl -N http://127.0.0.1:5057/v1/responses \
  -H 'Authorization: Bearer YOUR_HARBOR_API_KEY' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-local","input":"你好","stream":true,"store":false}'
```

- **支持**：文本或 `message` 列表 `input`（`input_text`/`input_image`）、`instructions`、`max_output_tokens`、`temperature`、`top_p`、`stream`（流式发送带 `sequence_number` 的 `response.created` / `response.output_text.delta` / `response.completed` / `response.incomplete` / `response.failed`，不使用 `[DONE]`）。
- **不支持**：`store=true`、`previous_response_id`、工具调用、thinking 与后台任务（未支持字段直接拒绝）。

### 向量与重排（`/v1/embeddings`、`/v1/rerank`）

- **Embedding**：支持文本与 token ID，自动解析规范名、常见别名与 Hugging Face ID：`qwen3-embedding-8b`、`qwen3-embedding-4b`、`qwen3-embedding-0.6b`、`qwen3-embedding-2b`（`Qwen3-VL-Embedding-2B`）、`embeddinggemma-300m`、`bge-m3`。`input_type` 默认 `raw`，文本模式支持 `query`/`document` 及 `instruction`/`title` 前缀格式化；`dimensions`、`encoding_format` 透传上游。索引与检索端须保持模型与格式一致。
- **Rerank**：兼容 `/rerank`、`/v1/rerank`、`/v2/rerank`，文档字段兼容 `documents` 与 `texts`，返回含 `relevance_score` 与原始 `index` 的 `results`。
- 批次与文档数受 `HARBOR_MAX_BATCH_ITEMS` 限制。

### 决策推理（`/v1/systemone`）

```bash
curl http://127.0.0.1:5057/v1/systemone \
  -H 'Authorization: Bearer YOUR_HARBOR_API_KEY' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "d1-2b",
    "state": "账单扣了两次，请退回其中一笔。",
    "questions": {
      "refund": {"type": "noul", "instructions": "用户是否要求退款？"},
      "team": {"type": "choice", "instructions": "分配给哪个团队？", "criteria": {"billing": "账单及退款", "technical": "技术故障"}}
    }
  }'
```

- **输入**：`state` 为任意 JSON 值或 `null`；`questions` 支持 `noul`、`choice`（含 `multiple`）、`score`、`text`、`number`、`date`、`box`、`boxes`（`criteria`/`range`/`step`/`max` 等透传），单次上限 256 且受 `HARBOR_MAX_BATCH_ITEMS` 限制；`images` 支持 Base64 或白名单 URL。暂不支持视频与流式输出。
- **输出**：`answers`、`usage`、`model` 与 `timing`（毫秒：`inference_ms` 为引擎获取锁后调用 `system_one()` 的耗时，`gateway_ms` 含排队、处理与往返）。

## 环境配置与安全

环境变量优先于 `.env`，修改后需重启。下表省略 `HARBOR_` 前缀；映射与列表使用 JSON。

| 变量（省 `HARBOR_`） | 默认值 | 说明 |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `5057` | 网关监听地址与端口 |
| `MODELS` | 4 条本地 Qwen 默认路由 | 静态路由映射，完整示例见 `.env.example` |
| `DEFAULT_MODEL` | `qwen3-8b` | 省略 `model` 时的默认模型（管理 API 关闭时必须已注册） |
| `API_KEYS` / `CORS_ORIGINS` | `[]` / `[]` | 推理 Bearer 密钥列表 / CORS 允许来源 |
| `MANAGEMENT_ENABLED` / `MANAGEMENT_KEY` | `false` / 空 | 启用 `/admin/engines` 及独立管理密钥 |
| `RUNTIME_DIR` / `MODEL_ROOTS` | `.harbor` / `[]` | 锁与日志目录 / 允许加载的模型根目录白名单 |
| `ENGINE_POLL_SECONDS` / `ENGINE_STOP_TIMEOUT_SECONDS` | `1` / `15` | 引擎启动探测间隔 / 停止宽限秒数 |
| `MAX_CONCURRENCY` / `MAX_BATCH_ITEMS` | `16` / `256` | 网关并发上限 / 单次批量项上限 |
| `TIMEOUT_SECONDS` / `HEALTH_TIMEOUT_SECONDS` | `600` / `5` | 上游 HTTP 读写超时（非整次生成绝对时限） / 健康检查超时 |
| `MAX_REQUEST_BYTES` / `MAX_IMAGE_BYTES` | `100663296` (96 MiB) / `67108864` (64 MiB) | 请求体与单图字节上限 |
| `MAX_IMAGE_PIXELS` / `MAX_REQUEST_PIXELS` | `67108864` / `67108864` | 单图与单请求源像素上限 |
| `MAX_IMAGES_PER_PROMPT` / `IMAGE_ALLOWED_HOSTS` | `10` / `[]` | 单请求图片数上限 / 远程图片精确主机白名单 |

引擎进程额外支持 `HARBOR_ENGINE_TOKEN`（启用内部 Bearer 鉴权）。

- 默认仅监听本机且无鉴权；对外暴露时务必启用密钥并前置 HTTPS 反向代理，代理需**关闭 SSE 缓冲**并配置充足读超时。
- 同一引擎可配置多个路由别名，`/health/ready` 按唯一 URL 复用探测结果。
- 当前为单进程并发限流 + 共享密钥模式，不含多租户、计费配额、持久任务队列或 GPU 调度。

## Docker 部署

内置 `Dockerfile` 为轻量 CPU 网关镜像（不含 GPU/vLLM），用于转发至已有引擎；需在容器内管理 GPU 时，请基于匹配 CUDA/vLLM 的镜像安装本项目。

```bash
docker build -t model-harbor .
# Linux：通过宿主机网络访问本机 loopback 引擎
docker run --rm --network host \
  -e HARBOR_API_KEYS='["replace-with-a-long-random-secret"]' model-harbor
```

macOS Docker Desktop 需改用 `-p 127.0.0.1:5057:5057` 并将引擎路由改为 `http://host.docker.internal:<port>`（同时做好引擎监听地址隔离与鉴权）。

## 日志与故障定位

应用日志按单行 JSON 输出至 stdout（不记录提示词、回答、图片、工具参数或密钥）。网关生成或透传 `X-Request-ID`（1–128 安全字符），贯穿引擎日志、响应头与 SSE 错误事件：

```bash
curl -N http://127.0.0.1:5057/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-Request-ID: debug-thinking-001' \
  -d '{"model":"qwen3.8-27b-fp8","messages":[{"role":"user","content":"你好"}],"stream":true,"max_tokens":4096,"enable_thinking":true}'
```

示例日志：

```json
{"event":"engine_request_finished","level":"ERROR","request_id":"debug-thinking-001","model":"qwen3.8-27b-fp8","outcome":"failed","error_code":"invalid_thinking_response","reasoning_parse_status":"missing_end_tag","finish_reason":"length","prompt_tokens":100,"completion_tokens":4096,"max_tokens":4096,"output_limit_reached":true,"usage_available":true,"inference_ms":12345.6}
```

| 事件 / 字段 | 说明 |
| --- | --- |
| `engine_request_started` / `engine_request_finished` | 上游调用起止（含模型、引擎地址、`stream`、`enable_thinking`、`max_tokens`） |
| `stream_failed` / `inference_http_error` | SSE 流内失败 / 流前或非流式 HTTP 错误（`ERROR`） |
| `http_request_finished` | 响应体结束汇总，`total_ms` 覆盖完整流生命周期 |
| `prompt_tokens` / `completion_tokens` / `total_tokens` | 引擎真实 token 数（输出含 thinking）；`usage_available=false` 时为 `null`，不按字符估算 |
| `queue_ms` / `upstream_ttft_ms` / `upstream_ms` / `inference_ms` | 排队耗时 / 首原始片段耗时 / 网关调用总耗时 / 引擎推理耗时 |
| `finish_reason` / `output_limit_reached` / `received_chars` / `received_chunks` | 输出截断与流分片排查字段（字符/片段数非 token 数） |

- **`missing_end_tag`**：需结合 `finish_reason=length` 与 `completion_tokens`/`max_tokens` 判断是否达到本次输出上限（可在请求中调大 `max_tokens`，区别于模型总上下文 `max_model_len`）；若 `finish_reason=stop` 则排查模板或模型输出。
- **SSE 成败判定**：HTTP `200` 仅表示响应头已发出，以 `http_request_finished` 的 `outcome`（`failed`/`cancelled`）为准。
- **引擎侧日志**：聊天引擎记录 `runtime_request_completed`/`failed`/`cancelled`（解析失败也随错误传回 token 统计），决策引擎记录 `decision_completed`/`failed`。管理 API 启动的引擎日志保存在 `.harbor/{id}.log`，可经 `/admin/engines/{id}/logs` 查看。

## 测试与项目结构

```bash
pytest -q
ruff check .
ruff format --check .
python tests/http_smoke.py   # 真实 loopback HTTP + 子进程链路（模拟生成器，无需 GPU）
```

> 以上测试基于模拟上游验证网关与引擎协议、流式解析、错误/取消传播及进程管理逻辑，不能替代服务器上的真实 GPU 与权重实测。

```text
model_harbor/
├── app.py / config.py / cli.py         # FastAPI 网关入口、环境配置、serve/engine CLI
├── engine.py / streaming.py            # 上游客户端、并发限流、内部流协议（NDJSON）与 SSE 输出
├── chat.py / responses.py              # /v1/chat/completions 与 /v1/responses 协议适配
├── pooling.py / pooling_models.py      # /v1/embeddings、/v1/rerank 适配与格式化规则
├── decision.py / images.py             # /v1/systemone 适配与图片校验归一化
├── manager.py / observability.py       # /admin/engines 子进程监督与结构化日志
└── runtime/
    ├── config.py / http.py             # 引擎参数校验、共享内部鉴权与健康/指标端点
    ├── server.py / parsing.py / gemma.py # vLLM 聊天引擎（AsyncLLM）及 Qwen / Gemma 4 解析
    └── pooling.py / decision.py        # vLLM Pooling 启动器与 LiquidAI d1-2B 决策引擎
```
