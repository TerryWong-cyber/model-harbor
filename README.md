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

普通网关不需要安装 GPU 依赖；运行模型的环境需要兼容的 Linux、GPU、CUDA 和 vLLM。模型权重不包含在仓库内。当前内部适配器支持 Qwen 和 Gemma 4 的聊天模板、thinking 和工具标记；不会自动适配任意模型的专有输出格式。

## 安装与启动网关

Python 3.10+，在项目根目录执行：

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

已有可用的 GPU 环境需要保留依赖版本时，使用 `python -m pip install -e .` 安装本项目即可，无需重新安装 `[gpu]` 或升级 vLLM、PyTorch、Transformers。Python 3.10 的独立环境已用于 CPU 测试；GPU 推理仍需在目标服务器验证。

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

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID \
VLLM_USE_DEEP_GEMM=0 \
python -m model_harbor engine \
  --name qwen3.8-27b-fp8 \
  --model-path /data2/qwen3.8-27-fp8 \
  --port 5060 \
  --gpu-id 3 \
  --gpu-util 0.5 \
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
| `--model-family` | `auto`，根据权重 `config.json` 识别 Gemma 4，其他情况沿用 Qwen；可显式指定 `qwen` 或 `gemma4` |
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

### Gemma 4 26B-A4B

模型仓库为 `google/gemma-4-26B-A4B-it`，需要先将完整权重、配置及聊天模板下载到服务器本地目录。vLLM 0.24.0 已包含该架构，NVIDIA 依赖为 PyTorch 2.11.0、Transformers >=5.5.3；已有的 vLLM 0.24.0 / PyTorch 2.11.0 / Transformers 5.13.0 环境可以作为部署基线，无需因接入本项目升级这组版本。依据：[vLLM 模型注册](https://github.com/vllm-project/vllm/blob/v0.24.0/vllm/model_executor/models/registry.py)、[CUDA 依赖](https://github.com/vllm-project/vllm/blob/v0.24.0/requirements/cuda.txt)、[公共依赖](https://github.com/vllm-project/vllm/blob/v0.24.0/requirements/common.txt)。这不代表已经在该服务器完成 GPU 验证。

96GB 单卡可先使用 BF16、32K 上下文和较低并发测试。以下路径及 GPU 编号按实际部署修改，选择空闲 GPU：

```bash
python -m model_harbor engine \
  --name gemma4-26b-a4b \
  --model-family gemma4 \
  --model-path /data2/gemma-4-26B-A4B-it \
  --port 5061 --gpu-id 2 \
  --dtype bfloat16 --gpu-util 0.8 \
  --max-model-len 32768 --max-num-seqs 16
```

在网关的 `HARBOR_MODELS` 中保留原模型路由，并添加 `"gemma4-26b-a4b":{"url":"http://127.0.0.1:5061"}`，重启网关后调用：

```dotenv
HARBOR_MODELS='{"qwen3-8b":{"url":"http://127.0.0.1:5058"},"qwen3.5-9b":{"url":"http://127.0.0.1:5059"},"qwen3.8-27b-fp8":{"url":"http://127.0.0.1:5060"},"qwen3-vl-8b-instruct":{"url":"http://127.0.0.1:5058"},"gemma4-26b-a4b":{"url":"http://127.0.0.1:5061"}}'
```

`HARBOR_MODELS` 会替换整张静态路由表，因此应在服务器现有配置中追加 Gemma，保留实际使用的路由及密钥。无需给路由增加 `model_family` 字段，协议由引擎流记录携带。CLI 启动不会自动注册路由；管理 API 启动的引擎在就绪后自动注册，无需再添加静态项。只更改路由配置时，独立 CLI 启动的引擎可保持运行并单独重启网关；管理 API 启动的引擎会随网关正常退出而停止。`HARBOR_DEFAULT_MODEL` 可保持原值；希望省略 `model` 时使用 Gemma 才改为 `gemma4-26b-a4b`。

```bash
curl http://127.0.0.1:5057/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma4-26b-a4b","messages":[{"role":"user","content":"请介绍香港。"}],"enable_thinking":true,"stream":true}'
```

如果启用了网关 API Key，补充对应的 Authorization 请求头。管理 API 的引擎配置同样接受 `"model_family":"gemma4"`。

Gemma 4 使用独立的 `<|channel>thought` / `<channel|>` 思考解析和 `<|tool_call>call:...<tool_call|>` 工具解析。引擎保留特殊 token，并在流记录中携带模型类型和提示词是否已打开思考通道；新版网关据此解析，旧 Qwen 引擎省略这些字段时仍按原协议处理。接入 Gemma 时需同时更新引擎和网关代码。工具调用会在完整块和参数验证后输出，支持嵌套对象、数组及布尔/数字/null 参数；未闭合的协议块返回错误。图片继续使用 `image_url` 输入；纯文本部署可设 `--processor-mode tokenizer --max-images-per-prompt 0`。

Gemma 引擎显式设置视频和音频输入数量为 0，因为本网关没有对应的输入接口，避免 vLLM 对未使用模态进行 profiling。图片数量沿用 `--max-images-per-prompt`（默认 10）；只需要单图时可设为 1，纯文本时设为 0。首次启动仍包含权重加载、编译、内存 profiling/warmup 及 CUDA Graph 捕获，不能把全部启动耗时视为磁盘读取或 torch.compile 耗时。保留 vLLM 编译缓存可能减少后续编译成本，但 warmup 仍会执行。`--enforce-eager` 可用于对比诊断编译/图捕获的开销，可能降低推理性能，也不能保证消除 profiling 耗时。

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
| `GET /v1/models` | 列出配置模型和已就绪的动态模型；每项含 `capability`，可用 `?capability=chat`、`embedding` 或 `rerank` 筛选 |
| `POST /v1/chat/completions` | 聊天、多图、工具调用、thinking、JSON 输出；支持 `stream=true` |
| `POST /v1/responses` | 无状态 Responses 子集；支持 `stream=true` |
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

### 输入与迁移

图片使用 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`。保持 RGB/JPEG 转换、小尺寸补白、字节与源像素总额限制，不改变模型自身缩放策略。远程图片仅允许显式可信主机，禁止重定向；可信名单内的主机和 DNS 需要由部署方信任。

聊天支持 `tools`、`tool_choice`（auto/none/required/指定 function），保留工具历史、tool_call_id 和结果。JSON Schema 仅支持本地引用，不支持 `$id`。未支持字段返回 422，HTTP 错误体使用 FastAPI `detail`，并非 OpenAI 全协议实现。

thinking 优先级：顶层 `enable_thinking` → 顶层 `chat_template_kwargs` → 嵌套 `extra_body.chat_template_kwargs` → `extra_body.enable_thinking` → false。

旧的 `/api/qwen_vl/generate_batch`、`/api/inference/qwen_translate`、`/api/qwen_vl/metrics` 和 `/api/qwen_vl/health` 已移除。调用方应使用 `/v1/chat/completions`，自行管理批量并发、输入顺序和翻译提示词。示例：`{"model":"gemma4-26b-a4b","messages":[{"role":"user","content":"Translate: Hello"}],"enable_thinking":false,"stream":false}`。先迁移所有调用方，再部署此版本；`/health/ready` 仅检查可达性，不包含旧接口的过载阈值。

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

## 控制台日志与故障定位

Harbor 应用日志默认输出到 stdout，每条事件一行 JSON，无需日志服务或新增依赖。vLLM/Uvicorn 自身日志维持其现有格式。应用日志不记录提示词、回答、Base64 图片、工具参数或密钥；异常使用受控错误消息和调用栈位置，避免把上游错误正文写入日志。

网关在处理请求之前生成/接受 `X-Request-ID`（1–128 个安全字符），传到引擎并返回给客户端。SSE 错误也带 `request_id`。可指定排查 ID：

```bash
curl -N http://127.0.0.1:5057/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: debug-thinking-001' \
  -d '{"model":"qwen3.8-27b-fp8","messages":[{"role":"user","content":"你好"}],"stream":true,"max_tokens":4096,"enable_thinking":true}'
```

启用鉴权时按配置添加 Authorization。网关控制台中的关键事件：

| 事件 / 字段 | 含义 |
| --- | --- |
| `engine_request_started` / `engine_request_finished` | 每次模型调用的开始、结束；含模型、目标引擎、stream、thinking、max_tokens |
| `stream_failed` / `inference_http_error` | SSE 流内失败 / 流开始前或非流式 HTTP 错误，ERROR 级别 |
| `http_request_finished` | 全部响应体传输结束后的结果，`total_ms` 覆盖整个流生命周期 |
| `prompt_tokens` / `completion_tokens` / `total_tokens` | 引擎返回的真实 token 数；输出 token 包括 thinking 消耗 |
| `queue_ms` | 等待网关并发名额的时间 |
| `upstream_ttft_ms` | 从开始模型调用到网关收到首个原始文本片段，含排队、准备和网络时间；不一定是用户首次看到正文的时间 |
| `upstream_ms` | 网关模型调用耗时，含排队、传输和流消费；`inference_ms` 来自引擎 |
| `finish_reason` / `max_tokens` / `output_limit_reached` | 用于判断是否达到本次生成的输出上限 |
| `usage_available` | 是否取得真实输入输出 token；拿不到时 token 为 null，不按字符数估算 |
| `received_chars` / `received_chunks` | 网关收到的原始字符/片段计数，仅用于排查流截断，不能当成 token |

例如以下为**示例日志字段**：

```json
{"event":"engine_request_finished","level":"ERROR","request_id":"debug-thinking-001","model":"qwen3.8-27b-fp8","outcome":"failed","error_code":"invalid_thinking_response","reasoning_parse_status":"missing_end_tag","finish_reason":"length","prompt_tokens":100,"completion_tokens":4096,"max_tokens":4096,"output_limit_reached":true,"usage_available":true,"inference_ms":12345.6}
```

`missing_end_tag` 表示输出没有 `</think>`，单凭它不能确定是输出预算不足。结合 `finish_reason=length`、输出 token 与 max_tokens 才能判断截断迹象；finish_reason 为 stop 时应继续检查模板、终止条件和模型输出。`max_model_len` 是总上下文容量，与本次 `max_tokens` 不同。必要时在调用中调整 max_tokens，不需要重新加载模型，但必须留足上下文/资源预算。

引擎在校验 thinking/工具输出之前统计 token；解析失败仍通过内部 error 记录传递统计到网关。引擎侧事件包括 `runtime_request_completed`、`runtime_request_failed` 和 `runtime_request_cancelled`，含模型请求 ID、准备时间、首片段时间和栈位置。管理 API 启动的引擎 stdout 被监督器保存到 `.harbor/{id}.log`，可经 `/admin/engines/{id}/logs` 读取；网关自己的调用汇总/错误仍打印在网关控制台。

SSE 返回 HTTP 200 只表示响应头已经发出，最终成功与否看 `outcome`。流中发生错误时，`http_request_finished` 会记录 `http_status=200`、`outcome=failed`，不会将其记为成功推理。断开连接记录 cancelled，并释放并发名额。

### 更新日志功能是否需要重载模型

- **先只更新网关**：同步新代码并重启独立运行的网关，可立刻看到调用成功/失败、耗时、片段数和成功响应的真实 token。旧引擎的通用失败事件缺少错误原因和 token，新网关无法从中恢复这些数据，会显示 `usage_available=false`。
- **完整失败诊断**：引擎也需要运行新版代码，需在维护时重启该引擎进程、重新加载已有权重，无需重新训练或下载模型。没有对运行中 Python 进程进行代码热替换。
- **管理 API 启动的模型**：网关退出会停止其管理的子进程，不能把这种部署的“重启网关”当成无模型重载操作。上线前先确认进程启动方式；不建议通过 SIGKILL 绕过清理。

后续 EFK 可采集 stdout JSON 并按 request_id 关联，无需修改业务接口。本改动不主动连接或上报到任何日志服务。

## 验证与代码组织

```bash
pytest -q
ruff check .
ruff format --check .
# 真实 loopback HTTP + 真实子进程；生成器为模拟实现，不需要 GPU。
python tests/http_smoke.py
```

常规测试覆盖路由、鉴权、图片限制、累计转增量、thinking/工具标记分片、结构化结果、SSE 错误、断开取消、管理生命周期/超时/身份探测/冲突/文件锁。HTTP smoke 验证实际分段到达、断开传播、并发名额释放，以及真实子进程启动到停止的链路。它们不代表真实 GPU、模型权重或生产部署已经验证。

- `runtime/config.py`、`runtime/server.py`、`runtime/parsing.py`、`runtime/gemma.py`：引擎参数、vLLM 推理服务及 Qwen / Gemma 4 解析。
- `cli.py`、`__main__.py`：命令行入口。
- `manager.py`：本机模型子进程监督。
- `config.py`、`engine.py`：网关配置、引擎客户端与流协议。
- `chat.py`、`streaming.py`：消息转换、结果校验、增量解析与 SSE。
- `app.py`、`schemas.py`、`images.py`：HTTP 接口、请求校验和图片处理。

引擎接口实现参考 [vLLM AsyncLLM 官方文档](https://docs.vllm.ai/en/stable/api/vllm/v1/engine/async_llm/)；AsyncLLMEngine 在当前文档中作为兼容入口保留。本项目未在本机 GPU 实测具体 vLLM 版本。

## Embedding 与 Reranker 迁移

统一网关支持 `/v1/embeddings` 和 `/rerank`、`/v1/rerank`、`/v2/rerank`。模型进程使用 vLLM pooling，按模型独立启动；需要目标 Linux/CUDA 环境安装兼容模型的 vLLM。本地测试使用模拟上游，尚未验证 GPU 加载或实际推理。网关使用现有 `HARBOR_API_KEYS`、并发和请求大小限制；embedding 批次及 rerank 文档数量受 `HARBOR_MAX_BATCH_ITEMS` 限制。

迁移自旧 embedding 服务的格式规则支持 Qwen3-Embedding 8B、4B、0.6B、Qwen3-VL-Embedding-2B（兼容名 `qwen3-embedding-2b`）、EmbeddingGemma-300M 和 BGE-M3。`input_type` 默认 `raw`，也支持 `query` / `document`，以及 `instruction`、`title`。别名和原 Hugging Face ID 可解析到对应的已配置规范模型名；`dimensions`、`encoding_format` 等传给上游，具体支持情况取决于模型和 vLLM。变更格式或模型可能影响已保存向量的兼容性，检索端和索引端应采用一致配置。

### 独立进程与静态路由

先在 GPU 主机启动引擎（路径必须是已有本地目录，按实际模型与硬件调整参数）：

```bash
model-harbor engine --capability embedding --name qwen3-embedding-4b \
  --model-path /data3/Qwen3-Embedding-4B --port 5072 --gpu-id 1 \
  --gpu-util 0.3 --max-model-len 32768 --max-images-per-prompt 0

model-harbor engine --capability rerank --name qwen3-reranker-8b \
  --model-path /data3/Qwen3-Reranker-8B --port 5081 --gpu-id 1 \
  --gpu-util 0.4 --max-model-len 8192 --dtype bfloat16 --max-images-per-prompt 0
```

rerank 启动器沿用原 Qwen3-Reranker 原始权重的分类转换与 prompt 模板；不能将此配置视为任意 reranker 模型的通用适配。独立引擎不会自动注册，需在 `HARBOR_MODELS` **现有路由表**中追加，例如：

```json
"qwen3-embedding-4b": {"url": "http://127.0.0.1:5072", "capability": "embedding"},
"qwen3-reranker-8b": {"url": "http://127.0.0.1:5081", "capability": "rerank"}
```

上述片段须放入完整 JSON 对象，`HARBOR_MODELS` 会替换整张路由表。对于已启用鉴权的外部引擎，路由可设置 `api_key`；若上游的 served model name 与网关名不同，设置 `upstream_model`。自定义 embedding 路由名应另设 `embedding_model` 为上面支持的规范模型名，用于选择输入格式。原网关端口 5070/5080 不会自动启用；客户端需改为 Model Harbor 网关地址和相应模型名。

### 管理 API

启用已有管理配置后，可向 `/admin/engines` 提交与聊天相同的参数，增加 `capability`：

```json
{"name":"qwen3-embedding-4b","capability":"embedding","model_path":"/data3/Qwen3-Embedding-4B","port":5072,"gpu_id":"0","gpu_memory_utilization":0.8,"max_model_len":32768,"max_images_per_prompt":0}
```

自定义 embedding 名称需要提供 `embedding_model`；名称无法识别时也会尝试从模型目录推断。reranker 使用 `"capability":"rerank"`，并根据实际 GPU 配置 `dtype` 和长度。管理器以随机内部密钥请求 pooling 的 `/v1/models`，核对 served model name 后注册；聊天引擎仍使用实例 ID 探测。pooling 探测不具备聊天引擎同等的实例 ID 保证，端口检查与绑定之间仍有竞态。pooling 的内部密钥作为 vLLM 命令行参数传入，可能被同机有权限的进程查看；请限制服务器进程查看权限。启动、停止、日志和网关退出行为沿用现有管理 API 的限制。引擎默认仅绑定 loopback；需要远程访问时应配置网络隔离和鉴权。

Rerank 请求支持 `documents` 和旧字段 `texts`，返回 vLLM 的 `results` 与真实 `relevance_score`，`index` 对应原始输入；它沿用较新的 reranker 网关响应格式。更旧的合并服务 `/rerank` 返回的是 `{index, score}` 数组，客户端若依赖该格式需调整。旧合并服务依赖的 `rerank_manager.py` 在给定路径中不存在，未迁移其模拟分数实现。健康检查使用 pooling 的 `/metrics`，它证明端点可访问，不等于实际推理成功。

## LiquidAI d1-2B 决策引擎

`d1-2b` 使用独立 Transformers 进程，提供 `POST /v1/systemone`。网关按 `capability: decision` 路由，复用推理鉴权、并发限制、请求体限制、图片校验、健康检查和进程管理。模型通过 `AutoModel.from_pretrained(..., trust_remote_code=True)` 加载并调用 `system_one(state, questions, media=...)`，用法依据 [LiquidAI 模型卡](https://huggingface.co/LiquidAI/d1-2B#inference)。

服务器已提供的 `ocr_minicpm` 环境包含 Python 3.12、PyTorch 2.13.0+cu130、torchvision 0.28.0+cu130、Transformers 5.21.0，满足官方 Transformers >=5.19 的版本门槛。实际 GPU 加载和推理需在服务器确认。模型目录 `/data3/LiquidAI-d1-2B` 必须包含权重、config、tokenizer、校准文件及模型仓库的 Python 自定义代码，加载使用本地目录。

在服务器项目根目录执行，`--gpu-id 0` 按实际空闲 GPU 修改。决策引擎默认端口为 5091，省略 `--port` 时也使用此端口。

```bash
conda activate ocr_minicpm
python -m pip install -e .
python -m model_harbor engine \
  --name d1-2b --capability decision \
  --model-path /data3/LiquidAI-d1-2B \
  --port 5091 --gpu-id 0 \
  --dtype bfloat16 --trust-remote-code
```

项目提供 `.[decision]` 可选依赖供新环境安装。上述已有环境使用 `pip install -e .` 安装网关依赖和项目入口即可。

在服务器网关的 `HARBOR_MODELS` JSON 中追加以下条目，然后重启网关以读取路由配置。本地 `.env` 和 `.env.example` 已加入此条目。

```json
"d1-2b": {"url": "http://127.0.0.1:5091", "capability": "decision"}
```

已有 `HARBOR_MODELS` 中应包含全部实际使用的路由。若引擎和网关分布在不同主机，将 URL 改成网关可达的引擎地址。引擎支持 `HARBOR_ENGINE_TOKEN`，网关对应路由的 `api_key` 填写相同值。

通过网关调用，`YOUR_HARBOR_API_KEY` 替换为实际推理密钥，未启用鉴权时省略 Authorization 行。

```bash
curl http://127.0.0.1:5057/v1/systemone \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer YOUR_HARBOR_API_KEY' \
  -d '{
    "model": "d1-2b",
    "state": "账单扣了两次，请退回其中一笔。",
    "questions": {
      "refund": {"type": "noul", "instructions": "用户是否要求退款？"},
      "team": {
        "type": "choice", "instructions": "应该分配给哪个团队？",
        "criteria": {"billing": "账单及退款", "technical": "技术故障"}
      }
    }
  }'
```

返回模型的 `answers`、`usage`、网关模型名 `model` 和 `timing`。`timing.inference_ms` 是引擎调用 `system_one()` 的耗时，从拿到引擎执行锁后开始计时。`timing.gateway_ms` 从网关准备好请求后开始计时，包含等待网关并发名额、引擎处理和 HTTP 往返。两者单位均为毫秒。旧引擎未提供推理耗时时，`inference_ms` 为 `null`。

`questions` 支持 `noul`、`choice`（含 `multiple`）、`score`、`text`、`number`、`date`、`box`、`boxes`，`criteria`、`range`、`step`、`max` 等问题参数透传给模型。`state` 支持 JSON 值和 `null`。图片使用 `images: ["data:image/png;base64,..."]`，也可使用网关 `HARBOR_IMAGE_ALLOWED_HOSTS` 放行的图片 URL。每次最多 256 个问题，并受网关 `HARBOR_MAX_BATCH_ITEMS` 限制。本次接口支持文本及图片输入，视频输入和流式响应尚未接入。

决策引擎采用单卡、单模型实例串行推理，同一次请求中的问题由模型一起处理。dtype 默认 `bfloat16`，支持显式 `float16` 或 `float32`。通用 CLI 中的 vLLM 参数（`--gpu-util`、`--max-model-len`、`--max-num-seqs`、`--max-num-batched-tokens`、prefix caching 和 eager 开关）不作用于此 Transformers 引擎，输入长度由模型处理，显存用量随输入长度、图片和问题数量变化。当前拒绝量化及多 GPU 配置。客户端断开后，正在执行的 GPU 调用会完成并释放锁。

管理 API 同样接受 `capability: decision`，启动后的实例 ID 探测、路由注册、日志读取和停止流程沿用聊天引擎。管理进程使用网关的 Python 解释器，因此管理 d1-2B 时应从 `ocr_minicpm` 启动网关，并将 `/data3` 加入已配置的 `HARBOR_MODEL_ROOTS`。独立 CLI 方式允许网关和 d1 引擎分别使用各自环境。

```json
{
  "name": "d1-2b", "capability": "decision",
  "model_path": "/data3/LiquidAI-d1-2B",
  "port": 5091, "gpu_id": "0",
  "dtype": "bfloat16", "trust_remote_code": true
}
```

将上述请求体提交到现有 `POST /admin/engines`，使用管理密钥。`GET /v1/models?capability=decision` 可筛选决策模型。单独引擎的 `/internal/health` 在加载完成后返回 ready。CPU 测试覆盖协议、鉴权、图片处理、CLI 分流、模拟模型加载和管理生命周期，服务器 GPU 推理仍待验证。
