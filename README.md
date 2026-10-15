# Model Harbor

本地 MaaS（Model as a Service）网关，从 `tls-fine-tuning/api/qwen3_server.py` 重构迁移。统一向调用方提供模型发现、聊天、多模态、工具调用、批量生成与翻译能力；实际模型仍由独立的 GPU 推理引擎加载。

```text
客户端 / n8n / LangChain
        ↓ HTTP + 可选 Bearer API Key
Model Harbor :5057
        ↓ 按 model 路由，复用 HTTP 连接，限制并发
独立 Qwen 引擎 :5058 / :5059 / :5060
        /internal/generate + /internal/metrics
```

本仓库不包含模型权重、CUDA、vLLM 或旧训练项目依赖。当前适配器支持现有 Qwen 内部协议；任意标准 OpenAI 后端不能直接填入此配置。

## 本地启动

需要 Python 3.11+。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
python main.py
```

也可运行 `uvicorn main:app --host 127.0.0.1 --port 5057`。使用 uvicorn 命令时，监听地址由命令行参数控制。交互文档位于 `/docs`，OpenAPI 位于 `/openapi.json`。默认监听本机，可在未启动 GPU 引擎时启动网关；此时存活检查正常，就绪检查返回 503。

### 配置

环境变量优先于当前工作目录下的 `.env`；全部以 `HARBOR_` 为前缀。修改配置后重启。模型名称精确匹配，别名使用独立条目指向相同 URL。增加条目即可注册模型，无需修改业务路由代码。

| 变量 | 默认值 / 用途 |
| --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `5057` |
| `MODELS` | JSON 对象，模型名 → `{"url":"http://...","owned_by":"local"}` |
| `DEFAULT_MODEL` | `qwen3-8b`，必须已注册 |
| `API_KEYS` | `[]`，非空时所有模型、旧接口和就绪检查需要 Bearer Key |
| `CORS_ORIGINS` | `[]`，按需配置前端来源 |
| `MAX_CONCURRENCY` | `16`，每个网关进程共享的引擎调用并发上限 |
| `MAX_BATCH_ITEMS` | `256`，批量图片或翻译文本条数上限 |
| `TIMEOUT_SECONDS` | `600`，引擎 HTTP 超时 |
| `HEALTH_TIMEOUT_SECONDS` | `5`，指标探测超时 |
| `MAX_REQUEST_BYTES` | `100663296`，实际请求体上限（含 Base64 编码） |
| `MAX_IMAGE_BYTES` | `67108864`，单图片解码前字节上限 |
| `MAX_IMAGE_PIXELS` | `67108864`，单图片源像素上限 |
| `MAX_REQUEST_PIXELS` | `67108864`，一个请求内源图片像素总和上限 |
| `MAX_IMAGES_PER_PROMPT` | `10` |
| `IMAGE_ALLOWED_HOSTS` | `[]`，远程图片精确可信主机名列表；禁用重定向 |

例如只部署一个模型并启用鉴权：

```dotenv
HARBOR_MODELS='{"qwen-local":{"url":"http://127.0.0.1:5058"}}'
HARBOR_DEFAULT_MODEL=qwen-local
HARBOR_API_KEYS='["replace-with-a-long-random-secret"]'
```

默认关闭鉴权且只监听本机。对其他机器开放时，设置 `HARBOR_HOST=0.0.0.0`、配置 API Key，并通过反向代理提供 HTTPS。`/health/live`、`/docs` 和 OpenAPI 是公开的。API Key 是网关共享密钥，目前没有用户、计费、配额或租户管理。并发限制按进程计算；多个 worker 会分别占用额度。待处理 HTTP 请求由服务端排队，尚无持久任务队列。

远程图片使用可信主机名单；名单内主机及其 DNS 需要由部署方信任。通常直接提交 Base64 data URL。不会读取本地路径或 `file://`，不会自动下载任意客户端指定的 URL。

## 接口

| 路径 | 功能 |
| --- | --- |
| `GET /v1/models` | 列出全部已配置模型和别名（配置清单，不表示引擎已就绪） |
| `POST /v1/chat/completions` | 非流式聊天、多图、工具调用、thinking、JSON 输出 |
| `POST /v1/responses` | 无状态、非流式 Responses 子集 |
| `POST /api/qwen_vl/generate_batch` | 保留旧批量接口，新增可选 `model` |
| `POST /api/inference/qwen_translate` | 保留旧翻译接口，新增可选 `model` |
| `GET /api/qwen_vl/metrics?model=...` | 指定模型的引擎指标 |
| `GET /api/qwen_vl/health?model=...` | 引擎指标探测及队列/KV cache 过载判断 |
| `GET /health/live` | 网关进程存活 |
| `GET /health/ready` | 检查所有配置引擎的指标端点，任一个失败返回 503 |

就绪检查是引擎指标可达性检查，不能替代真实推理验证。同一引擎 URL 的别名只探测一次。旧健康检查保留 waiting > 20、swapped > 0、缓存 > 95% 的阈值。

### 聊天

```bash
curl http://127.0.0.1:5057/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer replace-with-a-long-random-secret' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"你好，请介绍一下自己"}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

未启用 API Key 时可省略 Authorization。图片使用标准 `image_url` 内容项，例如 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`。图片转换为 RGB/JPEG，小于 28 像素的边补白，不更改引擎自身的缩放策略。

支持 `tools`、`tool_choice`（auto/none/required/指定 function），保留 assistant 工具调用历史、tool_call_id 和工具结果。强制工具调用缺失、模型调用未提供的工具时返回 502。`response_format` 支持 `json_object` 和 `json_schema`；采用提示词约束并校验模型输出，不满足格式或 schema 返回 502，不伪造兜底答案。Schema 仅允许本地引用，不支持 `$id` 和外部引用。

thinking 优先级：顶层 `enable_thinking` → 顶层 `chat_template_kwargs` → 嵌套 `extra_body.chat_template_kwargs` → `extra_body.enable_thinking` → false。OpenAI SDK 的 `extra_body` 通常会合并到请求顶层，两种写法均支持。

当前内部引擎无法流式生成，`stream=true` 明确返回 400。未支持的请求字段返回 422，避免静默忽略控制参数。HTTP 错误体使用 FastAPI `detail` 格式；并非 OpenAI 全协议实现。

### Responses 子集

```bash
curl http://127.0.0.1:5057/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"input":"你好","instructions":"简短回答","max_output_tokens":128,"store":false}'
```

支持文本 input、message 列表，以及 `input_text` / `input_image` 内容项，返回 `object=response` 和 `output`，不再把聊天响应冒充 Responses。支持 `model`、`instructions`、`max_output_tokens`、`temperature`、`top_p`。不支持存储、previous_response_id、工具调用、流式、后台任务；额外字段和 `store=true` 会被拒绝。工具调用请使用聊天接口。

### 旧接口迁移差异

- 原聊天默认 5058、批量与翻译硬编码 5060；现在所有接口统一通过 `model` 路由，省略时采用 `HARBOR_DEFAULT_MODEL`。原批量/翻译调用如需保持 5060，显式传 `"model":"qwen3.8-27b-fp8"`。
- 未知模型返回 404，不再回退到另一个模型；模型目录列出全部配置条目。
- 批量调用按输入顺序返回。任一子任务失败会使整个 HTTP 请求失败，已经执行的子任务不会回滚；不再以成功状态和空字符串掩盖错误。调用方重试会重复已完成的推理。
- 翻译的 `batch_size` 现在生效，并受全局并发上限限制。保留原默认 `num_beams=1` / `diversity_penalty=0`，其他 beam-search 值会被拒绝，因为底层引擎没有实现它们。
- 保留默认历史模型名 `qwen3.8-27b-fp8`；它只是路由标识，不代表已核验实际加载模型的名称或版本。
- 无消息或无效消息不再自动变成 Hello；错误 JSON/参数返回 422。旧的 `prompt` 聊天输入请改为 `messages`。

## Docker

```bash
docker build -t model-harbor .
```

Linux 主机引擎可使用 host 网络，使默认 loopback 路由仍有效：

```bash
docker run --rm --network host \
  -e HARBOR_API_KEYS='["replace-with-a-long-random-secret"]' model-harbor
```

macOS Docker Desktop 使用宿主机地址 `host.docker.internal`：

```bash
docker run --rm -p 127.0.0.1:5057:5057 \
  -e HARBOR_DEFAULT_MODEL=qwen-local \
  -e HARBOR_MODELS='{"qwen-local":{"url":"http://host.docker.internal:5058"}}' \
  -e HARBOR_API_KEYS='["replace-with-a-long-random-secret"]' model-harbor
```

容器内部的 `127.0.0.1` 指向容器自身。引擎须监听容器可达的地址，并通过网络规则限制对外访问。该镜像仅部署网关，不需要 GPU。

## 开发验证

```bash
pytest -q
ruff check .
ruff format --check .
```

测试通过 MockTransport 模拟现有内部引擎，不加载模型，不代表真实 GPU、生产部署或客户端端到端验证。原服务文件保持不变；验证新网关后，可将调用方 base URL 切到新进程。

## 代码组织

- `main.py`：启动与 uvicorn 兼容入口。
- `model_harbor/config.py`：环境配置与模型注册表。
- `model_harbor/engine.py`：内部推理协议、连接复用、并发与错误处理。
- `model_harbor/chat.py`：消息转换、工具调用、thinking 和结构化输出。
- `model_harbor/images.py`：图片输入、安全限制与预处理。
- `model_harbor/schemas.py`：请求协议与校验。
- `model_harbor/app.py`：应用生命周期、鉴权、接口、批量执行与健康检查。

下一类模型能力（如 embedding、rerank 或标准 OpenAI 推理后端）可新增适配器和对应请求协议，不应混入 Qwen 消息转换流程。
