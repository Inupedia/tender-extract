<div align="center">

# tender-extract

**面向中文采购 / 招投标文档的结构化抽取引擎。**

规则与结构抽取优先，低置信与缺失字段按上下文批量合并 LLM 复核；字段、人员与证书全量保留页码、原文与 PDF 坐标证据。

<p>
  <img src="https://img.shields.io/badge/Release-v0.4.0-0969DA?style=flat-square" alt="Release v0.4.0">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/FastAPI-HTTP_API-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI HTTP API">
  <img src="https://img.shields.io/badge/Docker-GHCR_(amd64_%7C_arm64)-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker GHCR">
  <img src="https://img.shields.io/badge/GitHub_Actions-tested-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="GitHub Actions tested">
  <img src="https://img.shields.io/badge/Formats-PDF%20%7C%20DOCX%20%7C%20Markdown%20%7C%20TXT-57606A?style=flat-square" alt="PDF DOCX Markdown TXT">
</p>

</div>

<p align="center">
  <img src="./assets/acceptance-benchmark.svg" width="100%" alt="tender-extract v0.4.0 真实文档验收：13 份真实 PDF、911 页、77/77 语义断言通过、95.4% PDF BBox 覆盖率、运行失败文档 0">
</p>

## 先看它能得到什么

仓库里的 [`examples/example.pdf`](examples/example.pdf) 是一份 10 页政府采购文件。在不调用任何 LLM 的纯确定性模式下，流水线可直接输出细分语义字段与规范化值：

```text
项目名称    合肥市公安局瑶海分局雪亮工程支网一期、二期、三期运维服务采购项目
项目编号    2024BFFFZ01583
采购人      合肥市公安局瑶海分局
代理机构    合肥市政府采购中心
预算金额    437.677万元  (normalized: 4376770.00)
最高限价    437.677万元  (normalized: 4376770.00)
截止时间    2024年7月1日17时30分  (normalized: 2024-07-01T17:30)
联系电话    055166223642
```

它不是简单的 `key: value`。每个字段、人员（`personnel`）和证书（`certificates`）都保留可溯源的结构化定位：

```json
{
  "budget_amount": {
    "primary_value": "437.677万元",
    "confidence": 0.95,
    "values": [
      {
        "value": "437.677万元",
        "unit": "万元",
        "normalized_value": "4376770.00",
        "location": {
          "document_id": "example.pdf",
          "page": 3,
          "line_start": 48,
          "line_end": 48,
          "source_text": "437.677 万元",
          "bbox": {
            "x0": 162.4,
            "y0": 214.8,
            "x1": 231.9,
            "y1": 228.1,
            "page_width": 595.32,
            "page_height": 841.92,
            "coordinate_system": "pdf_points_top_left"
          }
        }
      }
    ]
  }
}
```

上层业务系统可以直接串起完整阅读器联动链路：

```text
字段 / 人员 / 证书 → 来源文件 → 页码 → 原文片段 → PDF 坐标定位 / 高亮
```

## 最快开始：Docker

直接使用 GHCR 多架构镜像（支持 `linux/amd64` 与 Apple Silicon `linux/arm64`），无需本地配置 Python 环境：

```bash
IMAGE=ghcr.io/inupedia/tender-extract-server:0.4.0

docker pull "$IMAGE"
docker run --rm \
  -p 8000:8000 \
  -v tender-extract-cache:/data/cache \
  "$IMAGE"
```

上传一份 PDF：

```bash
curl -s \
  -F "file=@examples/example.pdf" \
  "http://localhost:8000/v1/extract?llm_provider=none"
```

启动后可直接打开 `http://localhost:8000/docs` 查看交互式 OpenAPI 文档。

> `latest` 跟随最新正式版本；生产部署建议固定到语义化版本标签（如 `ghcr.io/inupedia/tender-extract-server:0.4.0`）。推送 Git tag `vX.Y.Z` 会自动测试并发布 `:X.Y.Z` 与 `:latest`。

[查看 GHCR 镜像版本](https://github.com/Inupedia/tender-extract/pkgs/container/tender-extract-server)

## 抽取流程

```text
PDF / DOCX / Markdown / TXT
            │
            ▼
  单次解析 + 页面几何坐标索引
            │
            ▼
  规则抽取 + 动态自定义字段 (custom_fields)
        │                   │
   高置信直接输出       低置信 / 冲突 / 缺失
        │                   │
        │                   ▼
        │       同上下文批量 LLM + SQLite 缓存
        │                   │
        └─────────┬─────────┘
                  ▼
     审计合并 + 全量证据定位 (字段/人员/证书)
                  │
                  ▼
             结构化 JSON
```

- **单次 PDF 解析**：首次打开 PDF 时同步构建页面字符区间与行/Span 几何索引，证据定位阶段无需二次打开 PDF，兼容跨行折行与字间空格文本的 `bbox` 计算，并避免跨页重复值误落首页。
- **按需批量 LLM**：仅低置信、冲突或缺失字段触发 LLM；同一模块/上下文的多个待抽字段自动合并为单次 JSON 批量请求，结果按单字段粒度写入并发安全的 SQLite WAL + TTL + LRU 缓存。

## 核心能力

| 能力 | 做什么 |
|---|---|
| **混合抽取** | 规则、词典、NER 与按上下文批量合并的 LLM 复核组合使用，支持动态自定义字段（`custom_fields`） |
| **语义细分** | 独立区分 `budget_amount`（预算金额）、`max_price_limit`（最高限价）、`bid_amount`（报价）、`deposit`（保证金）、`tenderer`（采购人）、`procurement_agent`（代理机构） |
| **全量证据定位** | 字段、人员（`personnel`）与证书（`certificates`）均保留文件、页码、章节、原文与 PDF `bbox` |
| **项目级多文件** | 招标文件、补遗、澄清、多个投标人文件统一处理（CLI 与 HTTP `/v1/package/extract`），自动处理版本替代与投标人隔离 |
| **人工复核** | 接受、修改、驳回低置信结果，并回流为 Gold 标注数据 |
| **质量评测** | Precision / Recall / F1 评测与 CI 质量门禁 |
| **生产级服务** | 无状态组件单例复用、SQLite WAL + TTL 缓存、常量时间 API Key 鉴权、Docker 双架构镜像 |

### 当前支持

| 项目 | 支持情况 |
|---|---|
| 文档格式 | PDF、DOCX、Markdown、TXT |
| 扫描件 | 可选 PaddleOCR；轻量 Server 镜像默认关闭 OCR 以保持小体积 |
| LLM | OpenAI、Azure OpenAI、Claude、Gemini、DeepSeek、通义千问、Kimi、GLM、Doubao、SiliconFlow、OpenRouter、Groq、Together、Mistral、xAI、NVIDIA NIM、Ollama、vLLM、LM Studio，以及任意 OpenAI-compatible endpoint |
| 隐私与安全 | 默认脱敏身份证号等敏感信息（含证据 `source_text`）；云端 LLM 出站前自动脱敏，本地推理端点自动直连且不破坏原文 |

## HTTP 服务

```text
GET  /healthz             健康检查
GET  /v1/info             版本与运行时能力发现
GET  /v1/providers        Provider 发现与配置元数据
POST /v1/extract          单文件结构化抽取（支持 ?custom_fields=[...] 动态字段）
POST /v1/extract/batch    多文件批量独立抽取（复用引擎与 SQLite+TTL 缓存）
POST /v1/package/extract  项目级多文件标书包抽取（补遗版本替代与多投标人隔离）
```

<details>
<summary><strong>动态传入自定义抽取字段（Custom Fields）</strong></summary>

无需重新部署服务，上层系统可按请求动态传入自定义正则或 LLM 抽取字段：

```bash
curl -s -G "http://localhost:8000/v1/extract" \
  --data-urlencode 'llm_provider=deepseek' \
  --data-urlencode 'custom_fields=[{"name":"warranty_period","description":"质保期或免费维护期","patterns":["质保期[：:]\\s*([^，。\\n]{2,20})"]},{"name":"payment_schedule","description":"付款节点与比例"}]' \
  -F "file=@examples/example.pdf"
```

</details>

<details>
<summary><strong>通过 HTTP 抽取多文件项目包（招标 + 补遗 + 多家投标文件）</strong></summary>

```bash
curl -s \
  -F 'manifest={"package_id":"proj-2026-01","documents":[{"id":"tender-v1","path":"tender.pdf","role":"tender"},{"id":"amend-v2","path":"amendment.pdf","role":"amendment","revision":2},{"id":"bid-a","path":"bid_a.pdf","role":"bid","bidder":"A公司"},{"id":"bid-b","path":"bid_b.pdf","role":"bid","bidder":"B公司"}]}' \
  -F "files=@tender.pdf" \
  -F "files=@amendment.pdf" \
  -F "files=@bid_a.pdf" \
  -F "files=@bid_b.pdf" \
  "http://localhost:8000/v1/package/extract?llm_provider=none"
```

> 安全约束：`manifest` 中的 `path` 仅允许绑定本次请求上传的文件名，拒绝访问容器或宿主机本地未上传路径。

</details>

<details>
<summary><strong>给服务增加 API Key</strong></summary>

```bash
IMAGE=ghcr.io/inupedia/tender-extract-server:0.4.0

docker run --rm -p 8000:8000 \
  -e TENDER_SERVER_API_KEY=your-secret \
  "$IMAGE"
```

调用时传入请求头：

```text
X-API-Key: your-secret
```

</details>

<details>
<summary><strong>在容器中启用 LLM Provider 与持久化 SQLite 缓存</strong></summary>

以 DeepSeek 为例：

```bash
IMAGE=ghcr.io/inupedia/tender-extract-server:0.4.0

docker run --rm -p 8000:8000 \
  -e DEEPSEEK_API_KEY=your-key \
  -e TENDER_SERVER_LLM_PROVIDER=deepseek \
  -e TENDER_SERVER_LLM_MODEL=deepseek-chat \
  -e TENDER_SERVER_CACHE_TTL_HOURS=24 \
  -v tender-extract-cache:/data/cache \
  "$IMAGE"
```

SiliconFlow、OpenAI、Gemini、Claude 等 Provider 只需替换 provider/model 与对应环境变量；也可通过请求头 `X-LLM-API-Key` 为单次 HTTP 请求提供上游模型密钥（响应中永不回显）。

</details>

## 本地 CLI

要求 Python **3.12+**。

```bash
git clone https://github.com/Inupedia/tender-extract.git
cd tender-extract

uv sync --extra pdf --extra docx
uv run tender-extract extract examples/example.pdf --out out
```

批量处理目录：

```bash
uv run tender-extract extract ./documents --pattern "*.pdf" --out out
```

## LLM 复核（可选）

内置 Registry 覆盖主流云模型、本地运行时和任意 OpenAI-compatible endpoint：

```bash
uv run tender-extract providers
```

例如 DeepSeek：

```bash
export DEEPSEEK_API_KEY=your-key

uv run tender-extract extract examples/example.pdf \
  --llm deepseek \
  --model deepseek-chat \
  --out out
```

任意本地或企业网关 OpenAI-compatible 服务（本地/私网地址自动绕过系统代理直连）：

```bash
uv run tender-extract extract examples/example.pdf \
  --llm openai_compat \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B \
  --out out
```

更完整的 Provider、环境变量、批量合并与缓存配置见 [`docs/llm-providers.md`](docs/llm-providers.md)。

## 一个项目有很多文件

真实项目经常包含多份文件与多个版本：

```text
某项目/
├── 招标文件.pdf
├── 补遗01.pdf
├── 澄清01.pdf
├── A公司投标文件.pdf
└── B公司投标文件.pdf
```

除了 HTTP `POST /v1/package/extract`，本地也可以通过 `tender-package` CLI 校验和抽取整个标书包：

```bash
uv run tender-package validate package.yaml
uv run tender-package extract package.yaml --out out/package.json
```

补遗中的新值自动按角色与版本优先级覆盖旧值，同时保留全部历史版本证据；不同投标人的报价与资质严格隔离。详见 [`docs/tender-package.md`](docs/tender-package.md)。

## 人工复核与质量闭环

```bash
uv run tender-review run examples/example.pdf --queue .review/queue.jsonl
uv run tender-review export --queue .review/queue.jsonl --out eval/gold-reviewed.jsonl
uv run tender-extract eval eval/gold-reviewed.jsonl
```

CI 质量门禁默认校验多场景 Gold 集（`eval/gold.jsonl`）：

```bash
uv run tender-extract eval eval/gold.jsonl --fail-under 1.0
```

## 真实文档验收如何复现

仓库提交了一套真实公开采购 / 招投标 PDF 验收集，覆盖安徽、北京、陕西、河南、上海等地区，共 **13 份 / 911 页**。`v0.4.0` 在关闭 LLM 的纯确定性模式下实测指标如下：

| 指标 | 结果 |
|---|---:|
| 真实 PDF 文档 | **13 份（911 页）** |
| 抽取出结构化字段总数 | **101 个（平均 7.77 个/份）** |
| 字段语义验收断言（[`acceptance-expectations.json`](examples/acceptance-expectations.json)） | **77 / 77 全部通过** |
| 页级证据 PDF `bbox` 坐标覆盖率 | **95.4%（251 / 263）** |
| GitHub Actions 耗时 / 吞吐（`ubuntu-latest`） | **27.21 秒 / 33.48 页/秒** |
| 本地 Apple Silicon 实测耗时 / 吞吐 | **9.90 秒 / 92.03 页/秒** |
| 运行失败文档 | **0** |

> 实际吞吐受 CPU、磁盘、OCR 开关及 PDF 版式复杂度影响。

来源 URL、页数与 SHA256 记录在 [`examples/public-corpus.lock.json`](examples/public-corpus.lock.json)。本地复现：

```bash
uv run python scripts/acceptance_corpus.py \
  --examples examples \
  --min-pdfs 13 \
  --report artifacts/real-pdf-acceptance.json
```

## 文档

- [LLM Provider 配置](docs/llm-providers.md)
- [证据定位](docs/evidence.md)
- [项目级多文件处理](docs/tender-package.md)
- [人工复核](docs/human-review.md)
- [质量评测](docs/evaluation.md)

## 许可证

MIT
