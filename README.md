# ucor-xe

`ucor-xe` 是面向 Intel Arc（DG2 / Alchemist，主目标为 Arc A380 6 GiB GDDR6）编写的 C++20 专用推理引擎与 HTTP 服务，用于运行 `baidu/Unlimited-OCR-2`（`revision cb16b920ec2249c4b280f3aa67942e00b5099122`），提供本地命令行解析、性能基准测试以及兼容 MinerU v4 协议的文档解析 HTTP 接口。

模型结构由 SAM + CLIP 双视觉编码器（`SAM` 12 层 + `CLIP` 24 层 + 线性投影器）与 12 层 MoE 语言模型（第 0 层为稠密 MLP，第 1–11 层为 64 路由专家 + 2 共享专家，每 token 激活 6 个专家）组成，注意力部分采用带 Page2D RoPE 的 DASH SR-SWA 稀疏注意力。

---

## 核心架构与技术特性

### 1. 双执行后端与内核编译缓存

- **运行时后端**：支持 Intel Level Zero（1.34+，默认 `--backend auto` 优先选择）与 OpenCL 3.0（Intel NEO）。
- **离线内核编译**：全部 18 个 OpenCL 内核源文件（共 85 个 SIMD8 入口）在初始化阶段通过 `libocloc.so` 编译为原生 DG2 `zebin`，并按编译键哈希缓存至 `$XDG_CACHE_HOME/ucor-xe/l0/`（未设置 `XDG_CACHE_HOME` 时回退至 `~/.cache/ucor-xe/l0/`）。
- **命令队列与重放机制**：Decode 与推测验证（Verify）热路径在 Level Zero 下使用 Regular Command List 完成单次录制与多次提交重放（涵盖固定地址主机暂存 H2D 拷贝、12 层计算与结果 D2H 回读）；其余阶段通过 In-Order Immediate Command List 提交执行；OpenCL 后端对应支持 `cl_khr_command_buffer`。可通过 `--no-cmd-buf` 关闭命令列表/命令缓冲重放。

### 2. 静态四池显存管理与 `.uocr` 打包格式

为适配 256 MiB Small-BAR 显存环境并避免推理期间动态分配，模型权重、KV 缓存与运行时工作区统一划分到 4 个静态设备内存池（`P0`–`P3`）：

| 格式版本 | 魔数 | 张量数 | 设备池容量 (`P0` / `P1` / `P2` / `P3`) | HOST 段 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| v1 | `UOCRXE01` | 2,819 | 1,280 / 1,600 / 896 / 1,224 MiB（总计 5,000 MiB） | 无 | 原始 4 池布局，`KV` 容量 16,384 槽 |
| v2（推荐） | `UOCRXE02` | 2,771 | 960 / 1,052 / 1,164 / 724 MiB（总计 3,900 MiB） | 330,956,800 B | 裁剪 48 条未使用的 `self_attn.indexer.*`；`model.embed_tokens.weight` 置于 HOST 段通过只读 `mmap` 按需查表；注意力投影、第 0 层 MLP、共享专家与 `lm_head.weight` 量化为 `W4G64_DG2` |

- **KV 缓存与分页换出**：v2 内置 1,024 个物理块 × 32 token（总计 32,768 槽）的分头对称量化 `INT8 KV` 缓存（`K8`/`KScale` 位于 `P1`，`V8`/`VScale` 位于 `P2`，`IndexK`/`KBar` 位于 `P3`），并支持按需主机换出与恢复。

### 3. 计算精度、批解码与无损推测解码

- **量化矩阵乘路径**：
  - `W4A16`（默认）：权重量化为 `W4G64_DG2`（每 8×64 块 272 字节，含 8 个 FP16 scale 与 4-bit 权重），以 FP16 `XMX DPAS` 执行。
  - `W4A8`（`--w4a8`，仅 v2 模型支持）：激活值按行动态量化为 INT8，使用原生 INT8 `dpas.8x8` 指令计算。
- **并发与串行模式**：
  - 独立多页批解码（默认 `--batch-pages 15`，范围 `1..16`）：将多个独立页槽位打包执行单步前向。
  - 双页滑窗串行基线（`--strict-serial`）：保留跨页滑窗串行语义，与 `--batch-pages` 互斥。
- **无损推测解码**：集成基于文档内实时跨槽 n-gram 与 HTML/LaTeX/`<BLOCK>` 结构栈的起草器，通过 `P‖g0` 单次前向验证，输出与 `--no-speculative` 逐字节等价。

### 4. 视觉编码与文档流水线

- 使用 MuPDF 为工作线程分配独立上下文，支持多页并发光栅化。
- 多页文档（原文档总页数 > 1）每页使用单张 `1024×1024` 全局视图；单页文档启用动态分块裁图（`tile_size = 640`）。
- 支持成对多页 Prefill 与按原始页序交付结果。

---

## 目录结构

```text
.
├── CMakeLists.txt              # CMake 构建配置（C++20）
├── flake.nix                   # Nix Flake 构建与开发环境定义
├── include/ucor/               # 公共头文件
│   ├── drafter.hpp             # 推测解码起草器
│   ├── format.hpp              # UOCRXE01 / UOCRXE02 二进制格式定义与校验
│   ├── kernels.hpp             # GPU 内核调度封装
│   ├── llm_engine.hpp          # 12 层 MoE 语言模型与 INT8 KV 引擎
│   ├── mineru_server.hpp       # MinerU v4 兼容 HTTP 服务接口与配置
│   ├── ocl_runtime.hpp         # Level Zero / OpenCL 运行时抽象
│   ├── tokenizer.hpp           # BPE 分词器
│   ├── uocr_loader.hpp         # .uocr 模型加载器
│   ├── vision_encoder.hpp      # SAM / CLIP 视觉编码器
│   └── window_manager.hpp      # 文档分页、批调度与滑窗管理
├── kernels/                    # 18 个 OpenCL C 内核源文件（.cl）
├── src/                        # C++20 核心实现与 CLI 入口（main.cpp）
├── web/                        # Svelte 5 网页界面与 OpenAPI 规范
└── tools/                      # 模型打包（pack_uocr.py）与参考张量导出脚本（dump_golden.py）
```

---

## 环境要求与构建

### 硬件与系统前提

- **GPU**：Intel Arc（DG2 / Alchemist，支持 XMX DPAS 与 SIMD8；已在 Intel Arc A380 6 GiB、256 MiB Small-BAR 环境验证）。
- **驱动与运行时**：Linux `i915` 内核驱动、Intel Compute Runtime（NEO，含 `libocloc.so`）、Level Zero Loader（`>= 1.34`）与 OpenCL ICD。
- **软件依赖**：C++20 编译器（GCC）、CMake（`>= 3.20`）、Ninja、`nlohmann_json`、`libpcre2-8`、`mupdf`、`libcurl`（`>= 7.85`）、`libzip`、`cpp-httplib`（`>= 0.66.0`）、`OpenSSL`（`Crypto`）。

### 使用 Nix Flake 构建（推荐）

`flake.nix` 锁定构建依赖与 `libocloc.so` 路径（`x86_64-linux`）。Nix 先获取并校验 npm 依赖缓存，再在沙箱内离线构建前端。默认包包含 `bin/ucor-xe`、`share/ucor-xe/kernels/` 与 `share/ucor-xe/web/`。

```bash
nix build

# 仅构建网页静态文件
nix build .#web

# 或进入开发 Shell 手动编译
nix develop -c cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
nix develop -c cmake --build build
```

开发 Shell 提供 Node.js 24。进入 `web/` 后运行 `npm ci` 安装依赖，再运行 `npm run dev`、`npm run check` 或 `npm run build`。

### 使用系统 CMake 构建

若系统已安装全部依赖库与头文件，可直接通过 CMake 构建。若需随程序安装网页界面，请先用 Node.js 24 构建静态文件：

```bash
(cd web && npm ci && npm run build)
```

CMake 默认从 `web/build/` 安装网页文件。若使用已有的静态构建，请在配置时传入 `-DUCOR_XE_WEB_BUILD_DIR=/path/to/web-build`，指向包含 `index.html` 的目录。未找到该文件时，CMake 默认跳过网页界面。配置 `-DUCOR_XE_REQUIRE_WEB_UI=ON` 后，缺少该文件会导致配置失败。Nix 默认包启用此选项。

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUCOR_XE_OCLOC_LIB=/path/to/libocloc.so
cmake --build build
```

> 说明：如未指定 `-DUCOR_XE_OCLOC_LIB`，CMake 会读取环境变量 `UCOR_XE_OCLOC_LIB` 或在系统库路径中查找 `libocloc`。安装时内核目录默认安装至 `${CMAKE_INSTALL_DATADIR}/ucor-xe/kernels`；在源码目录直接运行构建产物时，可通过 `--kernels ./kernels` 指定内核路径。

---

## 模型打包（`tools/pack_uocr.py`）

推理前需将 HuggingFace 上游权重 `baidu/Unlimited-OCR-2`（`revision cb16b920ec2249c4b280f3aa67942e00b5099122`）打包为 `.uocr` 文件。打包脚本依赖 Python 3 与 `numpy`。

### 打包为 v2 格式（推荐）

```bash
python3 tools/pack_uocr.py \
  --model-dir /path/to/Unlimited-OCR-2 \
  --output /path/to/unlimited-ocr-2.v2.uocr \
  --format v2
```

### 打包为 v1 格式

```bash
python3 tools/pack_uocr.py \
  --model-dir /path/to/Unlimited-OCR-2 \
  --output /path/to/unlimited-ocr-2.v1.uocr \
  --format v1 \
  --lm-head-dtype fp16
```

### 常用参数与校验机制

| 参数 | 说明 |
| :--- | :--- |
| `--model-dir PATH` | 上游权重目录（须包含 `model.safetensors.index.json`、两个官方分片及 `config.json` / `tokenizer*.json` / `special_tokens_map.json`） |
| `--output PATH` | 输出 `.uocr` 文件路径（除 `--dry-run-layout` 外必填） |
| `--format v1\|v2` | 目标格式版本，默认 `v1`；`v2` 强制要求 `--lm-head-dtype w4g64` |
| `--lm-head-dtype fp16\|w4g64` | `lm_head.weight` 精度（`v1` 默认 `fp16`，`v2` 默认且仅支持 `w4g64`） |
| `--allow-unverified-revision` | 允许 JSON 与分片哈希不同于锁定 revision（张量名称、形状、dtype 与布局仍执行严格校验） |
| `--dry-run-layout` | 仅基于索引文件校验段布局与 SHA-256 偏移清单，不写输出文件 |

打包过程会校验 `UOCRXE01` / `UOCRXE02` 段布局字节数与偏移清单 SHA-256（`v2` 为 `c7611c3cda036b14524ad0d607f9d9076f551b0cfd124f33e1b24a4da9f04b3a`），并执行原子临时文件替换写入。

---

## CLI 使用说明

`ucor-xe` 提供 `parse`、`bench`、`serve` 三个子命令：

```bash
ucor-xe parse INPUT --model FILE [-o OUTPUT.md|OUTPUT.zip] [--dump-golden DIR] [--profile]
ucor-xe bench --model FILE [IMAGE_OR_PDF] [--decode-tokens N] [--profile] [--ignore-eos]
ucor-xe serve --model FILE [--host ::] [--port 8000] [--token TOKEN] \
              [--public-base-url URL] [--data-dir DIR] [--web-dir DIR] [--webhook-uid UID] \
              [--retention-seconds 86400] [--max-file-bytes BYTES] \
              [--allow-insecure-no-auth] [--allow-private-urls]
```

### 通用与推理选项

| 参数 / 环境变量 | 适用子命令 | 说明 |
| :--- | :--- | :--- |
| `--model FILE` / `UCOR_XE_MODEL` | 全部 | 指定 `.uocr` 模型文件路径 |
| `--kernels DIR` | 全部 | 指定 OpenCL `.cl` 内核目录（默认使用安装路径或 `./kernels`） |
| `--backend auto\|l0\|ocl` | 全部 | 指定执行后端：`auto`（默认，优先 Level Zero）、`l0` 或 `ocl` |
| `--w4a8` | 全部 | 启用 `W4A8` INT8 DPAS 计算路径（仅 v2 模型支持） |
| `--batch-pages N` | 全部 | v2 独立多页并发批大小，范围 `1..16`，默认 `15`（与 `--strict-serial` 互斥） |
| `--strict-serial` | 全部 | 启用双页滑窗串行解码模式（与 `--batch-pages` 互斥） |
| `--no-speculative` | `parse`、`serve` | 关闭无损推测解码 |
| `--no-cmd-buf` | 全部 | 关闭 Level Zero Regular Command List 重放 / OpenCL Command Buffer |
| `-o, --output FILE` | `parse` | 输出路径，后缀须为 `.md` 或 `.zip`（默认将输入后缀替换为 `.md`） |
| `--dump-golden DIR` | `parse` | 导出视觉参考张量与 `tensors.json` 至指定目录 |
| `--decode-tokens N` | `bench` | 指定最大解码步数（`1..4096`，默认 `16`） |
| `--ignore-eos` | `bench` | 忽略 EOS token，持续解码至 `--decode-tokens` 上限 |
| `--profile` | `parse`、`bench` | 启用内核级耗时统计（开启时自动禁用命令列表重放） |
| `--host` / `--port` | `serve` | 监听地址（默认 `::`）与端口（默认 `8000`） |
| `--token` / `UCOR_XE_TOKEN` | `serve` | Bearer 鉴权令牌 |
| `--public-base-url URL` | `serve` | 对外返回的上传/下载 URL 前缀 |
| `--data-dir DIR` | `serve` | 任务工作目录（默认 `tasks`） |
| `--web-dir DIR` / `UCOR_XE_WEB_DIR` | `serve` | 指定网页静态文件目录 |
| `--webhook-uid UID` / `UCOR_XE_WEBHOOK_UID` | `serve` | 回调校验使用的 `webhook_uid` |
| `--retention-seconds N` | `serve` | 任务与结果保留时长，默认 `86400` 秒 |
| `--max-file-bytes BYTES` | `serve` | 单文件上传大小上限（字节，默认 `200 MiB`） |
| `--allow-insecure-no-auth` | `serve` | 允许无 `--token` 监听非回环地址 |
| `--allow-private-urls` | `serve` | 允许拉取内网/私有地址 URL 的待解析文件 |
| `UCOR_XE_STATS=1` | 运行时 | 在标准错误输出各阶段耗时（`vision`、`prefill`、`decode`）、步数、推测命中数与图重放统计 |
| `XDG_CACHE_HOME` | 运行时 | 指定内核二进制缓存根目录（实际目录为 `$XDG_CACHE_HOME/ucor-xe/l0/`） |

---

## 内置网页界面

`ucor-xe serve` 在 `/` 提供 Svelte 5 静态页面，通过同源 MinerU v4 批量 API 提交文件与查询结果。页面支持拖拽上传 PDF 或图片，可开关公式与表格识别，并指定从 1 开始的页码范围。

浏览器用原生 `DecompressionStream` 解压结果 ZIP。页面可查看 Markdown、KaTeX 公式、表格与 JSON，并对照原始 PDF 或图片。结果支持下载 ZIP 与 Markdown。启用 Bearer 鉴权时，在界面中填写服务端令牌。界面的 API 文档页读取同源 `/openapi.json`。

静态文件目录按以下顺序选择：

1. 显式指定的 `--web-dir DIR`，不自动回退。
2. `UCOR_XE_WEB_DIR` 环境变量指向的现有目录。
3. 编译时配置的安装路径，默认为 `${CMAKE_INSTALL_FULL_DATADIR}/ucor-xe/web`。
4. 可执行文件所在目录的 `../share/ucor-xe/web`。

第 3、4 项仅在目录内存在 `index.html` 时生效。未找到可用目录时，服务只提供 HTTP API。本地开发可显式传入 `--web-dir web/build`。

---

## HTTP API（MinerU v4 兼容）

`ucor-xe serve` 实现了 MinerU v4 异步任务与批量文件接口：

### 鉴权与配额约束

- **Bearer 鉴权**：配置 `--token` 或 `UCOR_XE_TOKEN` 后，MinerU v4 接口校验 `Authorization: Bearer <token>`（使用恒定时间比对）。静态文件、`GET /health`、`PUT /uploads/{upload_token}` 与 `GET|HEAD /results/{download_token}.zip` 不校验 Bearer 令牌。鉴权失败返回 HTTP `401` 与 `{"success":false,"msgCode":"A0202","msg":"user authenticate failed"}`。
- **服务约束**：
  - 待处理任务队列上限：`256`（`kMaxPendingTasks`），超出返回错误码 `-60009`。
  - 单次批量上限：`50` 个文件（`kMaxBatchFiles`）。
  - 单文件大小上限：默认 `200 MiB`（可通过 `serve --max-file-bytes` 调整）；单任务 JSON 请求体上限：`1 MiB`。
  - 单文件页数限制：PDF 上传不限制页数，由后台根据系统资源（内存、CPU、磁盘）自动分段解析与流式打包。

### 核心路由

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/health` | 健康检查，返回就绪状态、设备、模型、鉴权状态、任务计数与限额 |
| `POST` | `/api/v4/extract/task` | 提交单个 URL 文档解析任务，返回 `task_id` |
| `GET` | `/api/v4/extract/task/{task_id}` | 查询单任务状态（`pending` / `converting` / `running` / `done` / `failed`）、页进度与 `full_zip_url` |
| `POST` | `/api/v4/file-urls/batch` | 申请本地文件直传预签名 URL（返回 `batch_id` 与 `file_urls`） |
| `PUT` | `/uploads/{upload_token}` | 上传本地文件至服务端（上传完成后自动入队解析） |
| `POST` | `/api/v4/extract/task/batch` | 批量提交 URL 解析任务，返回 `batch_id` |
| `GET` | `/api/v4/extract-results/batch/{batch_id}` | 批量查询各文件解析状态与结果压缩包 URL |
| `GET` | `/results/{download_token}.zip` | 下载解析结果 ZIP 压缩包 |

### 健康检查字段

- `ready`、`status` 表示就绪状态；`device`、`backend`、`model` 标识运行设备、后端与模型。配置 Bearer 令牌时，`auth_required` 为 `true`。
- `queued_tasks`、`processing_tasks`、`completed_tasks`、`failed_tasks`、`waiting_upload_tasks` 分别统计排队、处理中、已完成、失败与等待上传的任务。计数只包含当前保留的任务。
- `max_queue_size`、`max_batch_files`、`max_file_bytes`、`max_pages` 分别表示队列、每批文件数、单文件字节数与单文件页数上限（`max_pages` 为 `null`，表示不限制页数，由后台根据系统资源自动分段处理）。`task_ttl_sec` 为任务保留秒数。

### 结果 ZIP 包结构

任务完成后生成的 `.zip` 压缩包包含以下标准产物：

- `full.md`：按原始阅读顺序合并的 Markdown，移除版面标签和模型已标注的页眉、页脚、页码。
- `*_content_list.json`：正文块顺序与 `layout.json` 一致。模型提供有效版面框时，`bbox` 使用归一化整数坐标 `0..1000`；无标签的页面不生成坐标。
- `layout.json`：每页用 `para_blocks` 保存正文，用 `discarded_blocks` 单独保存页眉、页脚和页码。质量字段包括 `status`、`output_tokens`、`trimmed_tokens`、`retried` 和 `warning`。
- `*_model.json`：模型原始解析输出结构。
- `images/*.png`：MuPDF 按模型的有效图片框从原页裁切，每框对应一张图。`parse` 默认输出清理后的独立 Markdown；需要插图和版面数据时选择 `.zip`。

V2 批处理遇到高密度截断或严重重复时，会在 KV 容量允许的情况下单独重试该页，并抑制近期过度重复。正常页标记为 `ok`，干净恢复页标记为 `recovered`，仍不完整的页标记为 `degraded` 并附告警。Token 计数对应最终保留的那次解码，`output_tokens` 是裁剪前数量。

---

## 实测性能参考

以下数据均在 **Intel Arc A380（6 GiB GDDR6，256 MiB Small-BAR，Linux i915 + NEO 26.40 + Level Zero 1.34）** 上使用 **v2 权重（`UOCRXE02`）** 并关闭 `--profile` 实测获得。

### 64 步稳态基准测试（`bench --decode-tokens 64 --ignore-eos`）

| 后端与精度配置 | 批大小 (`B`) | 总吞吐 (`tok/s`) | 单流速率 (`tok/s/路`) | 命令重放统计 |
| :--- | :--- | :--- | :--- | :--- |
| Level Zero Regular Replay · `W4A8` | `15` | `1,097.98` | `73.20` | 录制 1 / 回放 64 / 回退 0 |
| Level Zero Regular Replay · `W4A8` | `1` | `129.06` | `129.06` | 录制 1 / 回放 64 / 回退 0 |
| Level Zero Regular Replay · `W4A16` | `15` | `992.87` | `66.19` | 录制 1 / 回放 64 / 回退 0 |
| Level Zero Regular Replay · `W4A16` | `1` | `114.43` | `114.43` | 录制 1 / 回放 64 / 回退 0 |
| OpenCL · `W4A8` | `15` | `860.54` | `57.37` | 0 / 0 / 0 |

### 15 页论文端到端解析（`Unlimited-OCR-2.pdf`）

测试样本中，`W4A8` 输出 `13,390` token，`W4A16` 输出 `13,518` token；两种精度均有 215/215 表格数值一致，`U+FFFD` 数量为 `0`。`W4A8` 各实测配置的输出逐字节一致：

| 后端与配置 | 端到端耗时 | 阶段拆分 (`Vision` / `Prefill` / `Decode`) | 解码步数 / 推测采纳词数 |
| :--- | :--- | :--- | :--- |
| Level Zero Regular Replay · `W4A8` · 开启推测 | `43.68 s` | `9.31 s` / `1.94 s` / `31.20 s` | `1,375` 步 / 采纳 `2,036` 词 |
| Level Zero Regular Replay · `W4A8` · 关闭推测 | `45.68 s` | `9.34 s` / `1.94 s` / `33.12 s` | `2,046` 步 / 0 |
| Level Zero Regular Replay · `W4A16` · 开启推测 | `49.58 s` | `9.44 s` / `2.44 s` / `36.54 s` | `1,398` 步 / 采纳 `2,027` 词 |
| OpenCL · `W4A8` · 开启推测 | `48.71 s` | `9.31 s` / `1.86 s` / `36.14 s` | `1,375` 步 / 采纳 `2,036` 词 |

### 显存占用（`local0` 峰值）

- **v2 模式（`UOCRXE02`）**：约 `3,955 MiB`。
- **v1 模式（`UOCRXE01`）**：约 `5,036 MiB`。

---

## 已知限制与边界

- **目标架构限定**：内核与量化格式（`W4G64_DG2`、SIMD8、`XMX DPAS`）针对 Intel DG2 / Alchemist GPU 设计，不保证在其他 GPU 架构或非 SIMD8 设备上运行。
- **批解码与串行模式语义差异**：默认的 `--batch-pages` 模式按独立页并发解码，不等价于保留跨页上下文滑窗的 `--strict-serial` 模式。
- **上游权重获取**：本仓库不包含模型权重文件，需自行从 HuggingFace 获取 `baidu/Unlimited-OCR-2`（`revision cb16b920ec2249c4b280f3aa67942e00b5099122`）后通过 `tools/pack_uocr.py` 打包转换。
- **v1 与 v2 功能差异**：`--w4a8` 与 32,768 槽 `INT8 KV` 缓存仅支持 v2（`UOCRXE02`）模型文件。
