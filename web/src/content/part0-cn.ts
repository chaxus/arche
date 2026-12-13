import type { Chapter } from './types';

/** 第 0 部分 — 零基础，刻意写短。 */
export const PART0_CN: Chapter[] = [
  {
    id: 'start-welcome',
    ep: '00a',
    title: '欢迎',
    summary: '从零手写一个现代稠密大模型，再看清对齐、推理加速与前沿结构。',
    script: '',
    partId: 'start',
    estimatedMinutes: 5,
    markdown: `## 要点

这门课用一条主线带你走完大模型的底层实现：建表、预训练、手写稠密主干、对齐、推理服务加速，最后对照 MoE 与 MLA 等前沿结构。全部代码开源在 [github.com/chaxus/arche](https://github.com/chaxus/arche)，核心 PyTorch 库约 2,000 行，每章配一个可独立运行的实验脚本。

| 阶段 | 本阶段完成的事情 |
| --- | --- |
| 0 开场 | 配好 Python 环境，理清大模型、工具调用与小模型的分工 |
| 1 表、训练与主干 | 实现字节 BPE、嵌入查表、预训练循环与 Llama 3.2 稠密积木，并和官方权重逐层对齐 |
| 2 对齐 | 在基础续写能力之上实现 SFT 与 DPO |
| 3 推理与服务 | 实现 KV Cache、长上下文缩放、Int8 量化、连续批处理、Paged KV 与 CUDA Graph |
| 4 前沿结构 | 对照实现 Mixtral 风格 MoE、DeepSeek 风格 MLA、检查点与分片加载 |

学完后你会拿到一套能跑的原理代码和一张前沿结构地图。至于 vLLM 级生产引擎、多机集群训练或多模态栈，你可以带着这张地图继续往下读源码。

## 为什么选 Llama 3.2 ~1B，而不是别的模型

贯穿全课的例子是 Llama 3.2 ~1B（16 层，2048 维，32 个 Q 头配 8 个 KV 头）。它刚好落在现代架构、结构干净、笔记本跑得动（FP16 权重约 2.5 GB）且能做官方权重数值对齐的交集上，核心积木是字节 BPE、Pre-RMSNorm、RoPE、GQA、SwiGLU，且线性层全程无 bias。

| 候选模型 | 不作为第一主干的原因 | 本课的处理方式 |
| --- | --- | --- |
| GPT-2 | 2019 年架构，缺少现代 RoPE、RMSNorm、GQA 与 SwiGLU | 改用 Llama 3.2 作为现代稠密基准 |
| 7B / 8B 及以上 | 仅权重就占 16 GB 以上，普通笔记本很难跑完加载与逐层对齐 | 保留同一套积木，把规模缩到 1B |
| DeepSeek / Mixtral | 同时叠加 MoE 路由与 MLA 压缩，容易掩盖解码器主干本身 | 先写透稠密主干，第 4 部分单独实现 MoE 与 MLA |
| Gemma 2 / 3 | 家族特例较多（logit soft-capping、每层 4 个 RMSNorm、交替滑窗） | 避开非通用特例，保持主干简洁 |
| Qwen 2.5 (0.5B / 1.5B) | 与 Llama 3 几乎同构，主要多出 QKV bias | 写通 Llama 3.2 后，读改 Qwen 只需补上少量 bias |

## 怎么开始

核心路径不需要显卡，所有原理脚本都能在普通电脑的 CPU 上运行，重点章节在页面右侧内置了交互式实验台。只有最后 4 个加载官方权重的脚本需要登录 Hugging Face，其余章节都可以离线完成。

你可以按左侧目录顺序推进，用右上角标记已读记录进度，也可以随时按 \`⌘K\` 搜索章节或用 \`Alt + ←/→\` 翻页。

## 下一章

进入 [大模型在干什么](/cn/start-llm-idea/)，先看懂猜词循环、工具调用与工业界各类模型的分工。
`,
  },
  {
    id: 'start-llm-idea',
    ep: '00b',
    title: '大模型在干什么',
    summary: '猜词循环、工具调用与 MCP、专有判断小模型，以及工业界模型的整体分工。',
    script: '',
    partId: 'start',
    estimatedMinutes: 8,
    markdown: `## 要点

传统编程靠人手写死规则（比如 \`if age < 18: child = True\`），遇到语言理解这种无法穷举规则的任务就行不通。机器学习换了一种思路：把大量样本交给模型，让它自己调整内部的浮点数（权重 \`w\`），用**损失函数（Loss）**衡量预测离正确答案差多远，再用**反向传播**把权重往误差更小的方向微调。训练时还会留出一份不参与训练的测试集，用来检查模型是真学会了规律，还是只把题库死记硬背了下来（过拟合）。

神经网络最基本的单位是神经元：把输入乘上各自权重求和，过一个平滑的激活函数得到输出，多层神经元叠在一起就能拟合复杂规律。如果用它预测房价，最后输出 1 个数字；大语言模型底层完全一样，只是把输出换成了给词表里 128,256 个候选词同时打分（logits），挑出一个拼回末尾，再重复这个循环。

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 124" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Next-token inference loop">
  <defs>
    <marker id="arr-cn-1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="13" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="20" width="96" height="44" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="56" y="47">输入文字</text>
    <rect x="132" y="20" width="116" height="44" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="190" y="47">切词 Tokens</text>
    <rect x="276" y="20" width="142" height="44" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="347" y="47">查表 Embedding</text>
    <rect x="446" y="20" width="142" height="44" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="517" y="47">多层 Transformer</text>
    <rect x="616" y="20" width="136" height="44" rx="8" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="684" y="47">打分 → 选一词</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-cn-1)">
    <path d="M104 42h24" />
    <path d="M248 42h24" />
    <path d="M418 42h24" />
    <path d="M588 42h24" />
    <path d="M684 64v32c0 8-6 12-14 12H70c-8 0-14-4-14-12V68" />
  </g>
  <text x="380" y="102" font-family="var(--ran-font-family)" font-size="12" fill="var(--ran-color-text-secondary)" text-anchor="middle">把新选出的词拼回末尾，进入下一轮</text>
</svg>
</figure>

权重并不是神秘文件，而是海量猜词练习改写出来的浮点数。后面讲完分词与嵌入查表，就会直接进入 [预训练](/cn/pretrain/) 亲眼看到 Loss 下降与权重被改写的过程。

## 工具调用与 MCP：模型不直接动手，外层程序替它执行

很多人在这里会疑惑：既然模型只会猜下一个词，它怎么上网、读文件或查数据库？答案是**模型从不直接执行任何外部操作**。所谓工具调用，是模型和外层程序（Agent 或客户端）之间的一场配合。

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 780 148" style="width:100%;min-width:620px;height:auto;display:block" role="img" aria-label="Tool calling and MCP loop">
  <defs>
    <marker id="arr-cn-2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="13" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="24" width="164" height="52" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="90" y="47">语言模型</text>
    <text x="90" y="64" font-size="11" fill="var(--ran-color-text-secondary)">只读写文本 token</text>
    <rect x="304" y="24" width="172" height="52" rx="8" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="390" y="47">外层程序 (MCP Client)</text>
    <text x="390" y="64" font-size="11" fill="var(--ran-color-text-secondary)">解析调用、代为执行</text>
    <rect x="608" y="24" width="164" height="52" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="690" y="47">外部工具 (MCP Server)</text>
    <text x="690" y="64" font-size="11" fill="var(--ran-color-text-secondary)">GitHub / DB / 浏览器</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-cn-2)">
    <path d="M172 42h128" />
    <path d="M476 42h128" />
    <path d="M604 60h-124" />
    <path d="M300 60h-124" />
  </g>
  <g font-family="var(--ran-font-family)" font-size="11.5" fill="var(--ran-color-text-secondary)" text-anchor="middle">
    <text x="238" y="34">1. 吐出 tool_call</text>
    <text x="542" y="34">2. 经 MCP 调用</text>
    <text x="542" y="78">3. 返回真实结果</text>
    <text x="238" y="78">4. 拼回上下文</text>
  </g>
  <text x="390" y="122" font-family="var(--ran-font-family)" font-size="12" fill="var(--ran-color-text-secondary)" text-anchor="middle">模型并不懂 MCP；外层程序把工具说明翻译成提示词，并把 MCP 返回结果再喂回模型</text>
</svg>
</figure>

开场时，外层程序先把可用工具的名字、说明和参数格式写成文字放进系统提示词。遇到需要查实时信息的问题，受过训练的模型不会硬编，而是输出一段约定格式的 JSON 调用文本并停下。外层程序解析这段 JSON，真正去请求接口或执行命令，再把结果拼回对话末尾喂给模型，模型继续猜词就能自然答出结果。

**MCP（Model Context Protocol）** 是工具界的 USB-C 协议。它统一了外层程序（MCP Client）与外部服务（MCP Server，如 GitHub、数据库、文件系统）之间发现工具和调用工具的通信格式，免得每个应用都为每个工具重接一遍胶水代码。

## 为什么系统前面还要挡一层专用小模型

真实生产系统不会把每一次高频判断都丢给 70B 以上的大模型，因为那样太慢也太贵。常见做法是在大模型前面挡一层几十 MB 到 0.6B 的专用小模型，在普通 CPU 上 5 到 30 毫秒就能给出稳定结论。

| 专有小模型 | 解决什么问题 | 常见代表与体量 |
| --- | --- | --- |
| 意图路由与分类 | 判断用户要查订单、写代码还是闲聊，决定走哪条链路 | DeBERTa-v3、ModernBERT（80M–300M） |
| 安全护栏与防注入 | 拦截 Prompt 注入、越狱与违规内容 | Llama Guard、Prompt Guard（86M–1B） |
| 检索 Embedding | 把文本压成向量，做毫秒级语义召回 | BGE、E5、Qwen3-Embedding（100M–600M） |
| 精排 Reranker | 把问题与候选文档拼在一起打相关分，精度高于向量点积 | BGE-Reranker、mxbai-rerank（270M–560M） |
| 幻觉核查与信息抽取 | 检验回答是否有原文支撑（NLI），或抽取人名、手机号做脱敏 | DeBERTa-NLI、GLiNER（100M–400M） |

这些小模型的骨架同样是 Transformer，只是换了输出头和训练方式。做分类或打分时，可以把 12 万词的 \`lm_head\` 换成极小的线性层 \`nn.Linear(D, K)\`；做向量检索时，用正负样本对做对比学习把相关文本拉近。工业界最常用的技巧是**知识蒸馏**：先用贵的大模型给几万条业务样本打标或打分，再训练一个小模型，通常能保留九成以上精度，延迟和成本却能降几十到上百倍。

## 除了文本大模型，工业界还有哪些模型

把视角放大到整个工业界，实际落地的 AI 模型主要分六类，本课手写的 Llama 3.2 位于最核心的文本解码器位置。

| 模型类别 | 常见用途 | 代表架构或模型 |
| --- | --- | --- |
| 通用生成与推理 LLM | 对话、写作、代码生成、长文总结、多步深度推理与 Agent 规划 | Llama 3、Qwen、DeepSeek-R1、Claude、Gemini |
| 极速代码补全（FIM） | 根据光标前后上下文在几十毫秒内完成行内 Tab 补全 | 1B–7B 专训 Fill-in-the-Middle 模型 |
| 判别、检索与奖励模型 | 路由分类、护栏、RAG 召回与重排、RLHF 奖励打分与自动评测 | ModernBERT、BGE、Reranker、Reward Model |
| 多模态理解与语音链路 | 看图、文档 OCR、GUI 操作；语音端点检测（VAD）、识别（ASR）与合成（TTS） | 视觉编码器 + LLM、Silero VAD（约 2 MB）、Whisper |
| 图像与音视频生成 | 文生图、图像编辑、视频生成与配乐音效 | Diffusion / Flow Matching（Flux、Veo、Sora） |
| 推荐风控、科学与具身 | 广告推荐排序、金融风控、蛋白质与气象预测、机器人动作控制（VLA） | XGBoost / 双塔推荐、AlphaFold、VLA 动作模型 |

这六类里，通用 LLM、代码补全、判别检索、多模态理解以及机器人 VLA，底层都在复用你接下来要亲手写的同一套 Transformer 积木。

## 下一章

进入 [配置电脑](/cn/start-setup/)，把本地 Python 环境和检查脚本跑通。
`,
  },
  {
    id: 'start-setup',
    ep: '00c',
    title: '配置电脑',
    summary: '用业界标准的 uv（或自带 venv）搭好 Python 3.10+ 隔离环境并跑通自检脚本。',
    script: 'chapters/00-start/ep00_check_setup.py',
    partId: 'start',
    estimatedMinutes: 15,
    markdown: `## 要点

后面每一章的实验脚本都跑在本地 Python 里，核心路径只需要普通电脑的 CPU，不需要独立显卡。先把环境一次性配干净，后面的报错就只会来自代码本身，而不是缺包或版本冲突。

Python 默认会把包装进全局目录，不同项目很容易互相覆盖。业界标准做法是给每个项目建一个独立的虚拟环境（\`.venv\`），配合 \`pyproject.toml\` 声明依赖、锁文件固定版本；删掉 \`.venv\` 就能完全还原，不影响电脑上其他项目。

如果你用过其他语言，这套分工几乎一一对应：

| 语言生态 | 依赖声明 | 锁文件 | 项目隔离目录 / 缓存 |
| --- | --- | --- | --- |
| Python (\`uv\`) | \`pyproject.toml\` | \`uv.lock\` | \`.venv/\` |
| JavaScript / TS | \`package.json\` | \`package-lock.json\` / \`pnpm-lock.yaml\` | \`node_modules/\` |
| Go | \`go.mod\` | \`go.sum\` | \`GOMODCACHE\`（按模块版本隔离） |
| Rust | \`Cargo.toml\` | \`Cargo.lock\` | \`target/\`（配合全局 Cargo 源码缓存） |

目前社区最推荐的管理工具是 **\`uv\`**（Astral 出品，Rust 编写）。它一个工具同时替代了过去的 \`pyenv\` + \`venv\` + \`pip\`，会自动下载合适的 Python 版本、创建 \`.venv\` 并极速安装 \`pyproject.toml\` 里的依赖；不想装新工具时，也可以直接用 Python 自带的 \`venv + pip\` 兜底。

本课只依赖 5 个核心包，各自职责明确：

| 依赖包 | 在本课里的作用 |
| --- | --- |
| \`torch\` | 张量计算与自动求导，手写全部模型积木的基础 |
| \`tiktoken\` | 理解与实验字节级 BPE 分词 |
| \`transformers\` | 仅在后期用于加载官方 Llama 3.2 做逐层数值对齐 |
| \`huggingface_hub\` | 按需下载官方分词器与权重文件 |
| \`pytest\` | 运行 \`tests/\` 下的单元测试，验证手写算子 |

## 动手

### 方式一：用 \`uv\`（推荐，业界标准）

全机只需安装一次 \`uv\`，之后不用手动管理 Python 版本，也不用每次新开终端都手动激活 \`.venv\`。

macOS / Linux 安装 \`uv\`：

\`\`\`bash
curl -LsSf https://astral.sh/uv/install.sh | sh
\`\`\`

Windows PowerShell 安装 \`uv\`：

\`\`\`powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
\`\`\`

安装完成后，拉取仓库并同步环境、运行自检（没有 \`git\` 时可在 GitHub 点 Code → Download ZIP 解压后进入目录）：

\`\`\`bash
# 1. 拉取仓库并进入目录
git clone https://github.com/chaxus/arche.git && cd arche

# 2. 自动准备 Python 3.10+、创建 .venv 并安装 pyproject.toml 里的全部依赖
uv sync --extra dev

# 3. 通过 uv run 直接在隔离环境里运行自检脚本
uv run python chapters/00-start/ep00_check_setup.py
\`\`\`

### 方式二：用 Python 自带 \`venv + pip\`（零额外安装兜底）

如果你本机已经装好了 Python 3.10+（终端运行 \`python3 --version\` 确认），不想额外安装 \`uv\`，可以直接用标准库：

\`\`\`bash
git clone https://github.com/chaxus/arche.git && cd arche
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python chapters/00-start/ep00_check_setup.py
\`\`\`

采用方式二时，以后每次新开终端做实验前，都需要先执行一次激活命令（命令行前缀出现 \`(.venv)\` 即成功）；采用方式一时直接 \`uv run python ...\` 即可。

### 确认自检通过

无论哪种方式，看到下面这样以 \`OK\` 结尾的输出，说明环境已经就绪：

\`\`\`text
arche setup check
  repo root     = .../arche
  Python        = 3.12.x (.../.venv/bin/python)
  torch import  = ok (2.x.x)

OK — continue to Part 0 on the site, then ep01_overview.py
\`\`\`

## 翻车

\`uv: command not found\` 说明安装脚本刚写入了环境变量，重开一个终端窗口（或执行 \`source ~/.zshrc\` / \`source ~/.bashrc\`）即可生效。

如果用 \`venv + pip\` 遇到 \`No module named torch\`，多半是新开终端忘了激活 \`.venv\` 或上次安装中断；确认前缀有 \`(.venv)\` 后重跑 \`pip install -r requirements.txt\`。Windows PowerShell 激活若提示禁止运行脚本，先执行一次 \`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned\`。

国内网络下载慢时，\`uv\` 可临时设置 \`export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple\`，\`pip\` 可加 \`-i https://pypi.tuna.tsinghua.edu.cn/simple\`；后续下载 Hugging Face 权重时可设置 \`export HF_ENDPOINT=https://hf-mirror.com\`。

## 下一章

进入 [终端入门](/cn/start-terminal/)，熟悉几个高频目录命令与报错读法。
`,
  },
  {
    id: 'start-terminal',
    ep: '00d',
    title: '终端入门',
    summary: '给零基础读者的 6 个常用终端操作、Python 报错倒读法，以及跑通第一条课程测试。',
    script: 'chapters/00-start/ep00_check_setup.py',
    partId: 'start',
    estimatedMinutes: 8,
    markdown: `## 要点

如果你平时已经习惯用命令行，这一章可以直接跳过。对第一次接触终端的读者来说，把它想成**用打字代替鼠标点文件夹、点运行**的窗口就好。在 macOS 里它叫「终端（Terminal）」，在 Windows 里叫「PowerShell」，在 VS Code 或 Cursor 里按 \`Ctrl + \\\`\` 也能直接呼出。

早期做实验翻车，十有八九不是数学没懂，而是「不在正确的文件夹里」或「敲错了文件名」。记住下面 6 个操作，就足以应付整门课 95% 的命令行场景：

| 你想做什么 | 命令或快捷键 | 说明 |
| --- | --- | --- |
| 看自己现在在哪个目录 | \`pwd\` | 打印当前完整路径，确认末尾是 \`arche\` |
| 看当前目录里有什么 | \`ls\` | 列出文件和文件夹（Windows 也支持） |
| 进入下级目录 | \`cd arche\` | 把当前位置切进 \`arche\` 文件夹 |
| 退回上一层目录 | \`cd ..\` | 走错目录时往回退一层 |
| 自动补全长路径 | 按 \`Tab\` 键 | 输入 \`chapters/01\` 后按 \`Tab\` 自动补齐，减少手敲拼错 |
| 立刻停掉当前程序 | 按 \`Ctrl + C\` | 程序卡住或刷屏时安全中断，不会弄坏电脑 |

## 怎么读懂 Python 报错（Traceback）

刚上手时看到满屏英文报错很容易慌，其实 Python 报错有固定顺序：**从下往上读**。看一个真实例子：

\`\`\`text
Traceback (most recent call last):
  File ".../arche/chapters/01-inference/ep01_overview.py", line 12, in <module>
    from arche.config import llama32_1b
ModuleNotFoundError: No module named 'torch'
\`\`\`

遇到任何报错，按这三步拆解就能定位问题：

1. **先看最后一行**：\`ModuleNotFoundError: No module named 'torch'\` 就是真正原因（缺少 \`torch\`，通常是因为没加 \`uv run\` 或没激活 \`.venv\`）。
2. **再看紧挨着的文件和行号**：\`ep01_overview.py, line 12\` 标出了出错的文件和具体行号。
3. **如果最后一行看不懂**：把最后 3 到 5 行完整复制下来去搜索或问 AI，不要只说“报错了”。

## 动手

下面按顺序练一遍本课最常用的三个动作：确认目录、跑一章脚本、跑一条测试。

\`\`\`bash
# 1. 确认自己在 arche 根目录（ls 应该能看到 arche、chapters、tests）
pwd
ls

# 2. 跑通第 1 章脚本，打印 Llama 3.2 ~1B 的配置尺寸
uv run python chapters/01-inference/ep01_overview.py

# 3. 跑通第一条单元测试，看到 "passed" 说明验证通过
uv run pytest tests/test_config.py -q
\`\`\`

如果你用的是上一章的方式二（\`venv + pip\`），先激活 \`.venv\`，再把上面命令开头的 \`uv run \` 去掉即可。后面每写完一个模块，我们都会用 \`pytest\` 这样一键验证对错。

## 翻车

出现 \`can't open file ... No such file or directory\`，说明当前所在目录不是 \`arche\` 根目录。先输入 \`pwd\` 和 \`ls\`，确认列表里有 \`chapters\` 文件夹，不在的话用 \`cd\` 切进去。

长文件名尽量不要纯手敲，输入前几个字母按 \`Tab\` 补全；想重复上一条命令，直接按键盘上的「方向上键 \`↑\`」就能调出来修改，不用重新打一遍。

## 下一章

进入 [怎么读脚本](/cn/start-reading-code/)，学会快速扫读每章的库代码与实验脚本。
`,
  },
  {
    id: 'start-reading-code',
    ep: '00e',
    title: '怎么读脚本',
    summary: '分清 arche/ 与 chapters/，用 5 步骨架法扫读任意实验脚本，提前认出张量形状。',
    script: 'chapters/00-start/ep00_check_setup.py',
    partId: 'start',
    estimatedMinutes: 6,
    markdown: `## 要点

零基础学大模型，第一天靠的是**跑起来、看输出、定位关键行**，不需要先背完 Python 语法。

整个仓库里，你日常只需要关心三个目录：\`arche/\` 放的是手写好的核心积木（比如 \`norms.py\`、\`rope.py\`），\`chapters/\` 放的是每章要运行的实验脚本，\`tests/\` 放的是用来校验算子对错的单元测试。每一章右侧的「代码」面板里，**库实现**对应 \`arche/\`，**实验脚本**对应 \`chapters/\`。

## 5 步骨架扫读法

打开任意一个章节脚本（比如右侧的 \`ep00_check_setup.py\`），不用从第 1 行死磕到最后一行，按下面 5 个路标扫一遍就能抓住全貌：

| 路标 | 在右侧代码里的位置 | 它的作用 |
| --- | --- | --- |
| 顶部 \`"""..."""\` | 第 1–8 行 | 说明这个脚本干什么，以及直接运行的命令 |
| \`import ...\` | 第 10–13 行 | 引入外部库或 \`arche/\` 里已经写好的模块 |
| \`def main():\` | 第 18 行 | 脚本真正执行的主逻辑，实验都在这里发生 |
| \`print(...)\` | 第 19–37 行 | 把中间结果、张量形状或通过状态打到终端里 |
| \`if __name__ == "__main__":\` | 第 40–41 行 | Python 固定入口：只有直接运行该文件时才调用 \`main()\` |

## 提前认识一个高频输出：张量形状

从第 1 部分开始，几乎每个脚本都会打印类似 \`(2, 8, 2048)\` 的三维数字，这叫**张量形状（shape）**。在语言模型里，这三个维度通常依次代表：一次同时处理几条样本（\`batch\`）、每条样本有多少个词块（\`seq\`）、每个词块用多少个小数表示（\`dim\`）。

以后读代码卡住时，不用急着推公式，先看输入和输出的 \`shape\` 变没变、哪一维变了，往往一下就明白了。

## 下一章

进入 [旅程地图](/cn/start-map/)，看清整门课的五段路线，以及什么时候才需要下载官方权重。
`,
  },
  {
    id: 'start-map',
    ep: '00f',
    title: '旅程地图',
    summary: '一页看清全课五段路线、为什么先讲预训练，以及哪些实验需要 Hugging Face 登录。',
    script: '',
    partId: 'start',
    estimatedMinutes: 5,
    markdown: `## 要点

开写代码前，先把整门课的五段路装进脑子里。下面这张图就是接下来的完整顺序：

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 88" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Five stages of arche">
  <defs>
    <marker id="arr-map-cn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="13" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="20" width="112" height="46" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="64" y="48">0 开场准备</text>
    <rect x="148" y="20" width="144" height="46" rx="8" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="220" y="48">1 表、训练与主干</text>
    <rect x="320" y="20" width="112" height="46" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="376" y="48">2 对齐 SFT/DPO</text>
    <rect x="460" y="20" width="124" height="46" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="522" y="48">3 服务与加速</text>
    <rect x="612" y="20" width="140" height="46" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="682" y="48">4 前沿 MoE/MLA</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-map-cn)">
    <path d="M120 43h24" />
    <path d="M292 43h24" />
    <path d="M432 43h24" />
    <path d="M584 43h24" />
  </g>
</svg>
</figure>

本课刻意把**预训练**放在第 1 部分早期（建完分词表与嵌入表之后）。先亲眼看到模型如何通过猜词误差改写权重，再去逐块手写 RMSNorm、RoPE、GQA、SwiGLU 并堆叠成完整的 Llama 3.2 ~1B，每块积木的作用才不会显得孤立。

## 现代大模型的训练全流程

把视角拉到工业界，从原始语料到你日常使用的对话或深度思考模型，大致要经过三个阶段、七个关键步骤：

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 140" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Modern LLM training pipeline">
  <defs>
    <marker id="arr-train-cn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="12.5" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="16" width="224" height="84" rx="10" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="120" y="38" font-weight="600">阶段一：预训练 Pre-training</text>
    <text x="120" y="59" font-size="11.5" fill="var(--ran-color-text-secondary)">1. 数据清洗与 Byte BPE</text>
    <text x="120" y="76" font-size="11.5" fill="var(--ran-color-text-secondary)">2. 万亿词猜下一词 · 3. 退火与长上下文</text>
    <text x="120" y="118" font-size="11.5" fill="var(--ran-color-text-secondary)">产出 Base Model（占 90%+ 算力）</text>
    <rect x="268" y="16" width="244" height="84" rx="10" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="390" y="38" font-weight="600">阶段二：后训练 Post-training</text>
    <text x="390" y="59" font-size="11.5" fill="var(--ran-color-text-secondary)">4. SFT 对话与工具调用</text>
    <text x="390" y="76" font-size="11.5" fill="var(--ran-color-text-secondary)">5. DPO/RLHF 偏好 · 6. RLVR/GRPO 思考</text>
    <text x="390" y="118" font-size="11.5" fill="var(--ran-color-text-secondary)">产出 Chat / Reasoning 助手</text>
    <rect x="548" y="16" width="204" height="84" rx="10" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="650" y="38" font-weight="600">阶段三：压缩与上线</text>
    <text x="650" y="59" font-size="11.5" fill="var(--ran-color-text-secondary)">7. 蒸馏（大教小）与量化</text>
    <text x="650" y="76" font-size="11.5" fill="var(--ran-color-text-secondary)">KV Cache / PagedAttention 服务</text>
    <text x="650" y="118" font-size="11.5" fill="var(--ran-color-text-secondary)">低延迟、低成本线上推理</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-train-cn)">
    <path d="M232 58h32" />
    <path d="M512 58h32" />
  </g>
</svg>
</figure>

| 训练步骤 | 核心目标 | 在本课里的对应位置 |
| --- | --- | --- |
| 数据与分词器 | 清洗去重语料，构建 Byte BPE 词表 | 第 1 部分（分词器与预训练数据） |
| 主预训练 | 交叉熵猜下一个 token，把知识与规律写进权重 | 第 1 部分（预训练与稠密主干） |
| 中期训练与长上下文 | 降低学习率注入高质数学/代码，用 RoPE 缩放拉长窗口 | 第 1、3 部分（预训练规模与 RoPE 缩放） |
| 监督微调（SFT） | 学会对话格式、听指令与输出规范的 \`tool_call\` | 第 2 部分（SFT / DPO） |
| 偏好对齐（DPO / RLHF） | 对比好坏回答，让输出更安全、自然、少废话 | 第 2 部分（SFT / DPO） |
| 可验证强化学习（RLVR / GRPO） | 在数学、代码单测等客观任务上以对错作奖励，涌现深度思考 | 第 2、4 部分延伸地图 |
| 蒸馏与量化上线 | 大模型教小模型、FP8/INT8 压缩，配 KV Cache 与分页批处理 | 第 3 部分（服务与加速） |

## 哪些实验离线可跑，哪些需要登录

你不需要一开始就注册或下载大文件。全课 25 个实验脚本里，绝大多数都可以直接离线在 CPU 上跑完：

| 范围 | 脚本数量 | 是否需要 Hugging Face 登录 | 说明 |
| --- | --- | --- | --- |
| 核心原理、训练、推理加速、MoE/MLA | 21 个 | 不需要 | 纯 CPU 离线运行，包含教学版 BPE 与全部手写模块 |
| 官方 Llama 3.2 加载与数值对齐 | 4 个 | 需要（并同意 Meta 协议） | \`ep02_tokenizer\`、\`ep10_load_weights\`、\`ep11_generate\`、\`ep21_hf_align\`，需下载约 2.5 GB 权重 |

如果你暂时不想下载官方权重，完全可以跳过那 4 个脚本，不影响跑通其余全部原理实验与单元测试。

## 下一章

准备就绪，正式进入第 1 部分 [总览](/cn/overview/)。
`,
  },
];
