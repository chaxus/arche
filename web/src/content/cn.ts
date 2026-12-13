import type { Chapter } from './types';
import { PART0_CN } from './part0-cn';

export const CHAPTERS_CN: Chapter[] = [
  ...PART0_CN,
{
    id: 'overview',
    ep: '01',
    title: '总览',
    summary: '课程地图：以 Llama 3.2 ~1B 贯穿，从建表到前沿。',
    script: 'chapters/01-inference/ep01_overview.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    markdown: `## 要点

前面第 0 部分已经看完了宏观路线，从这一章开始真正走进模型内部。在写任何一行神经网络代码之前，我们先把三个最容易让人一头雾水的根源问题讲透：**这套架构是从哪篇论文演化来的**、**为什么非要用「张量」和矩阵乘法来算**、以及 **Llama 3.2 1B 的这些尺寸数字为什么是这样定出来的**。

### 来龙去脉：这套结构从哪篇论文来？

现代大语言模型不是凭空冒出来的，它踩在三次关键论文与工程演进上：

| 年份 | 里程碑论文 / 模型 | 解决了什么卡脖子问题 | 留在了今天的代码里 |
| --- | --- | --- | --- |
| 2017 | **Attention Is All You Need**（Google, Vaswani 等） | 旧的循环网络（RNN）必须逐字顺序算、不能并行、长句子容易忘 | 提出 **Transformer**：用「自注意力」让所有词同时互相看，显卡终于能并行狂算 |
| 2018 | **GPT-1**（OpenAI, Radford 等） | 2017 年原版有编码器 + 解码器两半，主要用来做翻译 | 证明只保留**解码器（Decoder-only）**、只练「猜下一个词」，就能通吃几乎所有文本任务 |
| 2023–2024 | **LLaMA / Llama 2 / Llama 3.2**（Meta） | 原版 Transformer 在超大规模训练和长上下文推理时显存贵、容易不稳定 | 沉淀出今天的开源工业标准骨架：**RMSNorm + RoPE + GQA + SwiGLU** |

你在本课里亲手写的 Llama 3.2 1B，就是这条演进路线上的标准成品：保留了 2017 年的核心思想和 2018 年的 Decoder-only 结构，换上了 2023–2024 年最稳、最省显存的现代零件。

### 为什么一定要用「张量」，数学上到底怎么算？

刚接触 PyTorch 时，很多人会疑惑：Python 本身就有数字和列表，为什么非要造一个叫 **张量（Tensor）** 的东西？

原因有两个，一个偏硬件，一个偏数学：

1. **硬件上为了 GPU 并行**：Python 的普通 \`list\` 把数据散落在内存各处，CPU 只能用 \`for\` 循环一个个算。张量把几十万个同类型浮点数紧凑排成一整块连续内存，直接打包丢给显卡里的几千个核心**同一拍算完**，速度快上千倍。
2. **数学上为了统一成矩阵乘法与自动求导**：大语言模型里 90% 以上的运算，剥开外壳后只剩一件事——**矩阵乘法（加权求和）**。把数据装进张量，整批句子的一次计算就能写成一行 \`Y = X @ W\`，而且 PyTorch 能沿着这行乘法自动反推出每个权重该往哪边微调（反向传播）。

先看懂张量的 0 维到 3 维，它本质上就是**形状固定的多维数组**：

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 144" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Tensor dimensions from 0D scalar to 3D tensor">
  <g font-family="var(--ran-font-family)" font-size="12" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="14" width="132" height="86" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="74" y="34" font-weight="600">0D 标量</text>
    <rect x="52" y="48" width="44" height="32" rx="6" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <text x="74" y="69" font-family="var(--ran-font-mono)">87</text>
    <text x="74" y="120" font-size="11.5" fill="var(--ran-color-text-secondary)">单个数字</text>
    <rect x="160" y="14" width="164" height="86" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="242" y="34" font-weight="600">1D 向量</text>
    <rect x="182" y="48" width="40" height="32" rx="4" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="222" y="48" width="40" height="32" rx="4" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="262" y="48" width="40" height="32" rx="4" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <text x="202" y="69" font-family="var(--ran-font-mono)">1</text>
    <text x="242" y="69" font-family="var(--ran-font-mono)">2</text>
    <text x="282" y="69" font-family="var(--ran-font-mono)">3</text>
    <text x="242" y="120" font-size="11.5" fill="var(--ran-color-text-secondary)">一排数字，如 1 句话</text>
    <rect x="344" y="14" width="184" height="86" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="436" y="34" font-weight="600">2D 矩阵</text>
    <rect x="376" y="46" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="416" y="46" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="456" y="46" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="376" y="68" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="416" y="68" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="456" y="68" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <text x="436" y="61" font-family="var(--ran-font-mono)" font-size="11">第1句: [1, 2, 3]</text>
    <text x="436" y="83" font-family="var(--ran-font-mono)" font-size="11">第2句: [4, 5, 6]</text>
    <text x="436" y="120" font-size="11.5" fill="var(--ran-color-text-secondary)">表格 (B, T)：几句 × 几词</text>
    <rect x="548" y="14" width="204" height="86" rx="8" fill="color-mix(in srgb, var(--arche-teal) 12%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="650" y="34" font-weight="600">3D 张量（LLM 最常见）</text>
    <rect x="588" y="54" width="108" height="36" rx="4" fill="var(--arche-paper)" stroke="var(--ran-color-border)" />
    <rect x="598" y="46" width="108" height="36" rx="4" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <text x="652" y="68" font-family="var(--ran-font-mono)" font-size="11.5">(B, T, D)</text>
    <text x="650" y="120" font-size="11.5" fill="var(--ran-color-text-secondary)">几句 × 几词 × 每词几维</text>
  </g>
</svg>
</figure>

那么数学上到底是怎么算的？我们拿一个极小的例子亲手算一遍。假设有 2 个词，每个词只用 3 个特征数表示，拼成输入矩阵 \`X\`，形状 \`(2, 3)\`；权重矩阵 \`W\` 形状 \`(3, 2)\`，用来把 3 维特征换算成 2 个候选词的打分：

\`\`\`text
输入 X (2, 3)            权重 W (3, 2)           输出 Y = X @ W (2, 2)
第1词: [1, 0, 2]    ×    [[ 2,  1],       =     第1词打分: [4, 7]
第2词: [0, 3, 1]          [ 0, -1],             第2词打分: [1, 0]
                          [ 1,  3]]
\`\`\`

里面的每一个输出数字，都是**拿左边一行、右边一列，对应相乘再相加**（数学上叫点积，作用是衡量两串数字的匹配程度，或者给特征做加权组合）：

- 第 1 词的第 1 个分数：\`1×2 + 0×0 + 2×1 = 4\`
- 第 1 词的第 2 个分数：\`1×1 + 0×(-1) + 2×3 = 7\`
- 第 2 词的第 1 个分数：\`0×2 + 3×0 + 1×1 = 1\`
- 第 2 词的第 2 个分数：\`0×1 + 3×(-1) + 1×3 = 0\`

你会发现一个极其有用的形状规律：**\`(..., M, K) @ (K, N) → (..., M, N)\`**，中间相同的维度 \`K\` 乘完相加后会消掉，只留下两头。真正在 Llama 3.2 1B 里，最后一步给词典打分就是 \`(2, 5, 2048) @ (2048, 128256) → (2, 5, 128256)\`——算术原理和上面 \`1×2 + 0×0 + 2×1 = 4\` **完全一样**，只是把规模放大了上千倍。想从几何直觉系统补一遍向量、点积、非方阵和仿射变换，可以顺手看延伸笔记 [线性代数：从几何直觉到大模型矩阵乘法](https://chaxus.com/cn/notes/math/linear_algebra/)。

### 跟着「今天天气真」走完 4 步，看懂每一步为什么必须存在

拿 2 句话同时输入（比如第 1 句是「今天天气真」，切出 5 个词），整个前向计算只有 4 步。每一步都不是随便设计的，而是为了解决前一步留下的具体问题：

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 138" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Llama 3.2 1B four-stage pipeline">
  <defs>
    <marker id="arr-ov-cn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="12.5" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="18" width="128" height="66" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="72" y="40" font-weight="600">1. 切词编号</text>
    <text x="72" y="58" font-size="11" fill="var(--ran-color-text-secondary)">2 句话 × 5 词</text>
    <text x="72" y="74" font-family="var(--ran-font-mono)" font-size="11" fill="var(--arche-teal)">(2, 5)</text>
    <rect x="164" y="18" width="144" height="66" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="236" y="40" font-weight="600">2. 查词典向量</text>
    <text x="236" y="58" font-size="11" fill="var(--ran-color-text-secondary)">每词换 2048 个数</text>
    <text x="236" y="74" font-family="var(--ran-font-mono)" font-size="11" fill="var(--arche-teal)">(2, 5, 2048)</text>
    <rect x="336" y="12" width="224" height="78" rx="10" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="448" y="34" font-weight="600">3. 16 层加工车间 × 16</text>
    <text x="448" y="52" font-size="11" fill="var(--ran-color-text-secondary)">① 看上下文（注意力）→ ② 独立思考（前馈）</text>
    <text x="448" y="72" font-family="var(--ran-font-mono)" font-size="11" fill="var(--arche-teal)">进出形状始终 (2, 5, 2048)</text>
    <rect x="588" y="18" width="164" height="66" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="670" y="40" font-weight="600">4. 给全部词打分</text>
    <text x="670" y="58" font-size="11" fill="var(--ran-color-text-secondary)">128,256 个候选词</text>
    <text x="670" y="74" font-family="var(--ran-font-mono)" font-size="11" fill="var(--arche-teal)">(2, 5, 128256)</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-ov-cn)">
    <path d="M136 51h24" />
    <path d="M308 51h24" />
    <path d="M560 51h24" />
  </g>
  <text x="380" y="118" font-family="var(--ran-font-family)" font-size="12" fill="var(--ran-color-text-secondary)" text-anchor="middle">最后取第 5 个词位置的 128,256 个分数，挑出最高分（比如「好」），拼在句尾继续下一轮</text>
</svg>
</figure>

- **为什么要有第 1 步（切词编号）？** 计算机和矩阵乘法只能算数字，不能直接算汉字，所以必须先用词典把文字切成整数 ID，2 句 × 5 词得到 \`(2, 5)\`。
- **为什么不能直接拿编号算，非要第 2 步（查词典向量）？** 因为编号大小没有语义——编号 200 的「猫」并不比编号 100 的「狗」大两倍。查表把每个编号换成 **2,048 个小数**，相当于把词放到一个 2,048 维空间里，意思相近的词坐标自然靠得近，形状变成 \`(2, 5, 2048)\`。
- **为什么查完表还不够，非要第 3 步（16 层加工车间）？** 查表时「苹果手机」和「吃苹果」查出来的「苹果」是同一个静态向量。只有经过多层 \`TransformerBlock\`——每层先通过**注意力**让词互相看上下文、再通过**前馈网络**把信息加工提炼——每个词的向量才会带上当前语境的准确含义。浅层通常先认词组和语法，深层再做整句逻辑与推理。
- **为什么第 4 步就能吐出下一个字？** 经过 16 层加工后，把最后一个词的 2,048 维向量，和词典里 128,256 个词的向量各做一次点积（矩阵乘法），算出来的 128,256 个分数就是每个候选词的匹配度，最高分（如「好」）胜出。

至于每层里那几个常见缩写（\`RMSNorm\`、\`RoPE\`、\`GQA\`、\`SwiGLU\`），本章先当成 4 个黑盒零件即可，后面第 4–7 章会一章拆一个。

### 为什么 \`config.py\` 里的尺寸是这些数字？

右侧打开的 [arche/config.py](https://github.com/chaxus/arche/blob/main/arche/config.py) 里没有任何复杂算法，它就是上面这套流水线的**尺寸规格表**。眼下只需先认准 4 个核心数字，顺便理解业界为什么这样权衡：

| 配置字段 | Llama 3.2 1B | Llama 3.2 3B | 含义与为什么选这个量级 |
| --- | --- | --- | --- |
| \`vocab_size\` | \`128,256\` | \`128,256\` | 词典大小。早年 GPT-2 只有 5 万；放大到 12.8 万后，中文、英文和代码切出来的词更少，推理更快 |
| \`embed_dim\` | \`2,048\` | \`3,072\` | 每个词用多少个数描述。太小装不下复杂语义，太大计算量按平方暴涨，1B 模型在 2,048 附近最均衡 |
| \`num_layers\` | \`16\` | \`28\` | 加工车间叠多少层。只加宽不加深很难做多步推理，缩放定律（第 18d 章）表明深度和宽度要同步增长 |
| \`max_seq_len\` | \`131,072\` | \`131,072\` | 一次最多能处理多长的上下文（约 128K 个 token） |

\`config.py\` 里剩下的几个字段（\`num_heads\`、\`num_kv_heads\`、\`intermediate_dim\`、\`rope_theta\`）分别控制注意力分组、前馈宽度和位置编码参数，等学到第 5、6、7 章再回头对照即可。

### 顺手算清：为什么叫「1B 模型」，权重为什么约 2.5 GB？

所谓「参数」，就是前面矩阵乘法里全部可调节的权重小数 \`W\`。对照上面的尺寸表，用小学乘法就能算清账本：

- **词典查表**：\`128,256 个词 × 每词 2,048 个小数 ≈ 2.6 亿\`（最后一步打分直接复用这张表，不用存两份）。
- **16 层加工车间**：每一层大概有 \`6,080 万\` 个小数（约 1,050 万用来看上下文，约 5,030 万用来做独立加工），16 层合起来约 \`9.7 亿\`。
- **总计**：\`2.6 亿 + 9.7 亿 ≈ 12.4 亿\` 个小数（英文 \`1.24 Billion\`，简称 **1B**）。
- **占多少空间**：主流模型用 **2 字节**存一个小数（\`BF16\` 半精度），\`12.4 亿 × 2 字节 ≈ 2.47 GB\`，普通笔记本内存就能轻松装下。

## 动手

在终端运行本章脚本，亲眼打印出 \`llama32_1b()\` 与 \`llama32_3b()\` 的配置清单（这一步只打印数字，还不是聊天）：

\`\`\`bash
uv run python chapters/01-inference/ep01_overview.py
\`\`\`

用 \`venv + pip\` 的读者先激活 \`.venv\`，再运行 \`python chapters/01-inference/ep01_overview.py\`。同时可以跑一次配置测试，确认所有尺寸约束全部通过：

\`\`\`bash
uv run pytest tests/test_config.py -q
\`\`\`

## 下一章

进入 [分词器](/cn/tokenizer/)，亲手把一段真实文字切成上面第一步里的整数编号。

`,
  },
{
    id: 'tokenizer',
    ep: '02',
    title: '分词器',
    summary: '为什么必须先切词再编号？手算 BPE 合并过程，看懂 UTF-8 字节底、词表权衡与业界主流方案。',
    script: 'chapters/01-inference/ep02_tokenizer.py',
    partId: 'trunk',
    estimatedMinutes: 22,
    demo: 'tokenizer',
    markdown: `## 要点

计算机底层只能算数字，不认识汉字和英文字母。**分词器（Tokenizer）** 是整个大语言模型流水线的第一道关卡：它负责把任意一段文字切成一串片段（Token），再按一张固定的**词表（Vocabulary）**把每个片段翻译成唯一的整数编号（ID）；等模型吐出新编号后，再用**同一张词表**把编号翻回人类能读的文字。

从零造一个模型时，词表是**第一个必须冻结下来的地基**——后面嵌入表有多少行、最后一层输出多少个候选打分、一次对话能塞进多少字，全部绑在这套整数编号上。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 126" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Tokenizer encode and decode pipeline">
  <defs>
    <marker id="tok-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="122" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="69" y="47" font-weight="600">原始文本</text>
    <text x="69" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">"我爱 AI"</text>
    <path d="M130 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#tok-arr)" />
    <rect x="156" y="18" width="146" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="229" y="47" font-weight="600">分词切块 (BPE)</text>
    <text x="229" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">["我", "爱", " AI"]</text>
    <path d="M302 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#tok-arr)" />
    <rect x="328" y="18" width="146" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="401" y="47" font-weight="600">整数编号 (IDs)</text>
    <text x="401" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">[37046, 54026, 15836]</text>
    <path d="M474 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#tok-arr)" />
    <rect x="500" y="18" width="102" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="551" y="47" font-weight="600">嵌入 + 主干</text>
    <text x="551" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">算新 ID</text>
    <path d="M602 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#tok-arr)" />
    <rect x="628" y="18" width="104" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="680" y="47" font-weight="600">同一张表解码</text>
    <text x="680" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">还原成文字</text>
    <text x="370" y="114" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">encode（编码）把文字变整数，decode（解码）把整数变回文字；全流程必须锁死同一份词表</text>
  </g>
</svg>
</figure>

### 一、为什么不能直接「按字切」或「按单词切」？

刚开始接触大模型的人常会问：直接把每个字母/汉字当成一个编号，或者把字典里每个英文单词编一个号，不行吗？两种极端做法都会踩大坑：

| 切分思路 | 例子（\`"unbelievable"\`） | 致命问题 |
| --- | --- | --- |
| **按单个字符/字节切** | \`['u','n','b','e','l','i','e','v','a','b','l','e']\`（12 块） | 词表极小（只需 256 个字节），但**序列长得离谱**——注意力计算量随长度平方暴涨，模型读完一段话光拼字母就耗尽上下文窗口。 |
| **按完整单词切** | \`['unbelievable']\`（1 块） | 序列很短，但**词表会无限膨胀**：英文加复数/过去式、代码里的 \`getUserById\`、错别字、新网络热词永远收不完；没见过的词全变成 \`<UNK>\`（未知），模型直接变瞎。 |
| **按子词切（BPE，业界主流）** | \`['un', 'believ', 'able']\`（3 块） | **黄金平衡**：常见词一整块存下，生僻词/代码自动拆成几个高频词根拼出来；底层用 **256 个 UTF-8 字节兜底**，全世界任何文字、表情符号、代码都能无损表示，永远没有 \`<UNK>\`。 |

顺便解开一个著名的现实谜题：**为什么大模型经常数不清 \`"strawberry"\` 里有几个 \`r\`？** 因为在分词器眼里，\`"strawberry"\` 被切成了 \`["str", "aw", "berry"]\` 这 3 个整数 ID，模型从头到尾看到的都是 3 块整体积木，根本没有逐个字母去数！

### 二、手算一遍：字节级 BPE 到底怎么「长」出一张词表？

**字节级 BPE（Byte-level Byte Pair Encoding）** 听起来吓人，其实算法简单到小学生都能手算——核心只有一句话：**从 256 个基础字节出发，反复找出语料里出现最频繁的相邻一对，把它们粘成一个新编号，直到词表达到目标大小。**

假设我们的全部训练语料只有一行短短的字符串 \`"aaabdaaabac"\`（把每个字符先当成原始字节编号）：

1. **初始序列**（长度 11）：\`a a a b d a a a b a c\`
2. **第 1 轮合并**：统计所有相邻对，\`(a, a)\` 出现最多（4 次）→ 发明新编号 **\`X = "aa"\`**，替换后序列缩成 **\`X a b d X a b a c\`**（长度 9）。
3. **第 2 轮合并**：统计新序列，\`(X, a)\` 出现 2 次、\`(a, b)\` 出现 2 次 → 发明新编号 **\`Y = "Xa" = "aaa"\`**，序列缩成 **\`Y b d Y b a c\`**（长度 7）。
4. **第 3 轮合并**：统计新序列，\`(Y, b)\` 出现 2 次 → 发明新编号 **\`Z = "Yb" = "aaab"\`**，序列缩成 **\`Z d Z a c\`**（长度 5）。

你看：仅仅合并 3 轮，长度就从 11 压到了 5，而且把 \`Z → Yb → Xab → aaab\` 一层层展开就能**100% 无损还原原文**！

再补一个对中文读者非常关键的底层事实：**UTF-8 字节底**。在计算机 UTF-8 编码里，一个英文字母占 1 个字节，而一个汉字（比如 \`"猫"\`）占 **3 个字节**（\`[231, 140, 171]\`）。如果训练分词器时中文语料给得太少，这 3 个字节没机会被 BPE 合并成一个整字，结果**一个汉字就要消耗 2~3 个 token**（这就是早期英文为主的模型读中文又贵、上下文又短的根本原因）。

### 三、从零造一张生产级词表的 7 个步骤

工业界（GPT / Llama / Qwen / DeepSeek）训一张正式词表，严格按下面 7 步走：

| 步骤 | 做什么 | 决定了什么 |
| --- | --- | --- |
| **1. 定语料配比** | 决定英文、中文、代码、数学、网页各占多少比例 | 哪些片段高频出现、哪种语言更「省 token」 |
| **2. 预分词正则** | 在 BPE 之前先把空格、数字、标点、汉字边界切开 | 防止把 \`"cat."\` 和 \`"cat?"\` 混成两个词；数字按 1–3 位切开以免算术崩坏 |
| **3. 256 字节打底** | 把 UTF-8 的 0–255 全部作为基础词表 | 任意语言/emoji/二进制文本 100% 可表示且可逆 |
| **4. 跑 BPE 合并** | 反复合并最高频相邻对，直到目标词表大小（如 128K） | 词表压缩率与序列长度 |
| **5. 注入特殊符** | 在词表尾部预留特殊控制 ID（如 \`<|begin_of_text|>\`、\`<|eot_id|>\`、工具调用标记） | 模型靠这些**不可被普通正文伪造的特殊 ID**区分「系统提示 / 用户提问 / 助手回答 / 话到哪结束」 |
| **6. 冻结并版本化** | 保存 \`tokenizer.json\` 与合并表，打上版本号 | 从这一刻起，ID 空间锁死 |
| **7. 再建嵌入并预训练** | 按冻结后的 \`vocab_size\` 创建嵌入表，开始预训练 | **中途换词表 ≈ 整张嵌入表作废并重训** |

### 四、怎么评判一张分词表好不好？

**四条底线**（缺一不可）：**可逆**（encode 再 decode 还原原文）、**全覆盖**（不出现 \`<UNK>\`）、**确定稳定**（同一段话每次编出相同 ID）、**全链路一致**（预训练、微调、推理必须用同一份表）。

跨过底线后，好坏是一组**工程权衡**：
- **压缩率（Fertility，平均一个词拆成几片）**：同样意思用的 token 越少，上下文窗口越长、训练推理越省钱。
- **多语言公平性**：同一句话中文和英文的 token 数不能差太远，否则中文用户的有效上下文直接缩水。
- **结构保全**：代码缩进（4 个空格合为一个 token）、JSON 符号、数字位宽不能被切得稀碎。
- **词表大小 \`V\` 的两难**：常见 \`32K–200K\`。\`V\` 越大序列越短，但**嵌入表和输出层参数量正比于 \`V × D\`**（比如 Llama 3.2 1B 的 \`128,256 × 2,048\` 单嵌入表就占了 2.6 亿参数，超过全模型四分之一！），最后一步 Softmax 也更耗显存。

| 改进杠杆 | 怎么做 | 对整模的影响 |
| --- | --- | --- |
| **调语料配比** | 提高中文/代码/数学比例 | 对应领域 token 变省，但其他领域可能轻微变长 |
| **优化预分词正则** | 保护缩进、数字位宽、CJK 边界 | 性价比最高，常比盲目扩大词表更有效 |
| **表尾追加特殊符** | 旧 ID 不动，只在末尾加新 ID | 只需把嵌入表扩几行并继续微调，无需从零重训 |
| **更换算法族或重排旧 ID** | BPE 换 Unigram 或重训全新表 | **旧权重全部对不上行号**，必须重建嵌入并大规模重训 |

### 五、主流开源模型都在用什么分词表？

| 模型家族 | 路线与词表规模 | 工程特点 |
| --- | --- | --- |
| **Llama 3 / 3.2** | Byte BPE（tiktoken 风格），**128K+** | **本课贯穿例子**；相比 Llama 2 的 32K 扩到 128K，多语言和代码压缩率大幅提升 |
| **GPT-4 / GPT-4o** | \`cl100k\`（~100K）→ \`o200k\`（~200K） | 换代时把词表翻倍以大幅压缩非英语 token；新旧表权重不互通 |
| **Qwen 2.5 / 3** | 自研 Byte BPE，**~152K** | 中文与代码压缩率极高，内置丰富的对话与工具调用特殊符 |
| **DeepSeek-V3** | Byte BPE，**~128K** | 针对中英与代码做了专门的预分词与语料配比优化 |
| **Kimi K2** | tiktoken 风格，**~163K** | 专门优化了中文正则切分边界 |
| **早期 BERT / 传统多语言** | WordPiece / Unigram（SentencePiece） | 编码器时代或部分多语言模型常见，与现代解码器 BPE 规则不同 |

### 六、本课两层代码怎么跑

本课配套两个脚本：
1. **亲手长出一张微型 BPE 表**（无需联网、无需下载模型）：\`chapters/01-inference/ep02_teach_bpe.py\`（核心实现在 \`arche/teach_bpe.py\`），直观打印每一轮合并了哪一对字节、长度怎么一步步缩短。
2. **加载 Llama 3.2 官方成品词表**：\`chapters/01-inference/ep02_tokenizer.py\`，用官方词表亲手 \`encode\` / \`decode\` 中英文句子，观察每个词被切成了什么 ID。

\`\`\`python
from arche.tokenizer import load_tokenizer
tok = load_tokenizer()
ids = tok.encode("The cat sat on the mat.")
print(ids, "->", tok.decode(ids))
\`\`\`

## 动手

先跑零依赖的教学 BPE（看词表怎么一步步合并出来）：

\`\`\`bash
python chapters/01-inference/ep02_teach_bpe.py
\`\`\`

再试 Llama 3.2 官方分词器（需先在 Hugging Face 同意 Llama 3.2 协议并登录）：

\`\`\`bash
huggingface-cli login
python chapters/01-inference/ep02_tokenizer.py
\`\`\`

国内网络可加镜像：\`export HF_ENDPOINT=https://hf-mirror.com\`

## 翻车

- **\`ep02_tokenizer.py\` 报 401 / 403**：未在 Hugging Face 页面点同意 Llama 3.2 协议，或未执行 \`huggingface-cli login\`；教学脚本 \`ep02_teach_bpe.py\` 完全离线不需要登录。
- **自己乱改 \`vocab_size\` 加载官方权重报错**：权重里的嵌入矩阵行数和官方词表严格绑定，改 1 行都会形状不匹配。

## 下一章

**嵌入层**（\`/cn/embedding/\`）：词表冻结、拿到整数 ID 之后，模型怎么通过查表把整数变成高维浮点向量。

`,
  },
{
    id: 'embedding',
    ep: '03',
    title: '嵌入层',
    summary: 'id → 查表取出一排小数；为什么要小数，而不是词典释义。',
    script: 'chapters/01-inference/ep03_embedding.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    demo: 'embedding',
    markdown: `## 要点

**嵌入表**是一张 \`V×D\` 大表：每个 token id **查出**一行 \`D\` 个小数（\`gather\` / \`nn.Embedding\`）。网络只会对张量做加减乘；id 只是标签，没有几何。没有小数行，注意力/FFN 就没东西吃——**预训练写出那些行**。

分词器冻结后，定好 \`V\`、\`D\`（以及是否绑权），随机初始化，再用 next-token 训练改写出现过的行；或与配对分词器一起加载官方小数。

### id 怎么变成小数

把它想成**储物柜墙**，不是词典释义：

1. 分词说：这段字切成 id \`7, 3, 7\`
2. 墙上有 \`V\` 个柜子（词表有多大就有多少柜），每个柜子里固定放 **\`D\` 个小数**（Llama 3.2 1B 里 \`D=2048\`）
3. **变成小数 = 打开对应柜门，把那一排放出来**（代码里叫 \`gather\` / \`Embedding\` 查表）  
   - id \`7\` → 第 7 行那 \`D\` 个数  
   - id \`3\` → 第 3 行  
   - 同一个 id **永远**对应同一行（训练前随机填、训练后被改成「有用的」数）

极小例子（\`D=3\`，假数）：

| id | 嵌入行（3 个小数） |
| --- | --- |
| 3 | \`0.2, -0.1, 0.5\` |
| 7 | \`-0.3, 0.8, 0.1\` |

输入 id 序列 \`[7, 3, 7]\` → 输出矩阵三行：先第 7 行，再第 3 行，再第 7 行。**没有公式把 7「算成」小数**；就是查表。

**为什么非要小数？** 后面的注意力、FFN 只吃小数张量。训练会把常一起出现的 token 的行推近或排开；行号必须和分词 id **同一套编号**，换表重编号会乱套。

一句话：**分词负责编号；嵌入负责给每个号一排可训练、可计算的初始向量。** 表不好，后面全在噪声上练；表和分词错位，整条管线废。

建表时先**随机填**。整网做 next-token 训练：猜错了就反传，**改动出现过的那些行**——常用 token 的行被改得最多。训完写入检查点；推理时只加载、取行。本课也可直接加载 Llama 官方已经训好的行。

本页上方的互动就是在做「按 id 取行」。

\`\`\`mermaid
flowchart LR
  ids[分词得到 id] --> gather[按行号取嵌入]
  gather --> floats[得到 T×D 小数]
  floats --> blocks[后面各层只吃小数]
\`\`\`

### 从零建嵌入表

**不是**手填释义，也**不是**再跑 BPE。BPE 决定「谁是几号」；嵌入决定「几号柜子里放哪串数」——数主要靠**预训练**写进去。

| 步骤 | 做什么 | 说明 |
| --- | --- | --- |
| **1. 锁定 V** | \`V = 分词词表大小\`（含特殊符） | 与上一章出厂一致 |
| **2. 选定 D** | 如 Llama 3.2 1B 用 **2048** | 架构超参；与隐藏层宽度一致 |
| **3. 建模块** | \`nn.Embedding(V, D)\` 或等价 | 随机初始化 |
| **4. 决定是否绑权** | 小模型常 \`embed ↔ lm_head\` 共享 | 大模型有时解开 |
| **5. 预训练** | next-token CE；反传更新**出现过的行** | 嵌入与整网一起长 |
| **6. 存盘** | \`embed_tokens.weight\` 等进检查点 | 推理只加载、取行 |
| **7. 变更时** | 扩特殊符 → **扩行再训**；换分词表 → **整表作废重来** | 成本差几个数量级 |

初始化只是「空柜壁」；**数是训练写进去的**。本课假表演示取行与一步更新；真表来自官方权重或你自己的预训练。

### 什么样的嵌入表算好

**自己核对**

- **形状**：\`(V, D)\` 与配置、分词一致；\`T\` 个 id → \`T\` 行。  
- **配对**：行 \`i\` ↔ 分词 id \`i\`（跨模型绝不混表）。  
- **数值健康**：无 NaN/Inf；尺度可被 RMSNorm 等稳住。  
- **契约**：本课栈用 RoPE；嵌入不加绝对 PE（除非整栈改）。

很少单独打「嵌入分」。主要看同设定下整模的 loss 与评测——预训练目标是否吃满、维度够不够用、长尾 id 有没有学到、绑权是否合适，都体现在那里。

### 改进嵌入 · 对大模型整体的影响

| 改进杠杆 | 怎么做 | 整模影响 |
| --- | --- | --- |
| **更好的预训练** | 数据、步数、稳定性（norm、lr…） | 主路径：嵌入随整网变好 |
| **调 D** | 改架构宽度 | 全局容量；需重训 |
| **绑 / 解绑 LM head** | tie 或拆开再训 | 小模型常 tie；大模型看消融 |
| **扩词表** | 表尾加行，新行初始化后继续训 | 支持新特殊符/域；旧行可保留 |
| **换分词** | 新 V | **必须重建嵌入并重做预训练**（或昂贵的迁移） |
| **只换嵌入初始化** | 如用旧模型行做热启动 | 有时加快收敛；错误配对会毁模型 |
| **冻结嵌入微调** | 少数据时冻住 | 减过拟合；表达上限也可能降 |

从零的顺序：分词冻结 → 定 \`V,D\` 与是否 tie → 随机嵌入 + 整网预训练 → 需要协议符再**扩行**继续训。**不要**把 Llama 嵌入塞进 Qwen 分词，或反过来。

### 业界与开源常见做法

| 模型 / 系 | 嵌入怎么做 | 备注 |
| --- | --- | --- |
| **Llama 3 / 3.2** | \`nn.Embedding\` 风格查表；小规格常 **tie** LM head；**无**嵌入绝对 PE | **本课例子**；RoPE 管位置 |
| **Qwen** | 查表 + RoPE；自训词表决定 V | 与自有分词严格配对 |
| **DeepSeek** | 查表；前沿侧重点在 MLA/MoE 等 | 分词多语言友好则嵌入行更「值」 |
| **GPT 系（公开信息）** | 大词表 → 更大嵌入矩阵；换代扩表则嵌入重做 | \`o200k\` 不是在 \`cl100k\` 嵌入上打补丁那么简单 |
| **BERT 一代** | 常加 token + segment + **绝对位置** 三路嵌入 | 与现代 decoder「嵌入纯查表 + RoPE」不同 |
| **MoE 大模型** | 嵌入仍多是共享查表；稀疏在 FFN 专家 | 嵌入不是 MoE 的主戏，但 V 仍贵 |

共识：嵌入 = **可学习查表**，跟分词 **出厂一对**；改进嵌入 ≈ 改进预训练与词表；开放权重里矩阵在 safetensors 里，你从零训就把训练结果写进去。

### 本课代码

\`\`\`python
# arche/embedding.py — 建表与取行
self.weight = nn.Embedding(vocab_size, embed_dim)
return self.weight(token_ids)
\`\`\`

\`\`\`python
# 从零：随机表 → 一步更新（教学）
emb = TokenEmbedding(V, D)
loss = F.cross_entropy(head(emb(ctx)[:, -1]), target)
loss.backward(); opt.step()  # 出现过的行被改写
\`\`\`

\`\`\`bash
python chapters/01-inference/ep03_embedding.py
\`\`\`

预期：形状、取行、一步后某行的平均 |Δ|、有限性检查。真 Llama：\`V≈128256\`，\`D=2048\`（1B），在官方检查点中。

## 动手

\`\`\`bash
python chapters/01-inference/ep03_embedding.py
\`\`\`

## 下一章

**预训练**（\`/cn/pretrain/\`）：猜下一个词的训练回路——**写出**那些小数行（以及整棵主干）。

`,
    latex: 'X = \\mathrm{Embed}(t_{1:L}) \\in \\mathbb{R}^{L \\times d}',
  },
{
    id: 'pretrain',
    ep: '18',
    title: '预训练',
    summary: '猜下一个词：错位、交叉熵、反传——嵌入和权重怎样被写出来。',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    demo: 'pretrain',
    markdown: `## 要点

**因果语言建模**（下一个 token 预训练）是用海量原文自学权重的主线：只看左边的 token，给词表每个 id 打分，训练让**真的下一个 id**概率升高。这一个目标负责**写出**嵌入行和几乎全部主干——没有它只剩随机空壳，或只能加载别人的 checkpoint（如后面的 Llama 例子）。流程是：分词 → 嵌入 → 前向 → **错位（shift）**让位置 \`t\` 预测 id \`t+1\` → 交叉熵 → 反传 → 优化器一步，在语料上反复进行。

业界叫法相同：nanoGPT 的 \`X,Y\` 窗、Hugging Face「causal LM」、Llama 3 / DeepSeek 的「先 pretrain 再 align」。

### 训练目标

对序列 \\(x_1,\\ldots,x_T\\)：

\\[
p(x_1,\\ldots,x_T)=\\prod_t p(x_t \\mid x_{<t})
\\]

训练最小化平均**负对数似然** = 逐 token **交叉熵**。标签来自文本自己（自监督）。

| 名字 | 含义 |
| --- | --- |
| **logits** | softmax 前的分数，形状 \`(batch, time, V)\` |
| **next-token CE** | 每个时间步惩罚「真下一 id」概率过低 |
| **因果** | 位置 \`t\` 不能看见 \`t\` 之后的 token |

### 为什么要这样设计

| 选择 | 原因 |
| --- | --- |
| 预测**下一个** id | 任意原文都能变成训练信号 |
| 一次前向、多位置监督 | 长 \`T\` 的序列约贡献 \`T-1\` 个合法猜题（靠因果 mask） |
| 词表上的 CE | 对应「离散选词」；经 softmax 可反传 |
| 更新**嵌入 + 全部积木** | 嵌入章的小数不是手填的——在这里被改写 |
| 先 pretrain 再 SFT/DPO | 对齐是转向，不是从零发明「会猜词」 |

推理 vs 训练：

| | 推理 | 训练（本章） |
| --- | --- | --- |
| 真下一 id | 不知道 | batch 里已知 |
| logits 之后 | 采样 / argmax | 与真 id 做 CE |
| 权重 | 通常冻住 | 每步更新 |

### 错位、损失与一步训练

假 ids \`[10, 20, 30]\`：

| 位置 | 概念上看到的 | 要预测 |
| --- | --- | --- |
| 0 | \`10\` | \`20\` |
| 1 | \`10,20\` | \`30\` |

**本仓库实现**（[\`arche/train/pretrain.py\`](https://github.com/chaxus/arche/blob/main/arche/train/pretrain.py)）：

\`\`\`python
def lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """用位置 0..T-1 预测 token t+1。"""
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),  # 去掉最后时刻
        targets[:, 1:].reshape(-1),                   # 去掉第一个 id
    )
\`\`\`

同一份 \`batch\` 既当输入，又当标签来源：\`logits[t]\` 对齐 \`targets[t+1]\`。

一步：

\`\`\`python
opt.zero_grad(set_to_none=True)
logits, _ = model(batch)       # (B, T, V)
loss = lm_loss(logits, batch)
loss.backward()
opt.step()
\`\`\`

实验脚本（[\`ep18_pretrain.py\`](https://github.com/chaxus/arche/blob/main/chapters/02-training/ep18_pretrain.py)）：玩具 \`Llama\` + 随机 id batch + \`train_pretrain_steps\` → 打印 loss 起止。

**HF 坑：** \`DataCollatorForLanguageModeling(mlm=False)\` 常把 \`labels = input_ids\` **不预先错位**；Transformers 的 CausalLM 在 \`forward\` **内部** shift。手写回路（本课 / nanoGPT）是显式 shift。**不要 shift 两次。**

\`\`\`mermaid
flowchart LR
  batch[ids_BT] --> fwd[model前向]
  fwd --> logits[logits_BTV]
  logits --> shift[错位对齐]
  shift --> ce[交叉熵]
  ce --> bwd[反传]
  bwd --> adam[AdamW一步]
\`\`\`

随机初始化时，loss 大约 \`log(V)\`（均匀猜词表）。

### 自己核对

- 只错一位；因果成立（不漏未来）。
- 梯度打到嵌入行与主干；无 NaN。
- 合理窗口内 loss 下降；抽样不那么胡说。
- 放大训练时对齐公开 pretrain 菜谱（后章）。

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| 更多/更好的 token | 能力上限主因 |
| shift / mask 正确 | 错了会静默训歪 |
| lr / 裁剪 / 累积 | 能不能跑完（下一章） |
| 训练不足 | 嵌入**和**深层都弱 |

后文拆开**数据窗**、**优化器**、**前沿规模菜谱**；本章专注「目标 + 一步」。

### 业界指针

- Raschka：input/target 窗怎么切  
- nanoGPT \`train.py\`：可读完整环  
- HF LLM Course ch7.6：从零因果 LM  
- Llama 3 / DeepSeek 报告：目标同族，规模与结构不同  

### 本课

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

页内可拖 lr / 步数。前向积木细节在数据/优化引物之后的 RMSNorm→…。

## 动手

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## 下一章

**预训练数据**（\`/cn/pretrain-data/\`）：batch 与滑窗怎么来。

`,
  },
{
    id: 'pretrain-data',
    ep: '18b',
    title: '预训练数据',
    summary: '切窗、打包、组 batch——文本如何变成 CE 能吃的 (B, T)。',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    markdown: `## 要点

预训练要把原文变成损失能吃的 **\`(batch, time)\` id 张量**。路径是：文档 → 分词 → 切窗或打包 → 组 batch →（可选）pad / mask。上一章的目标不变；**数据形状**决定每步看见什么信号。窗切错——把 pad 当标签、漏未来、乱拼接——会静默浪费或训歪。无论 shift 写在 collator 还是模型里，**labels 的错位规则必须与 \`lm_loss\` 一致**。

### batch 里有什么

| 零件 | 作用 |
| --- | --- |
| **文档** | 原文（网页、书、代码…） |
| **token ids** | 分词器输出（BPE 等） |
| **窗 / block** | 模型一次看见的长度 \`T\`（上下文） |
| **batch** | \`B\` 个窗叠成 \`(B, T)\` |
| **labels** | 同一串 ids，按 shift（或 HF 内部 shift）解释 |

两种常见布局：

| 布局 | 想法 |
| --- | --- |
| **滑窗 / 切块** | 长 id 流切成不重叠或步长 \`T\` 的块（nanoGPT 风格） |
| **打包 packing** | 多篇短文拼进一条，用分隔/注意力边界，GPU 更满 |

### 设计时要注意什么

| 压力 | 后果 |
| --- | --- |
| GPU 喜欢密实 \`(B,T)\` | 倾向 packing，而不是碎短序列 |
| 上下文 \`T\` | 限制「下一个 token」能回看多远 |
| pad | **不能**当真词来训（mask 或 ignore_index） |
| 文档边界 | 盲拼接会跨无关文档造假「下一词」，除非 mask |

### 本仓库的玩具窗

实验 batch 是随机 id，教**回路**，不是真语料：

\`\`\`python
batch = torch.randint(0, V, (B, T))
logits, _ = model(batch)
loss = lm_loss(logits, batch)  # 用 batch[:, 1:] 作目标
\`\`\`

生产草图（概念，类 nanoGPT）：

\`\`\`python
# tokens: 一维长 id 流
ix = torch.randint(0, len(tokens) - T, (B,))
x = torch.stack([tokens[i : i + T] for i in ix])
y = torch.stack([tokens[i + 1 : i + T + 1] for i in ix])
# 再 CE(model(x), y) —— y 已错位；不要再 shift
\`\`\`

**HF：** collator 若 \`labels == input_ids\`，**模型内部** shift；若你自己造 \`y\`，CE **不要**再 shift。

\`\`\`mermaid
flowchart TD
  docs[原文] --> tok[分词]
  tok --> stream[id流]
  stream --> win[切窗或打包]
  win --> bat[叠成_BT]
  bat --> loss[与lm_loss同一套错位]
\`\`\`

### 自己核对

- 每个监督位置有真下一 id，或已被 mask。
- label / 输入错位与损失实现一致，没有 shift 两次。
- token 利用率高（少纯 padding）。
- 领域混合覆盖你关心的场景。

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| 更干净/更多 token | 底座更强 |
| 更长 \`T\` | 长程猜词更好（成本↑） |
| packing 质量 | 吞吐与每天有效更新 |
| 领域配比 | 模型「流利」在哪些域 |

### 本课

暂无同一脚本：

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

把随机 batch 当成「假窗」。真 DataLoader 离开玩具脊柱后再接。

## 动手

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## 下一章

**预训练优化**（\`/cn/pretrain-optim/\`）：AdamW、学习率、梯度裁剪、累积。

`,
  },
{
    id: 'pretrain-optim',
    ep: '18c',
    title: '预训练优化',
    summary: 'AdamW、学习率、裁剪、累积——让 CE 一步跑得稳。',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    markdown: `## 要点

损失写对之后，**每步的优化器一侧**决定权重能不能稳定更新。AdamW、学习率（与日程）、梯度裁剪、梯度累积是常见旋钮。CE 对了、优化器烂了，仍会得到 NaN、发散或 loss 不动——离开玩具规模，**怎么迈步**决定跑不跑得完。骨架是：\`zero_grad\` → 前向 → loss → \`backward\` →（可选 clip）→ \`optimizer.step\` →（可选 lr schedule；显存不够时用微 batch **累积梯度**）。

### 会动到的旋钮

| 旋钮 | 作用 |
| --- | --- |
| **AdamW** | 自适应动量 + **解耦 weight decay**（Llama/nanoGPT 类菜谱默认） |
| **lr** | 步长；太大易炸，太小爬行 |
| **schedule** | 先 warmup 再衰减（cosine / WSD / …），避免早期撕碎随机嵌入 |
| **grad clip** | 限制全局梯度范数（如 1.0）抗尖峰 |
| **grad accum** | \`K\` 个微 batch 累加梯度 ≈ 更大有效 batch |

本仓库玩具环（[\`train_pretrain_steps\`](https://github.com/chaxus/arche/blob/main/arche/train/pretrain.py)）：

\`\`\`python
opt = torch.optim.AdamW(model.parameters(), lr=lr)
for batch in batches:
    opt.zero_grad(set_to_none=True)
    logits, _ = model(batch)
    loss = lm_loss(logits, batch)
    loss.backward()
    opt.step()
\`\`\`

尚无 schedule/clip——刻意如此。生产在同一骨架外包一层。

### 各自在解决什么

| 选择 | 原因 |
| --- | --- |
| AdamW 而非纯 SGD | token 梯度偏稀疏 + 参数极多；自适应步长更稳 |
| Weight decay | 轻度正则；AdamW 形式对齐业界 LLM 实践 |
| Warmup | 早期 CE 很大（\`~log V\`）；硬 lr 会打烂初始化 |
| Clip | 一个坏 batch 不该炸掉浮点 |
| 累积 | 显存不够时仍保持有效 batch |

### 累积草图

\`\`\`python
opt.zero_grad(set_to_none=True)
for micro in micro_batches:
    loss = lm_loss(*model_and_shift(micro)) / K
    loss.backward()          # 梯度累加
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
# scheduler.step()  # 若有
\`\`\`

\`\`\`mermaid
flowchart LR
  mb[微batch] --> bwd[反传_x_K]
  bwd --> clip[梯度裁剪]
  clip --> step[AdamW一步]
  step --> sch[lr日程]
\`\`\`

### 自己核对

- loss / 梯度无 NaN/Inf（clip 后）。
- 每个**优化器**步才 \`zero_grad\`（累积时别清早了）。
- 合理窗口内 loss 下行。
- 放大时 lr 日程对齐已知菜谱。

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| lr / warmup | 深层 + 嵌入是否训得动 |
| 有效 batch（B×accum×卡数） | 更新噪声 vs 稳定 |
| clip 阈值 | 扛尖峰 vs 更新过弱 |
| decay 设错 | 过度收缩或正则不足 |

### 本课

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

页内把 lr 拧高到 loss 发疯——就是缩小版的优化课。

## 动手

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## 下一章

**预训练规模**（\`/cn/pretrain-scale/\`）：前沿菜谱如何拉长同一条环。

`,
  },
{
    id: 'pretrain-scale',
    ep: '18d',
    title: '预训练规模',
    summary: '同一条 next-token 环如何放大到前沿：token、阶段、并行。',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 10,
    markdown: `## 要点

你已学过的 next-token 环与前沿实验室跑的是**同一条**——差别在 **更多 token、分阶段菜谱与并行**，而不是换目标。Llama 3.2 ~1B 与万亿 token 大跑共享 **CE + 一步**；差别在数据量、lr 日程、集群账，以及有时 **结构**（稠密 vs MoE）。本章是一张地图，避免「玩具 loss 降了就毕业」。读公开菜谱时，把它看成预训练 / 预训练数据 / 预训练优化的延伸：仍是 CE，难的是数据、优化与工程。

### 放大时动哪几根轴

| 轴 | 玩具（本课） | 前沿形态 |
| --- | --- | --- |
| **Tokens** | 几个随机 batch | 万亿级真 token |
| **步数 / 阶段** | 一条平坦环 | 多段 lr、数据配比、加长上下文 |
| **Batch** | 很小的 \`B,T\` | 累积 + 数据并行撑起巨大有效 batch |
| **模型** | 极小稠密 \`Llama\` | 稠密 1B–70B+ 或 MoE（DeepSeek）+ MLA |
| **硬件** | 单进程 | Megatron/FSDP/流水线式切分 |

Llama 3 类公开报告：长 pretrain + 短高质量 anneal / 长上下文阶段——心里仍是 next-token。

DeepSeek-V2/V3：**同一族因果 LM**，不同的是**块**（MLA + MoE）——见 Frontier；训练仍是 CE + 大数据优化。

### ep18 之后常见的错觉

| 错觉 | 现实 |
| --- | --- |
| 「随机 id 上 loss 降了」 | 只证明**回路**，不是语言能力 |
| 「抄 AdamW 默认就行」 | 放大后要 warmup/日程/clip |
| 「只把模型变大」 | 数据质量 × token 量往往更关键 |
| 「SFT 能救烂底座」 | 对齐改风格；弱 pretrain 仍然弱 |

### 四行读懂一篇菜谱

打开 Llama / DeepSeek / Megatron 文时，对照：

1. **目标** → 仍是 next-token CE（预训练）  
2. **数据** → 配比、packing、上下文日程（预训练数据）  
3. **优化** → AdamW、lr 形状、clip、有效 batch（预训练优化）  
4. **系统** → 并行、精度、checkpoint（更后 / 运维）

\`\`\`mermaid
flowchart TD
  obj[同一CE目标] --> data[更多更好的token]
  data --> opt[稳定的大batch优化]
  opt --> sys[多卡切分]
  sys --> align[再SFT_DPO]
\`\`\`

### 自己核对

- 能说出论文动的是哪根轴（数据、优化、系统、结构）。
- 不把 MoE **结构**误当成另一种**损失**。
- 知道「复现 Llama」前还有工程章。

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| Token 预算 | 能力主因 |
| 分阶段数据 / LR | 稳定与末期质量 |
| 并行效率 | 预算是否用得起来 |
| 结构（GQA/MoE/MLA） | 每 token 成本与显存——不是新目标 |

### 本课

入口仍是：

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

脊柱下一步：稠密**积木**（RMSNorm→…），让 \`model(batch)\` 背后的前向不再是黑盒——再 HF 对齐权重，再 **SFT/DPO**。

## 动手

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## 下一章

**RMSNorm**（\`/cn/rmsnorm/\`）：你刚在训的那次前向里的第一块积木。

`,
  },
{
    id: 'rmsnorm',
    ep: '04',
    title: 'RMSNorm',
    summary: '注意力和 MLP 前，把向量尺度稳住。',
    script: 'chapters/01-inference/ep04_rmsnorm.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    markdown: `## 要点

**RMSNorm** 按 token 稳住激活尺度：除以均方根，再乘可学习的 \`γ\`；不减均值、无 bias。深的 next-token 栈没有归一化容易炸或塌，Llama 风格 **pre-norm**（先 norm 再 attention / MLP）让从零堆深度训得动。实践上在每个 pre-norm 位点放 \`RMSNorm(D)\`，\`γ\` 初值约 1，与整网一起训练。

### 公式与代码

\\[
\\mathrm{RMSNorm}(x)=\\frac{x}{\\sqrt{\\mathrm{mean}(x^2)+\\varepsilon}}\\odot\\gamma
\\]

仓库（[\`arche/norms.py\`](https://github.com/chaxus/arche/blob/main/arche/norms.py)）：

\`\`\`python
variance = x_f.pow(2).mean(dim=-1, keepdim=True)
x_normed = x_f * torch.rsqrt(variance + self.eps)
return (self.weight.float() * x_normed).to(orig_dtype)
\`\`\`

在 float32 里算再 cast 回去——与 HF Llama 同一类稳定性手法。

### 相对 LayerNorm 与摆放位置

| 选择 | 原因 |
| --- | --- |
| 不减均值 | 稍省；对齐 Llama/Qwen 菜谱 |
| 只有可学习 \`γ\` | 单位 RMS 后再按通道缩放 |
| **Pre-norm** | 稳住 attn/MLP *输入*，深度才活 |
| 嵌入之后、积木之前 | 有了向量就要先「稳住尺子」 |

GPT-2 教学常是 LayerNorm + post-norm。本课例子是 **RMSNorm + pre-norm**。

### 怎么接进网络

| 步骤 | 做什么 |
| --- | --- |
| 1 | 注意力前、SwiGLU 前各一个（见 block） |
| 2 | LM head 前再一个最终 RMSNorm（见 stack） |
| 3 | \`ε\` 对齐 checkpoint（\`norm_eps\`） |
| 4 | 训或加载；勿在外来权重下 LN↔RMSN 混用 |

### 自己核对

- 形状不变；有 \`ε\`；pre-norm 位点对齐菜谱。
- \`γ=1\` 时 RMS≈1；深前向更少 NaN。
- 整模 loss / HF 对齐才是终审。

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| LN → RMSN | 结构级变更 ⇒ 重训 |
| Pre vs post | 深度可训性 |
| \`γ\` / lr | 耦合收敛 |

### 本课

\`\`\`bash
python chapters/01-inference/ep04_rmsnorm.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep04_rmsnorm.py
\`\`\`

## 下一章

**RoPE**（\`/cn/rope/\`）：把位置写进 Q/K。

`,
    latex:
      '\\mathrm{RMSNorm}(x) = \\frac{x}{\\sqrt{\\mathrm{mean}(x^2)+\\varepsilon}} \\odot \\gamma',
  },
{
    id: 'rope',
    ep: '05',
    title: 'RoPE',
    summary: '用旋转把位置写进 Q/K，而不是贴在嵌入上。',
    script: 'chapters/01-inference/ep05_rope.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    demo: 'rope',
    markdown: `## 要点

**RoPE**（旋转位置编码）按 token 位置旋转 Q、K，让**相对距离**进入注意力点积。嵌入说明「是哪个词」，注意力还要「在哪」。在嵌入上挂绝对位置表是旧做法；现代稠密 Llama、Qwen、DeepSeek 在 Q/K 上用 RoPE。选定 \`rope_theta\`，缓存 cos/sin，用 \`rotate_half\` 与 Q/K 组合；长上下文缩放留到后章。

### 代码里怎么施加

仓库（[\`arche/rope.py\`](https://github.com/chaxus/arche/blob/main/arche/rope.py)）：

\`\`\`python
def apply_rotary_emb(x, cos, sin):
    return (x * cos) + (rotate_half(x) * sin)
\`\`\`

\`build_rope_cache\` 预计算 \`0 .. seq_len-1\` 的 cos/sin。带 cache 解码时按 \`start_pos\` 切片。

### 设计上的取舍

| 选择 | 原因 |
| --- | --- |
| 只旋 Q/K | V 保持内容；位置进分数 |
| 旋转带来相对性 | Dot(q_m, k_n) 依赖 \`m-n\` |
| 大 \`theta\`（Llama 3: 50 万） | 比旧 10k 更能撑长上下文 |
| 对齐 checkpoint 的 theta/scale | PE 错了，加载权重后会静默变差 |

### 从零接上

| 步骤 | 做什么 |
| --- | --- |
| 1 | \`head_dim\` 偶数；由 \`theta\` 建 inv-freq |
| 2 | 缓存到最大序列（显存折中） |
| 3 | Q/K 投影之后、SDPA 之前施加 |
| 4 | 长上下文：Llama-3 波长平滑（后章 \`rope-scaling\`） |

### 自己核对

- 形状不变；头维偶数；Q、K 都施加。
- checkpoint 的 \`theta\` / scale 一致。
- 近邻与远邻分数有别。

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| Theta / scaling | 长上下文表现 |
| 绝对 PE → RoPE | 现代默认；勿与外来权重混家族 |
| 跳过 RoPE | 模型难以可靠用顺序 |

### 本课

\`\`\`bash
python chapters/01-inference/ep05_rope.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep05_rope.py
\`\`\`

## 下一章

**GQA**（\`/cn/gqa/\`）：省 KV cache 的头布局。

`,
    latex:
      'q_m^{\\prime} = R_{\\Theta,m} q_m,\\quad k_n^{\\prime} = R_{\\Theta,n} k_n',
  },
{
    id: 'gqa',
    ep: '06',
    title: 'GQA 注意力',
    summary: '多组 query 共用 KV，解码缓存更小。',
    script: 'chapters/01-inference/ep06_gqa.py',
    partId: 'trunk',
    estimatedMinutes: 18,
    demo: 'gqa',
    markdown: `## 要点

**分组查询注意力（GQA）** 让 Q 头多于 KV 头：多组 Q **共享**一组 K/V，仍是因果注意力。纯 MHA 每个 Q 头各存一对 KV，解码显存随长度涨得很快；GQA 大幅砍 cache，质量损失通常可控。Llama 3.2 ~1B 为 **32 Q / 8 KV**。选可整除的 \`n_q\` / \`n_kv\`，投影，RoPE，对 KV **repeat_interleave** 对齐 Q，再 SDPA；cache 只存 \`n_kv\` 个头。

### 本仓库里的形状

[\`CausalSelfAttention\`](https://github.com/chaxus/arche/blob/main/arche/attention.py)：

\`\`\`python
q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
# ... RoPE ...
k_full = new_cache.k.repeat_interleave(self.n_rep, dim=1)
v_full = new_cache.v.repeat_interleave(self.n_rep, dim=1)
attn = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=...)
\`\`\`

\`n_rep = num_heads // num_kv_heads\`。Cache 追加**窄** K/V；只在 matmul 时广播。

### MHA、GQA、MQA 与 MLA

| 布局 | 想法 | 代价 |
| --- | --- | --- |
| **MHA** | \`n_kv = n_q\` | 最强，cache 最大 |
| **GQA** | \`n_kv\` 整除 \`n_q\` | 开源中型默认 |
| **MQA** | \`n_kv = 1\` | 极致省 cache |
| **MLA** | 压缩潜变量 KV | 前沿（DeepSeek）—后部 |

改头数 ⇒ **重训**（否则对不上 checkpoint）。

### 从零接上

| 步骤 | 做什么 |
| --- | --- |
| 1 | 固定 \`embed_dim = n_q × head_dim\` |
| 2 | 选能整除 \`n_q\` 的 \`n_kv\` |
| 3 | 无 bias 的 Q/K/V/O（Llama 约定） |
| 4 | Prefill 用因果；有 cache 时看全部过去 key |

### 自己核对

- 分组合法；因果；权重头数对齐 config。
- Cache 字节约 MHA 的 \`n_kv/n_q\`。
- 同宽度下相对 MHA 质量站得住。

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| 更少 KV 头 | 解码显存 / 速度 |
| 太少 | 质量断崖 |
| MLA 路线 | 另一套压缩（Frontier） |

### 本课

\`\`\`bash
python chapters/01-inference/ep06_gqa.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep06_gqa.py
\`\`\`

## 下一章

**SwiGLU**（\`/cn/swiglu/\`）：稠密 FFN。

`,
  },
{
    id: 'swiglu',
    ep: '07',
    title: 'SwiGLU',
    summary: '现代前馈：门控 SiLU × up，再 down。',
    script: 'chapters/01-inference/ep07_swiglu.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    markdown: `## 要点

**SwiGLU** 是门控前馈：\`down(silu(gate(x)) * up(x))\`，三张**无 bias** 线性层。注意力在位置*之间*混合；FFN 在*每个*位置上单独变换。SwiGLU（不是纯 GELU MLP）是 Llama、Qwen 稠密默认；MoE 的 expert 常常就是同一块。选定 \`intermediate_dim\`、三张投影矩阵，接在 block 里第二次 pre-norm 之后。

### 仓库里的实现

[\`arche/mlp.py\`](https://github.com/chaxus/arche/blob/main/arche/mlp.py)：

\`\`\`python
class SwiGLU(nn.Module):
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
\`\`\`

gate / up 把 \`D → I\`；down 回到 \`I → D\`。无 bias——对齐 Llama 权重文件。

### 门控 FFN 与普通 MLP

| 选择 | 原因 |
| --- | --- |
| SiLU(gate)×up | 软门控；LM 上经验强 |
| 三矩阵 | 同 \`I\` 下比两矩阵 GELU MLP 参数略多 |
| 无 bias | 更省，对齐开源 Llama/Qwen 张量 |
| 按位置 | 易并行；配残差 |

### 从零接上

| 步骤 | 做什么 |
| --- | --- |
| 1 | 选 \`I\`（Llama 3.2 1B 由 config 给出） |
| 2 | \`gate_proj\` / \`up_proj\` / \`down_proj\` 均 bias=False |
| 3 | 放在 \`post_attention_layernorm\` 后 |
| 4 | 以后 MoE：许多 SwiGLU + router |

### 自己核对

- 进出维 \`D\`；无 bias；gate 上 SiLU。
- 用整模 loss / 质量评判，不孤立看 FFN。

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| 更宽 \`I\` | 容量与算力 |
| GELU → SwiGLU | 需重训 |
| MoE experts | 同一砖 × E，稀疏点火 |

### 本课

\`\`\`bash
python chapters/01-inference/ep07_swiglu.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep07_swiglu.py
\`\`\`

## 下一章

**Transformer block**（\`/cn/block/\`）：把零件夹成一层。

`,
    latex: '\\mathrm{FFN}(x)=W_d\\big(\\mathrm{SiLU}(W_g x)\\odot W_u x\\big)',
  },
{
    id: 'block',
    ep: '08',
    title: 'Transformer 块',
    summary: '可反复堆叠的一层残差三明治。',
    script: 'chapters/01-inference/ep08_block.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    markdown: `## 要点

**Transformer block** 是解码栈里可重复的一层：pre-RMSNorm → 注意力 → 残差 → pre-RMSNorm → SwiGLU → 残差。残差让你能叠很多层而梯度不至于死掉——进出同形状，才能把同一块重复 \`N\` 次（Llama 3.2 ~1B 的 **N=16**）。在 arche 里你在 [\`block.py\`](https://github.com/chaxus/arche/blob/main/arche/block.py) 接好这层「三明治」；每层自有权重，下一章在 stack 里重复它。

### 前向

[\`TransformerBlock\`](https://github.com/chaxus/arche/blob/main/arche/block.py)：

\`\`\`python
h, new_cache = self.self_attn(self.input_layernorm(x), cache=cache, start_pos=start_pos)
x = x + h
x = x + self.mlp(self.post_attention_layernorm(x))
return x, new_cache
\`\`\`

\`\`\`mermaid
flowchart LR
  x[x] --> n1[RMSNorm]
  n1 --> attn[GQA_RoPE]
  attn --> add1[残差加]
  add1 --> n2[RMSNorm]
  n2 --> ffn[SwiGLU]
  ffn --> add2[残差加]
\`\`\`

### 残差与 pre-norm

| 选择 | 意义 |
| --- | --- |
| 残差相加 | 梯度高速路；子层≈0 时近恒等 |
| Pre-norm（非 post） | 现代深训稳定 |
| 先 attn 后 MLP | Llama/Qwen 主线（非并行 attn∥MLP） |
| 每层 KV cache | 解码复用该层过去的 K/V |

### 从零搭

| 步骤 | 做什么 |
| --- | --- |
| 1 | 按 config 建 norm、\`CausalSelfAttention\`、\`SwiGLU\` |
| 2 | 保持进出 \`embed_dim\` |
| 3 | 贯通 \`cache\` / \`start_pos\` 供生成 |
| 4 | 在 stack 里重复 \`N\` 次 |

### 自己核对

| 必须成立 | |
| --- | --- |
| 残差是加；pre-norm 位置对；形状 \`(B,T,D)\` | |
| 每层 cache 独立 | |
| 尽量做到 | 深栈仍能训 / 加载且无 NaN |

### 对整模的杠杆

| 杠杆 | 影响 |
| --- | --- |
| 更大 \`N\` | 能力与成本 |
| Post → pre-norm | 从零深训成为可能 |
| 换内脏（MLA/MoE） | 前沿变体；block 边界仍在 |

### 本课

\`\`\`bash
python chapters/01-inference/ep08_block.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep08_block.py
\`\`\`

## 下一章

**整网 + LM head**（\`/cn/stack/\`）。

`,
  },
{
    id: 'stack',
    ep: '09',
    title: '堆叠 + LM head',
    summary: '整条路：嵌入 → 多层块 → 词表分数。',
    script: 'chapters/01-inference/ep09_stack.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    markdown: `## 要点

**稠密因果 LM 壳**把嵌入、\`Block×N\`、最终 RMSNorm 和词表头串起来：\`ids → embed → Block×N → 最终 RMSNorm → Linear(V) → logits\`。单层 block 还不算语言模型——预训练里的 \`model(batch)\` 调用的就是这整坨。按 config（\`V,D,N,heads,…\`）搭建，可选 **绑定** LM head ↔ embed（小 Llama 常绑），初始化后再加载或预训练。

### 前向

[\`Llama\`](https://github.com/chaxus/arche/blob/main/arche/model.py)：

\`\`\`python
x = self.embed_tokens(input_ids)
for layer, cache in zip(self.layers, caches):
    x, new_cache = layer(x, cache=cache, start_pos=start_pos)
x = self.norm(x)
return self.lm_head(x), new_caches
\`\`\`

Logits 形状 \`(B, T, V)\`——正是 \`lm_loss\` 错位后吃的东西。

### 绑定与最终 norm

| 选择 | 意义 |
| --- | --- |
| 最终 RMSNorm | 投向词表前再稳住 |
| 绑定 head↔embed | 参数更少；~1B 常见 |
| 不绑定 | 更大模型更自由 |
| 共享 config | HF 映射的唯一真相源 |

### 从零搭

| 步骤 | 做什么 |
| --- | --- |
| 1 | 填好 \`Llama32Config\` |
| 2 | \`ModuleList\` 放 \`N\` 个 block |
| 3 | 在 init/load 前设 \`tie_word_embeddings\` |
| 4 | 用预训练环训，或 \`from_pretrained\` |

### 自己核对

| 必须成立 | Logits \`(B,T,V)\`；config ↔ 权重；绑定一致 |
| 尽量做到 | 加载后或足够预训练步后质量可读 |

### 对整模的杠杆

| 杠杆 | 影响 |
| --- | --- |
| 深度 / 宽度 / V | 结构级；重训或谨慎迁移 |
| 换成 MoE | 替换 block 内 SwiGLU——骨架仍在 |
| 只拧栈 | 没有数据/优化配合意义有限 |

### 本课

\`\`\`bash
python chapters/01-inference/ep09_stack.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep09_stack.py
\`\`\`

## 下一章

**加载权重**（\`/cn/weights/\`）：用 Llama 小数填满空壳。

`,
  },
{
    id: 'weights',
    ep: '10',
    title: '加载权重',
    summary: '把真 Llama 3.2 张量拷进我们的模块。',
    script: 'chapters/01-inference/ep10_load_weights.py',
    partId: 'trunk',
    estimatedMinutes: 20,
    markdown: `## 要点

本章用 **键名映射** 把开源 Llama 3.2 检查点 **加载** 进你手写的栈：safetensors / HF 名字通过映射落到 arche 的 \`state_dict\`。随机权重是「图对、字胡说」；官方小数让同一次前向马上像语言模型。预训练章讲过小数怎么被写出来，这里 **借用** 一次跑完的结果，不必自己上集群也能生成和对齐。接受协议、下载、映射键、配对 **官方分词器**，再核对形状。

### 入口

[\`from_pretrained\`](https://github.com/chaxus/arche/blob/main/arche/load_weights.py) 建 \`Llama(cfg)\`，把 HF 张量拷进对应名字。

| 路径 | 作用 |
| --- | --- |
| **加载（本章）** | 例子 checkpoint → 马上能说话 |
| **预训练（更早）** | 这些小数从零怎么被写出 |
| **HF 对齐（稍后）** | 证明映射 + 公式对齐 HF logits |

### 映射要注意什么

| 风险 | 后果 |
| --- | --- |
| 键错 / 转置错 | 静默垃圾或崩溃 |
| 分词器错 | id 指到错误嵌入行 |
| dtype / 设备滑 | 慢或 NaN |
| 只加载一部分 | 「能跑」但层是坏的 |

### 清单

| 步骤 | 做什么 |
| --- | --- |
| 1 | 若门禁：\`huggingface-cli login\` |
| 2 | 解析模型 id（课默认 Llama 3.2 ~1B） |
| 3 | Config → 空 \`Llama\` → 拷权重 |
| 4 | **永远**用与 checkpoint 同一套分词器 |

### 自己核对

| 必须成立 | 无 missing/unexpected；形状对齐 |
| 必须成立 | 词表大小 = 嵌入行数 |
| 尽量做到 | 短生成像人话；随后 HF 对齐 |

### 对整模的杠杆

| 杠杆 | 影响 |
| --- | --- |
| 修键映射 | 解锁后续全部演示 |
| 恢复自己的 ckpt | 同一 API，你的小数 |
| 量化加载 | 见后部服务章 |

### 本课

\`\`\`bash
huggingface-cli login
python chapters/01-inference/ep10_load_weights.py
\`\`\`

## 动手

\`\`\`bash
huggingface-cli login
python chapters/01-inference/ep10_load_weights.py
\`\`\`

## 翻车

协议、登录、镜像——与分词器下载同类问题。

## 下一章

**文本生成**（\`/cn/generate/\`）：在 logits 上循环采样。

`,
  },
{
    id: 'generate',
    ep: '11',
    title: '文本生成',
    summary: '循环：logits → 采样 → 拼上 → 再来。',
    script: 'chapters/01-inference/ep11_generate.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    markdown: `## 要点

**自回归生成**是把 logits 变成文本的环：打分 → 选下一 token id → 拼上 → 停止。训好或加载好的栈只会吐分数，得用这条环包起来；产品差在采样与停止规则，形状都一样。取最后位置 logits，可选 temperature / top-k，贪心或采样，遇 EOS 或达长度停下——下一章的 KV cache 让长输出时这条环变快。

### 环的骨架

[\`arche/generate.py\`](https://github.com/chaxus/arche/blob/main/arche/generate.py) 大致：

\`\`\`python
# 每一步
logits, caches = model(ids_or_last_token, caches=caches, start_pos=...)
next_id = sample(logits[:, -1, :], temperature=..., top_k=...)  # 或 argmax
# 追加；EOS / max_new_tokens 时 break
\`\`\`

Prefill 一次跑完 prompt；开 cache 时 decode 每次只喂新 token。

### 旋钮改的不是权重

| 旋钮 | 改变的是 |
| --- | --- |
| Temperature / top-k / top-p | 挑选风格——不是模型小数 |
| 贪心 argmax | 确定、常偏闷 |
| EOS / 最大长度 | 体验与安全边界 |
| Chat template | 角色如何变成 id（后章） |

### 接上整条链路

| 步骤 | 做什么 |
| --- | --- |
| 1 | 用**配对**分词器编码 prompt |
| 2 | 前向 → 取最后时刻 logits |
| 3 | 采样或 argmax → 追加 id |
| 4 | 直到停止；id 解码回文本 |

### 自己核对

| 必须成立 | 会停；只见过去；合法词表 id |
| 尽量做到 | 真权重下短补全连贯 |
| 尽量做到 | 同 prompt + 贪心 ≈ 可复现 |

### 不重训也能调的行为

| 杠杆 | 影响 |
| --- | --- |
| 只改采样 | 不重训也能改行为 |
| 无 KV cache | 正确但体感 O(T²)—下一章修 |
| 约束解码 | 结构化输出 |
| 停止规则差 | 跑飞或截断 |

### 本课

\`\`\`bash
python chapters/01-inference/ep11_generate.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep11_generate.py
\`\`\`

## 下一章

**HF 对齐**（\`/cn/hf-align/\`）：证明手写栈对齐 HF。

`,
  },
{
    id: 'hf-align',
    ep: '21',
    title: 'HF logits 对齐',
    summary: '短 prompt 上对照 HF 的 logits。',
    script: 'chapters/01-inference/ep21_hf_align.py',
    partId: 'trunk',
    estimatedMinutes: 20,
    markdown: `## 要点

**HF 对齐**用同一条短 prompt 分别过 arche 和 Hugging Face Llama 3.2，再比 logits——最大绝对差和 argmax 是否一致。这是第 1 部分的收官证明：键映射、RMSNorm、RoPE、GQA、SwiGLU、整网布局不是「形状对、公式错」。固定 dtype，两边加载，编码一条 prompt，前向出报告；无权重或未登录时干净跳过。

### 脚本输出什么

[\`compare_logits_to_hf\`](https://github.com/chaxus/arche/blob/main/arche/align_hf.py)：

\`\`\`python
hf_logits = hf(ids).logits
arche_logits, _ = arche(ids)
max_abs = (arche_logits - hf_logits).abs().max()
argmax_match = torch.equal(arche_logits.argmax(-1), hf_logits.argmax(-1))
\`\`\`

\`run_align_or_explain\` 在 HF 权重不可达时返回 \`None\`——**跳过 ≠ 课逻辑坏了**。

### 数字对不上时

| 失败形态 | 常见原因 |
| --- | --- |
| \`max_abs\` 很大 | 映射、RoPE theta、norm 或头布局错 |
| Argmax 不一致 | 同上——外加 dtype / 设备不一致 |
| 跳过 | 未登录 / 门禁 / 离线——修环境，不是公式 |

### 怎么跑

| 步骤 | 做什么 |
| --- | --- |
| 1 | 需要则登录；模型 id 与加载章相同 |
| 2 | 实验用 float32 CPU 比较更稳 |
| 3 | 短 prompt（如“The cat sat”） |
| 4 | 在容差内断言，或打印跳过原因 |

### 自己核对

| 必须成立 | 有权重：argmax 一致；\`max_abs\` 低于实验容差 |
| 必须成立 | 无权重：显式跳过，不当假通过 |
| 尽量做到 | 更长 prompt / 更多位置留给以后 CI |

### 失败或通过后

| 杠杆 | 影响 |
| --- | --- |
| 失败 → 回头查 | 映射 / RoPE / norm，先别「优化」 |
| 通过 | 可进对齐（SFT/DPO）与服务 |
| 引擎 CI | 同类门禁卡 vLLM 级数回归 |

### 本课

\`\`\`bash
huggingface-cli login
python chapters/01-inference/ep21_hf_align.py
\`\`\`

第 1 部分至此结束。第 2 部分转向底座猜词能力（SFT/DPO）。

## 动手

\`\`\`bash
huggingface-cli login
python chapters/01-inference/ep21_hf_align.py
\`\`\`

## 翻车

无权重/未登录 → 跳过表示「下不下来」，不是「数学错了」。

## 下一章

**SFT · DPO**（\`/cn/sft-dpo/\`）：在会猜词之后做对齐。

`,
  },
{
    id: 'kv-cache',
    ep: '12',
    title: 'KV 缓存',
    summary: 'Prompt 算一次；解码只追加新的 K/V。',
    script: 'chapters/01-inference/ep12_kv_cache.py',
    partId: 'infer',
    estimatedMinutes: 15,
    demo: 'kv',
    markdown: `## 要点

**KV cache** 在 prefill 之后保留每层的 K/V，解码时 **追加** 一步，而不是每个新 token 都把整段历史重算一遍。没有 cache 的正确生成环在每一步上对 growing 历史做注意力——实验长度还行，产品长度会拖死。生产解码器都会缓存 KV；GQA、MLA、paging 是在此之上再缩小存量。

### 结构

[\`KVCache\`](https://github.com/chaxus/arche/blob/main/arche/cache.py)：

\`\`\`python
@dataclass
class KVCache:
    k: torch.Tensor  # (batch, kv_heads, seq, head_dim)
    v: torch.Tensor

    def append(self, k, v):
        return KVCache(k=torch.cat([self.k, k], dim=-2), v=torch.cat([self.v, v], dim=-2))
\`\`\`

注意力（[\`CausalSelfAttention\`](https://github.com/chaxus/arche/blob/main/arche/attention.py)）对新 Q/K 做 RoPE，并入 cache，再对**完整**缓存 K/V 做 SDPA。

### 成本长什么样

| 模式 | 每个新 token 的活 |
| --- | --- |
| 无 cache | 整段过去 id 重跑嵌入 + 全栈 |
| 有 cache | 只算新位置 Q/K/V + 对 cache 做注意力 |
| 显存 | 随 \`层数 × n_kv × seq × dim\` 涨 |

GQA 已砍 \`n_kv\`；paging（后章）解决多用户碎片。

### 解码怎么接

| 步骤 | 做什么 |
| --- | --- |
| 1 | 每层一个 cache 槽 |
| 2 | Prefill：\`cache=None\`，写入整段 prompt K/V |
| 3 | Decode：传入 cache + \`start_pos\`，追加一步 |
| 4 | 绝不串层混用 cache |

### 自己核对

| 必须成立 | 玩具上与全量重算数值一致 |
| 必须成立 | 不串层；只在 seq 维增长 |
| 尽量做到 | 目标上下文 × batch 装得下 |

### 省显存的杠杆

| 杠杆 | 影响 |
| --- | --- |
| GQA / MLA / KV 量化 | 更小 cache |
| Paging | 多用户打包 |
| 无 cache | 只适合玩具长度 |

### 本课

\`\`\`bash
python chapters/01-inference/ep12_kv_cache.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep12_kv_cache.py
\`\`\`

## 下一章

**RoPE 缩放**（\`/cn/rope-scaling/\`）。

`,
  },
{
    id: 'rope-scaling',
    ep: '13',
    title: 'RoPE 缩放',
    summary: '拉长波长，让更长的 prompt 仍好用。',
    script: 'chapters/01-inference/ep13_rope_scaling.py',
    partId: 'infer',
    estimatedMinutes: 15,
    markdown: `## 要点

**RoPE 缩放**调整旋转频率（Llama 3 风格波长平滑），让超出原训练窗的位置仍可用。短上下文预训练再加上天真拉长下标，旋转会缠坏，远端质量塌。长上下文产品需要 **菜谱扩展**，不是「把 max_seq 改大就行」。对齐 checkpoint 的 \`theta\` 和 scale 因子，可选长数据继续训，短、长上下文都要评。

### 代码钩子

[\`llama3_inv_freq\`](https://github.com/chaxus/arche/blob/main/arche/rope.py) / \`build_rope_cache(..., scale_factor=..., low_freq_factor=..., high_freq_factor=..., original_max_position=...)\`。

\`scale_factor == 1.0\` 时是普通 RoPE；否则按 HF Llama-3 方式缩放/平滑波段——**与宣称 128k 级配置同一套数学**。

### 变长不是免费的

| 错觉 | 现实 |
| --- | --- |
| 只拉长下标 | 高频带会乱 |
| 更大窗口免费 | KV 显存随长度涨 |
| 缩放 = 长程知识 | 硬长程任务仍要数据 / 续训 |

### 套上菜谱

| 步骤 | 做什么 |
| --- | --- |
| 1 | 从 ckpt config 读官方 rope scaling 字段 |
| 2 | 用这些因子建 cos/sin |
| 3 | 保留短上下文健全性检查 |
| 4 | 宣称 128k 前做 long-bench / needle |

### 自己核对

| 必须成立 | 因子与 checkpoint 一致 |
| 尽量做到 | 近处仍稳；远处可用 |
| 尽量做到 | long-bench 达到产品条 |

### 对整模的影响

| 杠杆 | 影响 |
| --- | --- |
| 缩放设错 | 长（甚至短）都坏 |
| YaRN / NTK / … | 其他开源菜谱——别套在 Llama 权重下混用 |
| 更长窗口 | 永远要付 KV 账 |

### 本课

\`\`\`bash
python chapters/01-inference/ep13_rope_scaling.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep13_rope_scaling.py
\`\`\`

## 下一章

**设备 · INT8 · 对话**（\`/cn/device-quant-chat/\`）。

`,
  },
{
    id: 'moe',
    ep: '14',
    title: 'MoE',
    summary: '很多专家；每个 token 只跑 top-k。',
    script: 'chapters/01-inference/ep14_moe.py',
    partId: 'frontier',
    estimatedMinutes: 15,
    markdown: `## 要点

**混合专家（MoE）**用多个 expert 加 router 替换稠密 SwiGLU；每个 token 只跑 **top-k**。参数可以很大，每 token 算力仍接近稠密。DeepSeek-V3 开源故事大体是 MoE 管容量、MLA 管 KV；Mixtral 是另一条开源 MoE。本课先走稠密 Llama 3.2，是为了你会读 FFN 再看稀疏地图。

选定 \`E\` 与 \`top_k\`，接好 experts 和 gate，认真训练时加负载均衡，并想好 expert 在检查点里怎么落盘。

### 前向

[\`MoESwiGLU\`](https://github.com/chaxus/arche/blob/main/arche/moe.py)：

\`\`\`python
logits = self.gate(x)
probs = F.softmax(logits, dim=-1)
top_probs, top_idx = probs.topk(self.top_k, dim=-1)
# 对选中的 SwiGLU expert 加权求和
\`\`\`

解码器脊柱不变；只换 MLP 槽位。

### 稠密 vs 稀疏

| | 稠密 SwiGLU | MoE |
| --- | --- | --- |
| 参数 | 一个 FFN | \`E\` × FFN |
| 每 token FLOPs | 完整 FFN | ≈ \`top_k\` 个 expert |
| 失败模式 | — | 无均衡时 expert 坍塌 |

### 从零

| 步骤 | 做什么 |
| --- | --- |
| 1 | 保留注意力 / norm；MLP → MoE |
| 2 | 选 \`E\`、\`top_k\`（如 Mixtral 类 top-2） |
| 3 | 认真训练时加负载均衡损失 |
| 4 | 规划 expert 并行 / 分片加载 |

### 自己核对

- 路由合法；合并权重合理。
- expert 负载大致均衡；质量/容量折中说得通。
- checkpoint 映射覆盖全部 expert。

### 杠杆

| 杠杆 | 影响 |
| --- | --- |
| 更大 \`E\` / \`k\` | 容量 vs 算力 |
| 均衡损失 | 对抗坍塌 |
| Expert 并行 | 多卡工程成本 |

### 业界地图

| 线路 | 角色 |
| --- | --- |
| **DeepSeek-V3** | 大 MoE + MLA（下一章） |
| **Mixtral** | Top-2 SwiGLU experts |
| **Llama 3.2 ~1B（本课）** | 先稠密 |

### 本课

\`\`\`bash
python chapters/01-inference/ep14_moe.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep14_moe.py
\`\`\`

## 下一章

**MLA**（\`/cn/mla/\`）：按 DeepSeek 方式压缩 KV。

`,
  },
{
    id: 'mla',
    ep: '15',
    title: 'MLA',
    summary: '缓存一小段 latent，而不是完整 K/V。',
    script: 'chapters/01-inference/ep15_mla.py',
    partId: 'frontier',
    estimatedMinutes: 18,
    markdown: `## 要点

**多头潜注意力（MLA）**把 KV 压成低秩**潜变量**，外加一小段 RoPE 流，而不是缓存完整每头 K/V。GQA 之后长上下文 cache 仍可能爆；DeepSeek-V2/V3 在这里推 MLA，Llama/Qwen 稠密主线仍是 GQA。和 MoE 合读：一个管容量，一个管 KV。

本章是**形状入门**，不是 bit 级 DeepSeek 复刻。选潜变量秩，投影，缓存 latent + RoPE key，注意力时再展开。

### Cache 形状

[\`MLACache\` / \`MultiHeadLatentAttention\`](https://github.com/chaxus/arche/blob/main/arche/mla.py)：

\`\`\`python
@dataclass
class MLACache:
    kv_latent: torch.Tensor  # (batch, seq, kv_lora_rank)
    k_rope: torch.Tensor     # (batch, seq, rope_dim)
\`\`\`

当 rank ≪ heads×dim 时，远小于 \`(batch, kv_heads, seq, head_dim)\` 全量 KV。

### 相对 GQA

| | GQA（Llama 路） | MLA（DeepSeek 路） |
| --- | --- | --- |
| 存什么 | 共享 KV 头 | Latent + 小 RoPE |
| 目标 | 砍头数 | 再砍秩 |
| 替换成本 | 都是结构级 |

### 从零

| 步骤 | 做什么 |
| --- | --- |
| 1 | 选 \`kv_lora_rank\`，可选 \`q_lora_rank\` |
| 2 | RoPE 维与内容 latent 解耦 |
| 3 | 解码步间缓存 latent |
| 4 | 在同等质量条下对比相对 GQA 的显存 |

### 自己核对

- 形状一致；cache 沿 seq 追加。
- cache 更小；质量接近你产品条下的全量 KV。
- 别把 MLA 套在 Llama GQA 权重下。

### 杠杆

| 杠杆 | 影响 |
| --- | --- |
| 更小 latent | 省显存 / 冒质量风险 |
| + paging | 与 GQA 栈同一类服务技巧 |
| 套错权重 | 静默错注意力 |

### 业界地图

| 线路 | 注意力 / KV |
| --- | --- |
| **DeepSeek-V2 / V3** | MLA（+ MoE 躯干） |
| **Llama 3 / Qwen 稠密** | GQA 主线 |

### 本课

\`\`\`bash
python chapters/01-inference/ep15_mla.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep15_mla.py
\`\`\`

## 下一章

**前沿检查点**（\`/cn/frontier-ckpt/\`）。

`,
  },
{
    id: 'device-quant-chat',
    ep: '16',
    title: '设备 · INT8 · 对话模板',
    summary: '选设备、压权重、排对话格式。',
    script: 'chapters/01-inference/ep16_device_quant_chat.py',
    partId: 'infer',
    estimatedMinutes: 15,
    demo: 'chat',
    markdown: `## 要点

本章是上线胶水：**设备**放置、教学用 **INT8** 缩小，以及把角色变成 token id 的 **chat 模板**。稠密栈写对了，若跑不起来、塞不进显存、或对话格式错，用户照样失败——这些不是新层，是最后一公里。探测设备、可选量化菜谱、套 **本模型自己的** 模板，再接入 generate 和 KV。

### 仓库里的零件

| 零件 | 角色 |
| --- | --- |
| 设备回退 | 演示用 CPU/CUDA/MPS |
| INT8 玩具 | 教学缩小——不是生产 GPTQ/AWQ/FP8 |
| Chat 模板 | [\`apply_chat_template\` / \`encode_chat\`](https://github.com/chaxus/arche/blob/main/arche/chat.py) |

模板错 ⇒ 权重再完美也会「无视」system/user 结构。

### 产品上的压力

| 压力 | 应对 |
| --- | --- |
| 没 GPU | CPU 通路要能跑（实验慢可接受） |
| 显存紧 | 量化 / 更小 dtype |
| 多轮体验 | 官方 chat 模板 + specials |
| 多后端 | 工程成本，不是新数学 |

### 跑通演示

| 步骤 | 做什么 |
| --- | --- |
| 1 | 探测可用设备 |
| 2 | 以可跑 dtype 加载权重 |
| 3 | 用**配对**模板格式化消息 |
| 4 | 照常带 KV 生成 |

### 自己核对

| 必须成立 | 回退能跑；模板对齐分词器/模型 |
| 尽量做到 | 量化质量达到演示条 |
| 尽量做到 | 角色在 prompt 字符串/ids 里清晰 |

### 走出玩具路径

| 杠杆 | 影响 |
| --- | --- |
| 更狠的量化 | 更小/更快/更险 |
| 错模板 | 对话垃圾 |
| 生产量化 | 引擎地盘（vLLM/TGI/llama.cpp） |

### 本课

\`\`\`bash
python chapters/01-inference/ep16_device_quant_chat.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep16_device_quant_chat.py
\`\`\`

## 下一章

**连续批处理**（\`/cn/continuous-batching/\`）。

`,
  },
{
    id: 'continuous-batching',
    ep: '17',
    title: '连续批处理',
    summary: '多个短任务共享一个步进循环。',
    script: 'chapters/01-inference/ep17_continuous_batching.py',
    partId: 'infer',
    estimatedMinutes: 15,
    demo: 'batch',
    markdown: `## 要点

**连续批处理**是服务端 **调度** 形状：多用户共享解码 step，完成的退役、新请求中途准入。单用户 generate 在短序列早结束后会空转 GPU。vLLM、TGI、SGLang 等引擎只对 **活跃** 请求一起迈步，把设备喂饱。活跃集 → pad → 采样 → EOS/长度退役 → 重复——教学调度器不是完整 paged-attention 引擎。

### 调度环

[\`generate_continuous\`](https://github.com/chaxus/arche/blob/main/arche/batching.py)：

\`\`\`python
while any(not item.done for item in live):
    active = [item for item in live if not item.done]
    # pad 活跃行 → model(batch) → 逐行采样 → 退役完成者
\`\`\`

每个请求自带 temperature / top-k / 最大长度。不改权重——纯调度。

### 吞吐对比

| 单环 | 连续批 |
| --- | --- |
| 一人独占 step | 多人共享 step |
| 短请求结束后空转 | 退役 + 准入保持 GPU 满 |
| 简单 | 生产要小心 KV 布局 |

### 搭玩具调度器

| 步骤 | 做什么 |
| --- | --- |
| 1 | 表示每个任务（\`DecodeRequest\`） |
| 2 | 每步只对**活跃**行组 tensor |
| 3 | EOS / 长度时退役 |
| 4 | 随后用 paged KV 让显存匹配调度 |

### 自己核对

| 必须成立 | 完成的会停；行间不串话 |
| 尽量做到 | 长短混合流量下 tokens/s 更高 |
| 尽量做到 | 负载下尾延迟更稳 |

### 服务天花板

| 杠杆 | 影响 |
| --- | --- |
| 更好调度 | 同权重更高吞吐 |
| 耦合 KV 布局 | 生产要 paging / block |
| 忽略批处理 | GPU 白白闲着 |

### 本课

\`\`\`bash
python chapters/01-inference/ep17_continuous_batching.py
\`\`\`

## 动手

\`\`\`bash
python chapters/01-inference/ep17_continuous_batching.py
\`\`\`

## 下一章

**Paged KV · CUDA Graph**（\`/cn/paged-cuda-graph/\`）。

`,
  },
{
    id: 'sft-dpo',
    ep: '19',
    title: 'SFT · DPO',
    summary: 'SFT 掩掉提示；DPO 跑一步偏好。',
    script: 'chapters/02-training/ep19_sft_dpo.py',
    partId: 'train',
    estimatedMinutes: 18,
    demo: 'train',
    markdown: `## 要点

**预训练之后的对齐**：SFT 教模型「像示范那样答」；DPO（以及 RLHF 一族）在 **选中 vs 拒绝** 偏好上推一把，本章不做完整 RL。Next-token 预训练给你会猜词的底座——它不会自动听话或贴合产品口味。对齐是转向已有网络，不是从零发明猜词能力。路径：指令数据 → 从底座 ckpt 做 mask-prompt SFT → 偏好对 → DPO → 回归评测。

### SFT 损失

[\`sft_loss\`](https://github.com/chaxus/arche/blob/main/arche/train/sft.py)：与预训练同样错位，但 **只对回复 token** 算 CE：

\`\`\`python
mask[i, start:] = True  # start ≈ prompt_len - 1
return losses[mask].mean()
\`\`\`

Prompt 是上下文，不是监督目标——否则模型在「学着改写用户」。

### DPO 草图

[\`dpo_loss\`](https://github.com/chaxus/arche/blob/main/arche/train/dpo.py)：策略 vs 冻结的 **reference**；相对 ref 拉高 chosen、压低 rejected（β 缩放）。

| 阶段 | 数据 | 目标 |
| --- | --- | --- |
| **SFT** | prompt → 好回复 | 回复段 CE |
| **DPO** | prompt + chosen/rejected | 相对 ref 的 logprob 边际 |
| **RLHF**（仅地图） | 奖励模型 + PPO 类 | 本章不实现 |

### 顺序与风险

| 选择 | 意义 |
| --- | --- |
| 放在预训练后 | 需要会猜词的底座 |
| Mask prompt | 别把 loss 烧在用户文本上 |
| DPO 里冻结 ref | 锚定，防策略无界漂 |
| 数据 > 盲目加步 | 烂示范教出烂习惯 |

过度对齐会钝化底座；常与新 special / chat 模板一起上。

### 跑一步玩具训练

| 步骤 | 做什么 |
| --- | --- |
| 1 | 从 base（或 instruct）checkpoint 出发 |
| 2 | 造 prompt/response ids + \`prompt_lens\` |
| 3 | 玩具 \`train_sft_step\` / \`train_dpo_step\` |
| 4 | 上线前评 following + 回归 |

### 自己核对

| 必须成立 | mask/形状正确；DPO 中 ref 冻结 |
| 尽量做到 | 更听话 / 更安全；能力损失可控 |
| 尽量做到 | 模板与分词器仍配对 |

### 本课

\`\`\`bash
python chapters/02-training/ep19_sft_dpo.py
\`\`\`

## 动手

\`\`\`bash
python chapters/02-training/ep19_sft_dpo.py
\`\`\`

## 下一章

**实战：TXT 切分与分类小模型**（\`/cn/case-txt-toc/\`）：把学到的训练方法落到一个真实的非标文本工程问题上。

`,
  },
{
    id: 'case-txt-toc',
    ep: '19b',
    title: '实战：TXT 切分小模型',
    summary: '什么时候该自己训模型？从分词、嵌入、预训练选型到训练、错题分析、整书后处理与 ONNX INT8 离线部署的完整闭环。',
    script: 'chapters/02-training/ep19b_txt_toc_classifier.py',
    partId: 'train',
    estimatedMinutes: 30,
    markdown: `## 要点

学完预训练和 SFT 后，读者最容易冒出两个问题：**除了续写文本和聊天，模型训练到底能解决什么实际工程问题？** 以及 **前面学的分词、嵌入、预训练、Transformer，落到一个具体业务小模型里到底是怎么串起来的？**

本章用一个极真实的场景——**把几万本跨语言、无固定格式的纯 TXT 书籍切分成带 \`startIndex / endIndex\` 的独立文章 JSON 并自动分类**——不跳步走完从「判断是否要训模型」到「分词嵌入 → 造数据 → 训练循环 → 错题分析 → 整书后处理 → 导出 ONNX INT8 离线部署」的完整 6 步闭环。

### 一、先做工程判断：以后遇到哪些问题该走「模型训练」？

工程上永远遵循**四层决策阶梯**，能用低成本解决的绝不盲目炼丹：

| 阶梯 | 适用场景 | 典型例子 | 要不要自己训模型？ |
| --- | --- | --- | --- |
| **1. 确定性规则** | 规律有限、100% 明确 | 解析 JSON/CSV、算税率、标准日志 | **不要**，写代码最快最稳 |
| **2. 云端 API + Prompt** | 体量小（几十~几千条）、需求常变、开放创作 | 写周报、临时总结 50 篇论文 | **不要**，写 Prompt 立刻上线 |
| **3. 传统树模型（LightGBM）** | 结构化表格（数字/类别列） | 房价/销量预测、金融风控、流失预警 | **训树模型**，比深度学习更快更准 |
| **4. 微调专用小模型** | **同时满足下面 ≥ 2 条时，果断自己训** | 杂乱 TXT 切分与分类、审核、意图路由、OCR 纠错 | **最适合自己训** |

果断走第 4 层的四个信号：**① 模糊语义、规则写不完**（纯 TXT 里标题和正文无格式标记）；**② 体量大、要求快和省钱**（几万本书 5GB 文本约 15–20 亿 tokens，调云端 API 烧不起）；**③ 输入输出边界清晰、可量化对错**（分类/边界判断/JSON）；**④ 隐私与离线端侧运行**。

### 二、逐模块打通：分词、嵌入、预训练都去哪了？

把前面章节学过的 **Llama 3.2 1B** 和我们的 **TXT 标题切分模型** 逐块对照，每个积木都能严丝合缝对上号：

| 前面学过的积木 | 大语言模型（Llama 3.2 1B） | 我们的极速小模型（\`161 KB\`） | 工业界满血版（\`20–40 MB\`） |
| --- | --- | --- | --- |
| **02 分词（Tokenizer）** | Byte BPE（12.8 万词表） | **字符 1-gram / 2-gram 哈希分词**：切单字与双字词映射成整数 ID | 复用开源多语言 BPE / WordPiece 分词器 |
| **03 嵌入（Embedding）** | \`nn.Embedding(128256, 2048)\` | **\`nn.Embedding(2048, 32)\` 查表平均**，再拼上排版特征 | 复用预训练好的 \`nn.Embedding(vocab, 384)\` |
| **18 预训练（Pretraining）** | 读万亿词猜下一个词，学出语言常识 | **跳过预训练（从零监督训练）**：靠几百本书标签学排版节奏 + 常见标题词 | **复用开源预训练底座做微调**：别人花几百万做完预训练，我们只微调几分钟 |
| **04–07 Transformer 主干** | 16 层 **单向（Causal）Decoder**（逐字生成） | 2 层 **双向（Bidirectional）Encoder**（同时看前后 64 行，一次全打分） | 6 层双向 Encoder（如 \`MiniLM\` / \`bge-small\`） |
| **输出头与损失** | \`Linear(2048, 128256)\` 猜下一词 CE | **\`Linear(48, 2)\` 二分类头** + 加权 CE（只猜「是不是标题」） | \`Linear(384, 2)\` 分类头 + Fine-tuning |

**什么时候可以跳过预训练，什么时候必须用预训练底座？**
- 绝大多数书籍的标题都有**上下文节奏与排版反差**（前后空行、行长骤降、常见标题字词），因此 161 KB 从零监督训练 1 分钟就能做到 \`F1 = 0.935\`；
- 但当遇到**完全无空行、长度和正文一致、纯靠读懂古文/英文含义才能分辨**的极端样本（例如医书里 \`养心说\` 是篇名，而 \`硝石 矾石\` 是药方配料），从零训的小模型不认识这两个词的语义差别——这时就需要加载**预训练底座**（它的 \`Embedding\` 与 \`Transformer\` 权重里已经存了人类语言常识），接一个分类头微调几分钟，把 F1 推向 \`0.97+\`。

### 三、完整端到端 6 步流程（零黑盒拆解）

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="End-to-end TXT heading segmentation and ONNX deployment pipeline">
  <defs>
    <marker id="toc-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="128" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="72" y="47" font-weight="600">1. 解码与偏移</text>
    <text x="72" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">探编码 · 记 start/end</text>
    <path d="M136 54h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#toc-arr)" />
    <rect x="164" y="18" width="166" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="247" y="47" font-weight="600">2. 分词 + 嵌入 + 排版</text>
    <text x="247" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">n-gram 查表 · 隐性特征</text>
    <path d="M330 54h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#toc-arr)" />
    <rect x="358" y="18" width="174" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="445" y="47" font-weight="600">3–5. 双向 Encoder 迭代</text>
    <text x="445" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">64 行滑窗 · 错题分析</text>
    <path d="M532 54h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#toc-arr)" />
    <rect x="560" y="18" width="172" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="646" y="47" font-weight="600">6. 后处理 + ONNX INT8</text>
    <text x="646" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">整书平滑 → 文章 JSON</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">模型只做模糊语义打分，确定性代码负责精确字符下标与 0 字节丢失切分</text>
  </g>
</svg>
</figure>

#### 步骤 1：文本解码与精确偏移追踪（为什么不能靠模型吐下标？）
神经网络不擅长数字符下标（很容易差几位）。正确分工是：**确定性代码先按 \`UTF-8 / UTF-16 / GB18030\` 自动解码，逐行扫一遍把每行的 \`(line_no, text, start, end)\` 存成数组**；模型只需要给每个 \`line_no\` 打分「是不是标题」，最后由代码首尾相接拼出精确区间。

#### 步骤 2：分词（Tokenizer）→ 嵌入（Embedding）→ 拼接排版特征
以一行古籍标题 \`"卷二 远行"\` 为例，看看它如何变成模型能算的数字向量：
1. **字符 n-gram 哈希分词**：把 \`"卷二 远行"\` 拆成单字与双字词 \`['卷', '二', ' ', '远', '行', '卷二', '二 ', ' 远', '远行']\`，对每个片段做哈希取模映射成 \`1..2047\` 的整数 ID（\`0\` 留给补齐 padding），补齐到固定长度 16——无需维护庞大词典，天然兼容简体、繁体、英文和数字。
2. **嵌入查表与平均池化**：把这 16 个 ID 送进 \`nn.Embedding(2048, 32)\` 查出 16 个 32 维向量，对非 \`0\` 位置求平均，得到这一行的 **32 维文本语义向量**（小样本训练时需用小方差初始化如 \`std=0.05\`，防止未见过字符的随机向量淹没排版特征）。
3. **拼接隐性排版特征**：纯 TXT 虽然没有 \`<h1>\` 标签，但仍有极强隐性信号——行长、与前后 3 行平均长度的比值、前后空行数、是否句末标点结尾、是否引号开头、全大写比例、以及**上一行是否以句末标点干净结束**（专杀古籍 40 字硬换行留下的短尾残片）。把这 10–18 个数字和 32 维文本向量拼在一起，就是这一行的完整输入向量。

#### 步骤 3：造训练数据与防泄漏切分（决定 70% 成败）
1. **免费弱监督**：剥掉书库里已有的 \`<篇名>\` 或标准 \`第X章 / Chapter\` 标签，立得大量带真实上下文的正样本；
2. **强模型蒸馏难样本**：只抽 100–200 本无编号散文/古籍，把候选短行交给强模型标一次，把大模型的语感「蒸馏」进小模型训练集；
3. **必须造难负样本（Hard Negatives）**：故意塞入人物短对话（\`"真的吗？"\`）、四行五言绝句、书前总目录页、网页抓取噪声（\`上一页 目录页 下一页\`），逼模型真正看上下文而不是偷懒「见短行就猜标题」；
4. **按「书」切分 Train / Val + 稀有类加权**：80% 的书做训练、20% 的书做验证，**绝不能同一本书拆进训练集和测试集**；因为一本书里标题不到 5%，必须在 \`CrossEntropyLoss(weight=[1.0, 4.0])\` 里给正类加权，否则模型全猜 0 也能拿 95% 准确率但毫无用处。

#### 步骤 4：双向 Transformer 主干与训练循环
- **为什么用双向 Encoder 而非单向 Decoder？** 判断第 \`i\` 行是不是标题，既要看上文有没有收尾，也要看下文有没有开启新段落。把连续 64 行打包成形状 \`(Batch, 64, d_model)\` 的张量喂给双向 \`TransformerEncoder\`，一次前向就能同时给 64 行全部打分，速度比逐字生成的 Decoder 快 50–100 倍。
- **位置信息的实战取舍**：在只有几本书的玩具脚本里，学绝对位置 \`pos_emb\` 容易背住行号，应改用平移不变的局部卷积 \`nn.Conv1d(kernel_size=3, padding=1)\`；在几百本书的真实语料上，用 \`pos_emb\` 配合推理时的 **50% 重叠滑动窗口（stride=32）** 平均概率，既能看清紧邻行关系，又消除了窗口边缘（第 0 行和第 63 行）的盲区。
- **训练循环**：与前面章节完全一致——前向算 logits → 算加权交叉熵 loss → \`loss.backward()\` → \`AdamW.step()\`。

#### 步骤 5：评估、错题分析（Error Analysis）与三轮真实迭代

不看笼统的 Accuracy，只盯三个指标：**Precision**（切出来的标题里有多少是真的）、**Recall**（真标题里找全了多少）、**F1**（两者的调和平均）。在包含 2.3 万本、5.16 GB 的多语言真实书库上，Apple Silicon MPS 训练 15–70 秒、导出 ONNX INT8 纯 CPU 推理的三轮实测结果如下：

| 迭代轮次 | 改动内容 | ONNX INT8 体积 | 纯 CPU 吞吐 | 未见过书 Precision / Recall / F1 |
| --- | --- | --- | --- | --- |
| **v1 标题切分** | 48 本训练 / 12 本验证（188 万字） | **157.1 KB** | 403 万字/秒 | \`P=0.805\` / \`R=0.825\` / **\`F1=0.815\`** |
| **v2 + 扩样本 + 整书平滑** | 192 本训练 / 48 本验证（536 万字） | **157.2 KB** | 353 万字/秒 | \`P=0.843\` / \`R=0.905\` / **\`F1=0.873\`** |
| **v3 + 位置编码 + 硬换行特征 + 重叠窗口** | 192 本 / 48 本（同上） | **161.4 KB** | 292 万字/秒（1.84s） | \`P=0.920\` / \`R=0.950\` / **\`F1=0.935\`**（\`th=0.80\`） |
| **六类书籍分类器** | 288 篇 / 72 篇（FastText 哈希嵌入） | **133.6 KB** | \`< 1 ms/本\` | 未见过准确率 **87.5%**（双模型合计仅 **295 KB**） |

三轮只多了 **4.2 KB**，F1 却暴涨 **+12 个百分点（0.815 → 0.935）**，靠的全是打印真实 FP/FN 错题：
1. **v1 → v2（+5.8% F1）**：消除小说里单独一行 5 字信件落款的假阳性（加**整书风格一致性平滑**），并补齐单篇全大写英文短篇（如 \`THE STAR\`）样本。
2. **v2 → v3（+6.2% F1，FP 与 FN 双双腰斩）**：补上 64 行 **位置编码 \`pos_emb\`**、补上 **4 项硬换行与元数据特征**（清掉古籍 40 字硬换行尾字残片如 \`"复大"\`、\`"涩反"\`），推理改为 **50% 重叠滑动窗口**。

#### 步骤 6：整书后处理、输出 JSON 与 ONNX INT8 离线部署

拿到每行概率后，还要走完最后三步才算真正「好用」：
1. **整书级后处理**：
   - **滤掉书前密集假目录**：如果连续多个预测标题之间相隔不到 60 字，说明是书前「总目录页」而非正文多章，直接合并进卷首；
   - **整书风格一致性平滑**：若全书高置信度（\`p ≥ 0.85\`）标题里超过 65% 属于编号体（如 \`第X回\`），则自动把离群无编号短行（如信件落款）的阈值拉高到 \`0.99\`；
   - **首尾拼接精确 JSON**：第 \`i\` 篇的 \`endIndex\` 严格等于第 \`i+1\` 篇的 \`startIndex\`，第一篇前有前言则收进 \`Preamble\`，保证 **0 字节丢失**（40MB 超大古籍额外记 UTF-8 \`byteStart / byteEnd\` 方便 \`seek\` 秒读）：

\`\`\`json
{
  "file": "book.txt",
  "encoding": "gb18030",
  "category": "现代文学",
  "totalChars": 541306,
  "articles": [
    { "index": 0, "title": "Preamble", "startIndex": 0, "contentStart": 0, "endIndex": 5284, "charCount": 5284 },
    { "index": 1, "title": "第一回 古道腾驹惊白发 危峦击剑识青翎", "startIndex": 5284, "contentStart": 5305, "endIndex": 31173, "charCount": 25868 }
  ]
}
\`\`\`

2. **导出 ONNX + INT8 动态量化（甩掉 2GB PyTorch 依赖）**：训练只在开发环境用 PyTorch，上线时导出单个 \`.onnx\` 文件并做 INT8 量化，体积再缩 3 倍，Python / Node.js / Rust / 客户端直接用轻量 \`onnxruntime\` 纯 CPU 毫秒级调用：

\`\`\`python
import torch, onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

# 1. 导出 FP32 ONNX（固定 64 行窗口输入）
torch.onnx.export(
    model.eval().cpu(),
    (torch.zeros(1, 64, 18), torch.zeros(1, 64, 16, dtype=torch.long)),
    "toc_v3.fp32.onnx",
    input_names=["layout", "char_ids"],
    output_names=["logits"],
    opset_version=17,
)
# 2. INT8 动态量化：441 KB -> 161 KB，CPU 提速 2-3x
quantize_dynamic("toc_v3.fp32.onnx", "toc_v3.int8.onnx", weight_type=QuantType.QInt8)

# 3. 生产推理（无需安装 PyTorch！）
sess = ort.InferenceSession("toc_v3.int8.onnx", providers=["CPUExecutionProvider"])
logits = sess.run(None, {"layout": layout_np, "char_ids": char_ids_np})[0]
\`\`\`

右侧配套脚本 \`ep19b_txt_toc_classifier.py\`（约 300 行、\`29,314\` 参数）完整包含了 **字符 n-gram 分词 → \`nn.Embedding\` 查表 → 排版特征拼接 → 局部卷积 + 双向 Transformer → 加权训练 → 整书平滑 → JSON 输出** 的全部代码。

## 动手

直接跑内置多风格无规则测试集，亲眼看分词、嵌入、训练收敛、未见过测试书 \`F1 = 1.00\` 与最终 JSON 输出：

\`\`\`bash
python chapters/02-training/ep19b_txt_toc_classifier.py
\`\`\`

也可以直接传入你本机任意一个 \`.txt\` 书籍文件试跑切分（自动识别 UTF-8 / UTF-16 / GB18030）：

\`\`\`bash
python chapters/02-training/ep19b_txt_toc_classifier.py --file path/to/your_book.txt
\`\`\`

## 下一章

**KV cache**（\`/cn/kv-cache/\`）：模型训好后，进入第 3 部分看看线上推理怎么把解码速度提起来。

`,
  },
{
    id: 'frontier-ckpt',
    ep: '20',
    title: '前沿检查点',
    summary: '存取 MoE/MLA；映射 Mixtral 专家 key。',
    script: 'chapters/02-training/ep20_frontier_ckpt.py',
    partId: 'frontier',
    estimatedMinutes: 15,
    markdown: `## 要点

前沿 MoE/MLA 只有在你会说它们的 **检查点名字与形状** 时才落地——带键映射地存取，包括 Mixtral 风格的 \`w1/w2/w3\` expert 张量。结构停在纸上没用；映射烂会留下静默的随机 expert。

把开源名映射进你的模块，用 [\`save_checkpoint\` / \`load_checkpoint\`](https://github.com/chaxus/arche/blob/main/arche/checkpoint.py)，缺键要大声失败。

### 往返

教学 ckpt：写下 state + meta，装回匹配的模块图，断言对齐。Expert 键必须齐全——部分加载的 MoE 看起来能跑，直到某个 expert 是噪声。

### 命名债

| 风险 | 后果 |
| --- | --- |
| HF vs 本地名漂移 | 缺键 / 槽位错 |
| Expert 下标差一 | 一个 expert 永久死亡 |
| 滥用 strict=False | 藏映射 bug |

### 从零

| 步骤 | 做什么 |
| --- | --- |
| 1 | 列出开源 hub 键模式（Mixtral / DeepSeek 文档） |
| 2 | 显式映射进你的模块 |
| 3 | 先在微型合成 ckpt 上往返 |
| 4 | 再碰数 GB 下载 |

### 自己核对

- 往返 \`allclose\`；expert 不缺。
- 意外键失败或被显式忽略。
- 钩子能接真 hub。

### 杠杆

| 杠杆 | 影响 |
| --- | --- |
| 命名一致 | 少转换债 |
| 烂映射 | 静默质量窟窿 |
| 转换器成标配 | 与稠密 HF 映射同一故事 |

### 本课

\`\`\`bash
python chapters/02-training/ep20_frontier_ckpt.py
\`\`\`

## 动手

\`\`\`bash
python chapters/02-training/ep20_frontier_ckpt.py
\`\`\`

## 下一章

**分片 MoE / MLA**（\`/cn/sharded-frontier/\`）。

`,
  },
{
    id: 'sharded-frontier',
    ep: '22',
    title: '分片 MoE / MLA',
    summary: 'index.json + 分片 → 装回 MoE/MLA。',
    script: 'chapters/02-training/ep22_sharded_frontier.py',
    partId: 'frontier',
    estimatedMinutes: 15,
    markdown: `## 要点

开源前沿权重多半是 **\`index.json\` + 分片**，不是单文件。组不齐分片就加载不了 Llama/Qwen/DeepSeek/Mixtral 级 hub；拼接错会静默弄坏张量。

用 HF 风格 index，按键分区，写分片，加载时聚合——玩具体积，同一协议。

### API

[\`write_sharded_state\` / \`load_sharded_state\`](https://github.com/chaxus/arche/blob/main/arche/shards.py)：

\`\`\`python
write_sharded_state(directory, state_dict, shard_size=...)
state = load_sharded_state(directory)  # 经 index 重建完整 dict
\`\`\`

合成 pack/unpack 加 \`allclose\` 教协议，**不必**下几十 GB。

### 为什么要分片

| 单文件 | 分片 |
| --- | --- |
| 演示简单 | 大模型 hub 默认 |
| 一条下载流 | 可并行拉分片 |
| 峰值 RAM = 全模 | 仍要小心组装 |

### 从零

| 步骤 | 做什么 |
| --- | --- |
| 1 | 写出 张量名 → 分片文件 的 index |
| 2 | 按大小/数量策略切开 |
| 3 | 加载：读 index，只拉需要的分片 |
| 4 | 缺件时失败要清楚 |

### 自己核对

- index 与分片一致；重载对齐。
- 缺分片/缺键错误响亮。
- 分片策略在下载并行与峰值 RAM 间折中。

### 杠杆

| 杠杆 | 影响 |
| --- | --- |
| 分片策略 | 并行度与内存峰值 |
| 拼接错 | 静默坏权重 |
| safetensors + index | 业界主流组合 |

### 本课

\`\`\`bash
python chapters/02-training/ep22_sharded_frontier.py
\`\`\`

整条路径完成——可回看弱章，或带着权重重跑 HF 对齐。

## 动手

\`\`\`bash
python chapters/02-training/ep22_sharded_frontier.py
\`\`\`

## 下一章

路径完成——回看弱章，或带着权重重跑 HF 对齐。

`,
  },
{
    id: 'paged-cuda-graph',
    ep: '23',
    title: 'Paged KV · CUDA Graph',
    summary: '块表 KV 池与固定 shape 的 CUDA graph。',
    script: 'chapters/01-inference/ep23_paged_cuda_graph.py',
    partId: 'infer',
    estimatedMinutes: 18,
    markdown: `## 要点

本章讲两件服务加速：**paged KV**（block table + 共享页池）抗显存碎片，**CUDA Graph** 捕获固定形状的 decode 步以砍掉启动开销。连续批没有 paging 时长短不齐会浪费显存；每次小小 decode 的 eager 启动也很贵。合在一起指向 vLLM 级引擎——这里是教学替身，不是可替换插件。逻辑 KV → 经 block table 申请/释放页 → \`gather_kv\` 供注意力；decode 形状稳定时可选用 graph 捕获。

### Paged KV

[\`PagedKVPool\` / \`BlockTable\` / \`gather_kv\`](https://github.com/chaxus/arche/blob/main/arche/paged_kv.py)：

\`\`\`python
append_kv(pool, table, k, v)
cache = gather_kv(pool, table)
\`\`\`

物理页共享；每条序列持有一串 page id。

### CUDA Graph（可选）

[\`capture_module_step\` / \`generate_with_optional_graph\`](https://github.com/chaxus/arche/blob/main/arche/cuda_graphs.py)：有 CUDA 时捕获一步并回放。需要 **稳定形状**——引擎才在乎批策略。

### 朝引擎迈一步

| 零件 | 打中的痛 |
| --- | --- |
| Paging | 碎片 + 多用户打包 |
| Graph | 每步 CPU 启动开销 |
| 都不改权重 | 只抬高服务天花板 |

### 接上链路

| 步骤 | 做什么 |
| --- | --- |
| 1 | 先有连续批心智模型 |
| 2 | 页池 + 每序列 block table |
| 3 | 注意力前 gather（教学路径） |
| 4 | 形状冻住后可选捕获 decode |

### 自己核对

| 必须成立 | gather 对齐逻辑 cache；表不越界 |
| 尽量做到 | 更少碎片 / 启动税；更高吞吐 |
| 尽量做到 | 无 CUDA 时干净跳过 |

### 本课

\`\`\`bash
python chapters/01-inference/ep23_paged_cuda_graph.py
\`\`\`

第 3 部分结束；第 4 部分进入 MoE/MLA 前沿结构地图。

## 动手

\`\`\`bash
python chapters/01-inference/ep23_paged_cuda_graph.py
\`\`\`

## 下一章

**MoE**（\`/cn/moe/\`）：用稀疏专家换前沿容量。

`,
  },

];
