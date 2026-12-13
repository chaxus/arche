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

### 自测小题（2 分钟核对）

1. 语料 \`"ababa"\` 跑第 1 轮 BPE 合并，哪个相邻对出现次数最多？合并后序列长度从 5 变成多少？
2. Llama 3.2 1B 词表 \`V = 128,256\`、隐藏维 \`D = 2,048\`，单嵌入表占多少参数？

<details>
<summary>点击核对答案</summary>

1. \`(a, b)\` 与 \`(b, a)\` 各出现 2 次；若合并 \`X = "ab"\`，序列变成 \`X X a\`（长度从 5 缩到 3）。
2. \`128,256 × 2,048 ≈ 2.63 亿\`参数（占 1.24B 全模型的 21.3%）。

</details>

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
    summary: '为什么不能把 token ID 直接喂进网络？手算查表过程，看懂高维向量语义、权重绑定与显存账。',
    script: 'chapters/01-inference/ep03_embedding.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    demo: 'embedding',
    markdown: `## 要点

上一章分词器把文字变成了整数编号（比如 \`"猫" → 37046\`、\`"狗" → 54026\`）。**嵌入层（Embedding）** 的工作简单到令人意外：它是一张巨大的浮点数字典表，拿着每个整数编号去取对应那一行小数，把冷冰冰的 ID 变成有几何意义的**词向量**。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Embedding table lookup from token IDs to dense vectors">
  <defs>
    <marker id="emb-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="20" width="146" height="76" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="83" y="48" font-weight="600">整数编号 (B, T)</text>
    <text x="83" y="72" font-size="11" fill="var(--ran-color-text-secondary, #666)">[2, 0, 4]</text>
    <path d="M156 58h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#emb-arr)" />
    <rect x="188" y="14" width="236" height="88" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="306" y="42" font-weight="600">嵌入权重表 W (V × D)</text>
    <text x="306" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">第 0 行: [ 0.1, -0.4,  0.8]</text>
    <text x="306" y="82" font-size="11" fill="var(--ran-color-text-secondary, #666)">第 2 行: [ 0.7,  0.2, -0.1] ...</text>
    <path d="M424 58h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#emb-arr)" />
    <rect x="456" y="20" width="272" height="76" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="592" y="48" font-weight="600">输出张量 (B, T, D)</text>
    <text x="592" y="72" font-size="11" fill="var(--ran-color-text-secondary, #666)">[[0.7,0.2,-0.1], [0.1,-0.4,0.8], ...]</text>
    <text x="370" y="120" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">nn.Embedding 本质就是数组下标查表 W[ids]；不乘大矩阵，只按行号把向量挑出来</text>
  </g>
</svg>
</figure>

### 一、为什么不能把整数 ID 直接送进神经网络？

如果把 \`"狗 = 100"\`、\`"桌子 = 150"\`、\`"猫 = 200"\` 当成普通数字喂进线性层，神经网络就会把 \`200\` 当成 \`100\` 的两倍、把 \`150\` 当成狗和猫的平均值——这显然荒唐。词表编号只是**门牌号**，彼此没有大小关系。

换成查表后，每个词变成高维空间里的一支向量（Llama 3.2 1B 里每个词有 \`2,048\` 个小数）。经过下一章的预训练，**意思相近的词在空间里会自动靠拢**（猫和狗的夹角很小，离桌子很远），后续的注意力点积才能真正比较语义相关性。

### 二、极小数字手算：查表到底做了什么？

假设词表只有 \`V = 5\` 个词，每个词用 \`D = 3\` 维向量表示，嵌入表 \`W\` 就是一个 \`5 × 3\` 的二维数组：

| 行号（Token ID） | 对应向量（3 维小数） |
| --- | --- |
| \`0\`（"天"） | \`[ 0.1, -0.4,  0.8]\` |
| \`1\`（"气"） | \`[-0.2,  0.5,  0.3]\` |
| \`2\`（"今"） | \`[ 0.7,  0.2, -0.1]\` |
| \`3\`（"很"） | \`[ 0.0,  0.9, -0.5]\` |
| \`4\`（"好"） | \`[ 0.6,  0.6,  0.2]\` |

输入一句 3 个词的编号 \`ids = [2, 0, 4]\`（"今天好"），查表就是直接取出第 2、0、4 行堆在一起：

\`\`\`text
输入形状: (3,)      -> [2, 0, 4]
输出形状: (3, 3)    -> [[ 0.7,  0.2, -0.1],
                        [ 0.1, -0.4,  0.8],
                        [ 0.6,  0.6,  0.2]]
\`\`\`

放大到真实批量推理：输入 \`B\` 句话、每句 \`T\` 个词（形状 \`(B, T)\`），查完嵌入表就变成三维张量 **\`(B, T, D)\`**。在 Llama 3.2 1B 里，\`V = 128,256\`、\`D = 2,048\`，这一张表就有 \`128,256 × 2,048 ≈ 2.62 亿\` 个参数！

### 三、表里的数字从哪来？权重绑定又是什么？

1. **刚建表时是随机小数**：用小方差正态分布（如 \`std = 0.02\`）随机初始化，此时每个词的坐标毫无语义。
2. **靠预训练反向传播改写**：每猜错一次下一个词，反向传播都会把梯度传回 \`W[ids]\`，**只微调本轮出现过的那几行**；读过几万亿字后，语义结构就自然浮现了。
3. **权重绑定（Tied Embeddings）**：模型最后一步 \`lm_head\` 需要把 \`D\` 维向量投影回 \`V\` 个词的打分（形状同样是 \`V × D\`）。像 Llama 3.2 1B 这样的轻量模型通常让**开头嵌入表和末尾输出头共享同一块内存**——直接省掉 \`2.62 亿\` 参数（FP16 下省 500MB 显存！），且两头互相监督往往更稳。

### 四、与词表的生死绑定

| 操作 | 对嵌入表的影响 |
| --- | --- |
| **原词表尾追加 5 个特殊符** | 把 \`W\` 向下多扩 5 行（随机或均值初始化），旧行不动，继续微调即可 |
| **换一张新词表（重排 ID）** | 旧行号彻底错位，**整张嵌入表作废**，必须重新初始化并大规模重训 |

### 五、本课代码

[\`arche/model.py\`](https://github.com/chaxus/arche/blob/main/arche/model.py) 里用 PyTorch 一行 \`nn.Embedding(cfg.vocab_size, cfg.embed_dim)\` 实现；运行配套脚本可以看到查表前后形状变化、参数量统计以及权重绑定检查。

## 动手

\`\`\`bash
python chapters/01-inference/ep03_embedding.py
\`\`\`

## 翻车

- **\`IndexError: index out of range in self\`**：传入了大于等于 \`vocab_size\` 的 token ID，检查分词器与模型配置是否配对。
- **把 \`ids\` 传成 \`float\` 报错**：\`nn.Embedding\` 只接受整数张量（\`torch.long\` / \`int64\`）。

## 下一章

**预训练**（\`/cn/pretrain/\`）：刚建好的随机嵌入表和随机权重，怎么靠「猜下一个词」真正学出语言能力。

`,
    latex: 'X = \\mathrm{Embed}(t_{1:L}) \\in \\mathbb{R}^{L \\times d}',
  },
{
    id: 'pretrain',
    ep: '18',
    title: '预训练',
    summary: '大模型怎么从随机小数学会语言？手算错位猜词与交叉熵 loss，走通一步完整的前向、反传与权重更新。',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 18,
    demo: 'pretrain',
    markdown: `## 要点

上一章建好的嵌入表和后面所有矩阵权重，一开始全是毫无意义的随机小数。**预训练（Pretraining）** 就是把这些随机数字变成「懂语言的大模型」的核心工序——它不做任何人工题库，只让模型在海量文本上反复玩一个极其简单的游戏：**看前面的词，猜紧接着的下一个词（Next-Token Prediction）。**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 128" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Next-token pretraining loop">
  <defs>
    <marker id="pt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="136" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="76" y="47" font-weight="600">1. 错位切输入/目标</text>
    <text x="76" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">x=[:-1] · y=[1:]</text>
    <path d="M144 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pt-arr)" />
    <rect x="170" y="18" width="144" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="242" y="47" font-weight="600">2. 前向算打分</text>
    <text x="242" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">logits (B, T, V)</text>
    <path d="M314 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pt-arr)" />
    <rect x="340" y="18" width="164" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="422" y="47" font-weight="600">3. 交叉熵算误差</text>
    <text x="422" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">loss = -ln(p_正确词)</text>
    <path d="M504 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pt-arr)" />
    <rect x="530" y="18" width="202" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="631" y="47" font-weight="600">4. 反传 + 改写权重</text>
    <text x="631" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">backward() → AdamW.step()</text>
    <text x="370" y="114" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">把这 4 步在几万亿词上重复几十万次，嵌入表和注意力权重就学出了语言与知识</text>
  </g>
</svg>
</figure>

### 一、错位 1 格（Shift by 1）：一句话怎么同时出 3 道题？

假设训练语料里有一句 4 个词的句子：\`["今", "天", "天", "气"]\`（对应 ID \`[10, 20, 20, 35]\`）。我们不需要拆成 3 次前向，只要把整句**向右错开 1 格**：

| 位置 | 模型能看到的前文（靠因果掩码挡住右边） | 正确答案 \`y\` |
| --- | --- | --- |
| 第 0 步 | \`["今"]\` | \`"天"\`（20） |
| 第 1 步 | \`["今", "天"]\` | \`"天"\`（20） |
| 第 2 步 | \`["今", "天", "天"]\` | \`"气"\`（35） |

代码里就是极其简洁的两行切片：
\`\`\`python
shift_logits = logits[:, :-1, :]  # 第 0..T-2 步的预测打分
shift_labels = ids[:, 1:]         # 第 1..T-1 步的真实下一词
\`\`\`
靠注意力里的**因果掩码（Causal Mask，挡住未来词）**，一次前向就能并行把整句 \`T - 1\` 道猜词题全部算完！

### 二、手算交叉熵（Cross-Entropy Loss）：它在衡量的其实是「惊讶程度」

假设词表只有 3 个词：\`["天", "气", "猫"]\`，当前正确答案是 \`"天"\`。模型先吐出 3 个原始打分（logits），经 \`Softmax\` 变成总和为 1 的概率：

- **情况 A（刚初始化，乱猜）**：模型给出 \`[0.10, 0.45, 0.45]\`，给正确答案 \`"天"\` 的概率只有 \`0.10\`。交叉熵误差 \`loss = -ln(0.10) ≈ 2.30\`（非常惊讶，惩罚很大！）。
- **情况 B（训熟了，很有把握）**：模型给出 \`[0.90, 0.05, 0.05]\`，给正确答案的概率高达 \`0.90\`。误差骤降为 \`loss = -ln(0.90) ≈ 0.105\`（几乎不惊讶）。
- **基线直觉**：如果词表大小是 \`V\`，完全瞎猜时每个词概率 \`1/V\`，初始 loss 必然约等于 **\`ln(V)\`**（比如 \`V = 128,256\` 时，开局 loss 约 \`ln(128256) ≈ 11.76\`）。训练刚开始只要看到 loss 落在 \`ln(V)\` 附近，就说明代码大概率没写错！

### 三、为什么只靠「猜下一个词」就能学会推理和写代码？

为了把 \`"1 + 1 = "\` 后面的词猜对，模型被迫学会算术；为了把侦探小说最后一句 \`"凶手就是"\` 后面的名字猜对，模型被迫通读前文把所有线索串起来。**猜词是训练任务，理解世界是为了把词猜准而长出来的副产品。**

### 四、本课代码：5 行核心训练环

[\`arche/train/pretrain.py\`](https://github.com/chaxus/arche/blob/main/arche/train/pretrain.py) 里的一步训练就是下面 5 行——从 100 万参数的玩具模型到万亿参数前沿模型，核心循环完全一样：

\`\`\`python
opt.zero_grad()
logits = model(ids)
loss = next_token_loss(logits, ids)
loss.backward()
opt.step()
\`\`\`

### 自测小题（2 分钟核对）

1. 词表大小 \`V = 1,000\`，刚随机初始化完还没开始训时，交叉熵 loss 应该大约在什么数值附近？
2. 6 个 token 的句子错位 1 格后，一次前向可以同时算多少个位置的猜词 loss？

<details>
<summary>点击核对答案</summary>

1. 约 \`ln(1000) ≈ 6.91\`。
2. \`5\` 个位置（第 \`0..4\` 步分别预测第 \`1..5\` 个词）。

</details>

## 动手

在本地 CPU 上直接跑通微型 Llama 的预训练步，亲眼看着 \`loss\` 从 \`ln(V)\` 附近一路往下降：

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## 翻车

- **loss 一上来就是 \`0\` 或瞬间 \`NaN\`**：检查有没有忘记错位（把 \`logits[:, :-1]\` 对到了 \`ids[:, :-1]\` 等于让模型偷看当前词，loss 立刻归零）；或者学习率太大导致梯度爆炸。
- **loss 卡在 \`ln(V)\` 一动不动**：检查 \`opt.step()\` 是否漏掉，或学习率设为 \`0\`。

## 下一章

**预训练数据**（\`/cn/pretrain-data/\`）：长短不一的网页与书籍，怎么切窗、打包成 GPU 最爱吃的规整 \`(B, T)\` 批次。

`,
  },
{
    id: 'pretrain-data',
    ep: '18b',
    title: '预训练数据',
    summary: '长短不一的文本怎么塞进规整的 (B, T) 矩阵？看懂 Padding 浪费、Packing 打包与数据配比铁律。',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## 要点

上一章的训练循环需要一个规整的二维整数矩阵 **\`(B, T)\`**（\`B\` 条样本、每条恰好 \`T\` 个 token）。但现实里的语料千差万别——一条微博只有 15 个词，一本小说有 20 万词。**预训练数据管线**要解决的就是：怎样把杂乱文本洗干净，高效地装进 \`(B, T)\`，既不浪费 GPU 算力，又不把无关文章混成一锅粥。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Padding vs Packing sequences for pretraining">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)">
    <text x="16" y="24" font-weight="600" fill="var(--ran-color-text-secondary, #555)">传统 Padding（浪费大量算力在空白 PAD 上）：</text>
    <rect x="16" y="32" width="180" height="28" rx="6" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="106" y="50" text-anchor="middle">文章 A (3 tokens)</text>
    <rect x="200" y="32" width="220" height="28" rx="6" fill="none" stroke="var(--ran-color-border, #ccc)" stroke-dasharray="4 3" />
    <text x="310" y="50" text-anchor="middle" fill="var(--ran-color-text-secondary, #888)">PAD  PAD  PAD  PAD（空算）</text>
    <text x="16" y="84" font-weight="600" fill="var(--arche-teal, #0f766e)">工业界 Packing（拼接打包 + EOS 分隔，100% 满载）：</text>
    <rect x="16" y="92" width="150" height="28" rx="6" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="91" y="110" text-anchor="middle">文章 A (3)</text>
    <rect x="170" y="92" width="64" height="28" rx="6" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" />
    <text x="202" y="110" text-anchor="middle" font-size="11" font-weight="600">&lt;EOS&gt;</text>
    <rect x="238" y="92" width="120" height="28" rx="6" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="298" y="110" text-anchor="middle">文章 B (2)</text>
    <rect x="362" y="92" width="64" height="28" rx="6" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" />
    <text x="394" y="110" text-anchor="middle" font-size="11" font-weight="600">&lt;EOS&gt;</text>
    <rect x="430" y="92" width="290" height="28" rx="6" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="575" y="110" text-anchor="middle">文章 C 前半段 → 塞满整行 T</text>
  </g>
</svg>
</figure>

### 一、手算对比：Padding vs Packing（拼接打包）

假设窗口长度 \`T = 8\`，有两篇短文：\`A = [10, 11, 12]\`（长 3）和 \`B = [50, 51]\`（长 2）。
- **如果用 Padding 补齐**：每条单独占一行，剩下的全补 \`PAD\`（算 loss 时用 \`ignore_index\` 屏蔽）：
  - 第 1 行：\`[10, 11, 12, PAD, PAD, PAD, PAD, PAD]\`（5 个位置白算！）
  - 第 2 行：\`[50, 51, PAD, PAD, PAD, PAD, PAD, PAD]\`（6 个位置白算！）
  - 16 个槽位里**有效 token 只有 5 个，GPU 算力浪费了 69%！**
- **改用 Packing（拼接打包）**：把多篇文章首尾连成一条超长一维 token 流，文章之间插一个 **\`<EOS>\` 结束符**，再按固定步长 \`T = 8\` 切块：
  - 第 1 行：\`[10, 11, 12, <EOS>, 50, 51, <EOS>, 88]\`（100% 满载，零浪费！）。
  - 进阶做法还会配一个 **文档内注意力掩码（Document Mask）**，防止文章 B 的注意力越过 \`<EOS>\` 偷看文章 A 的内容。

### 二、数据质量为什么比「多加几层网络」更决定上限？

业界有句铁律：**垃圾进，垃圾出（Garbage in, garbage out）**。真正花时间的数据清洗包括 4 件事：
1. **去重（Deduplication）**：网页里大量重复的版权声明、爬虫镜像页。不去重会导致模型死记硬背同一段话、泛化变差。
2. **质量过滤**：用轻量分类器或规则筛掉乱码、SEO 垃圾站、广告堆砌页。
3. **领域配比（Data Mixture）**：网页正文、书籍、维基百科、GitHub 代码、数学题各占多少。例如大幅提高高质量代码和教科书比例，往往能让模型整体逻辑推理能力显著跃升。
4. **防污染（Decontamination）**：把评测基准题库从预训练集里彻底剔除，否则评测高分只是背了答案。

### 三、本课代码怎么构造批次？

[\`chapters/02-training/ep18_pretrain.py\`](https://github.com/chaxus/arche/blob/main/chapters/02-training/ep18_pretrain.py) 里用极简张量直接模拟打包后的 \`(B, T)\` 整数批次，让你可以零下载秒跑通整条训练链路。

## 动手

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## 翻车

- **忘记屏蔽 \`PAD\` 算 loss**：如果混用了 padding 却没传 \`ignore_index=pad_id\`，模型会拼命学习「永远输出 PAD」。
- **文档之间忘记插 \`<EOS>\`**：模型在推理时就学不会「说完一句话应该停下来」，会不停胡言乱语直到撑爆长度上限。

## 下一章

**预训练优化**（\`/cn/pretrain-optim/\`）：数据打包好了、梯度也算出来了，怎么用 AdamW、学习率曲线和梯度裁剪让训练又快又稳不炸掉。

`,
  },
{
    id: 'pretrain-optim',
    ep: '18c',
    title: '预训练优化',
    summary: '算出了梯度为什么不能直接减？看懂 AdamW、Warmup + Cosine 学习率、梯度裁剪与梯度累积。',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    markdown: `## 要点

算出梯度（每个权重往哪边微调能让 loss 变小）只是第一步。如果直接用最朴素的 \`w = w - lr * grad\`（普通 SGD）去训大模型，几步之后 loss 往往会直接飙成 \`NaN\`。**预训练优化器与调度策略**的作用，就是给这台高速运转的引擎装上「减震器、变速箱和限速器」。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 144" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Warmup and cosine learning rate schedule">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="11.5" fill="var(--ran-color-text, #111)">
    <rect x="16" y="12" width="708" height="106" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <line x1="60" y1="98" x2="690" y2="98" stroke="var(--ran-color-text-secondary, #888)" stroke-width="1.2" />
    <line x1="60" y1="26" x2="60" y2="98" stroke="var(--ran-color-text-secondary, #888)" stroke-width="1.2" />
    <path d="M 60 96 L 145 32 C 300 32, 460 88, 680 90" fill="none" stroke="var(--arche-teal, #0f766e)" stroke-width="2.6" />
    <line x1="145" y1="26" x2="145" y2="98" stroke="var(--arche-teal, #0f766e)" stroke-width="1" stroke-dasharray="4 3" />
    <text x="102" y="24" text-anchor="middle" font-weight="600" fill="var(--arche-teal, #0f766e)">1. Warmup 慢热</text>
    <text x="380" y="48" text-anchor="middle" font-weight="600" fill="var(--arche-teal, #0f766e)">2. Cosine 余弦退火（从峰顶平滑降到 ~10%）</text>
    <text x="44" y="36" text-anchor="end" fill="var(--ran-color-text-secondary, #666)">lr_max</text>
    <text x="44" y="96" text-anchor="end" fill="var(--ran-color-text-secondary, #666)">0</text>
    <text x="370" y="134" text-anchor="middle" fill="var(--ran-color-text-secondary, #666)">开局先慢热防把随机权重炸飞，中段全速下降，尾声低学习率精细打磨</text>
  </g>
</svg>
</figure>

### 一、为什么大模型几乎清一色用 AdamW？

Transformer 里不同层的梯度大小能相差几百倍（嵌入层很稀疏，注意力层很密集），固定步长 \`lr\` 顾此失彼。**AdamW** 用三个直观机制彻底解决：

1. **一阶动量 \`m\`（惯性铁球）**：记住前几步的平均下山方向，避免某一条脏数据把权重带偏。
2. **二阶动量 \`v\`（自适应变速）**：记录每个参数历史梯度平方的大小——**坡度太陡的参数自动除以大数（踩刹车），坡度太缓的参数自动放大步长（踩油门）**。
3. **解耦权重衰减（Decoupled Weight Decay，那个 \`W\`）**：每一步轻轻把过大的权重往 \`0\` 拉一点（如 \`weight_decay = 0.1\`），防止个别权重长得太大过拟合（注意：Norm 层和偏置通常不做 weight decay）。

> **显存代价直觉**：AdamW 需要为**每一个参数**额外存 \`m\` 和 \`v\` 两个 FP32 状态！所以 1B 参数模型光是优化器状态就占 \`1B × 8 字节 ≈ 8 GB\` 显存，远远超过权重本身。

### 二、让训练稳如老狗的三件套

| 技巧 | 解决什么问题 | 典型做法 |
| --- | --- | --- |
| **Warmup + Cosine 退火** | 开局权重全随机、梯度极其狂野，一上来就用大学习率会直接炸掉 | 前 1%~3% 步数把 \`lr\` 从 \`0\` 线性升到峰值（如 \`3e-4\`），再按余弦曲线平滑降到峰值的 \`10%\` |
| **梯度裁剪（Grad Clip）** | 偶尔撞上一条乱码样本，梯度范数突然飙到 \`500\` 毁掉前面几小时的成果 | \`torch.nn.utils.clip_grad_norm_(params, 1.0)\`：一旦总梯度模长超过 \`1.0\`，按比例整体缩回 \`1.0\` |
| **梯度累积（Grad Accum）** | 显存太小一次塞不下大 batch（如 64 条），小 batch 梯度太抖 | 连续跑 4 次 micro-batch=16，只 \`backward()\` 累加梯度、不清空；第 4 次再统一 \`opt.step()\`，数学上**严格等价于 batch=64**！ |

### 三、混合精度（BF16）

现代训练几乎不再全用 FP32（32 位小数），而是用 **BF16（16 位脑浮点）** 跑前向和反传：显存直接砍半、GPU 矩阵核速度快 2 倍以上，且 BF16 的指数位和 FP32 一样宽，**不容易像 FP16 那样溢出变 \`NaN\`**（优化器里仍保留一份 FP32 主权重接住微小更新）。

## 动手

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

试着把脚本里的 \`lr\` 故意调大 100 倍（例如 \`lr=1.0\`），亲眼看看没有 Warmup 和梯度裁剪时 loss 怎么瞬间炸成 \`NaN\`。

## 翻车

- **Loss 突然出现尖刺（Loss Spike）**：检查是否漏了 \`clip_grad_norm_\`、学习率是否偏高，或者某个 batch 混进了极端脏数据。
- **忘记 \`opt.zero_grad()\`**：PyTorch 默认累加梯度，如果不清零就会把历史所有步的梯度越滚越大，几步就炸。

## 下一章

**预训练规模**（\`/cn/pretrain-scale/\`）：当 1 张卡装不下模型、数据飙到几万亿词时，Chinchilla 缩放律和 3D 并行是怎么放大这套训练环的。

`,
  },
{
    id: 'pretrain-scale',
    ep: '18d',
    title: '预训练规模',
    summary: '同一条猜词循环怎么放大到万亿 token？看懂 Chinchilla 缩放律、现代过度训练与 DP/TP/PP 并行。',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## 要点

从你笔记本上 100 万参数的玩具脚本，到 Meta 训练 Llama 3.2 1B（9 万亿 token）甚至 405B，**最底层的猜词公式一行没变**。真正拉开差距的是三件事：**算力怎么在「参数量」和「数据量」之间分配、训练分哪几个阶段、以及一张卡塞不下时怎么拆给几千张卡并行算。**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="3D parallelism: Data, Tensor, and Pipeline parallelism">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="16" width="226" height="82" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="123" y="42" font-weight="600">数据并行 (DP / FSDP)</text>
    <text x="123" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">每张卡各吃不同批次数据</text>
    <text x="123" y="82" font-size="11" fill="var(--ran-color-text-secondary, #666)">算完梯度后跨卡求平均</text>
    <rect x="256" y="16" width="226" height="82" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="369" y="42" font-weight="600">张量并行 (TP)</text>
    <text x="369" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">把单个大矩阵按行/列劈开</text>
    <text x="369" y="82" font-size="11" fill="var(--ran-color-text-secondary, #666)">单机高速 NVLink 同步</text>
    <rect x="502" y="16" width="228" height="82" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="616" y="42" font-weight="600">流水线并行 (PP)</text>
    <text x="616" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">第 1–8 层放卡 A，9–16 层放卡 B</text>
    <text x="616" y="82" font-size="11" fill="var(--ran-color-text-secondary, #666)">像工厂流水线接力传递</text>
    <text x="370" y="120" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">1B 级小模型单机 DP/FSDP 足够；百亿~万亿参数大模型才需要 DP + TP + PP 组合</text>
  </g>
</svg>
</figure>

### 一、缩放律（Scaling Laws）：1B 模型为什么喂了 9 万亿词？

预算固定时，是把模型做大但少喂点数据，还是把模型做小但多喂点数据？
- **Chinchilla 训练算力最优律（2022）**：大约 **每 1 个参数配 20 个训练 token**（\`D ≈ 20N\`）。按这个算，1B 模型训 \`20B\` tokens 就「训练最省钱」了。
- **现代推理最优（过度训练 / Over-training）**：但模型训完后要被几百万人调用几亿次！小模型推理成本低 100 倍。所以如今业界刻意**狂喂小模型**——比如 Llama 3.2 1B 喂了 **9 万亿 tokens（9,000× 参数量！）**，换来极小体格却极强的能力。

### 二、现代预训练通常分三小段

1. **主体预训练（占 90% 算力）**：在短窗口（如 \`4K–8K\`）上吃几万亿网页、书籍、代码，用大批量稳步把 loss 压低。
2. **高质量退火（Annealing）**：最后 5% 步数把学习率快速压低，同时把数据换成**最高纯度的教科书、百科、精品代码与数学题**——这一步对知识准确率和推理分数的拉升立竿见影。
3. **长上下文拉长（Long-Context Extension）**：用调整过的 RoPE 旋转频率（第 13 章详讲）把上下文从 \`8K\` 逐步拉到 \`128K\`。

### 三、千卡集群是怎么一起算同一个模型的？

- **数据并行（DP / ZeRO / FSDP）**：最常用。8 张卡各读不同的数据，算完梯度求平均；**FSDP / ZeRO-3** 更进一步，把模型权重和 AdamW 状态也切分存在 8 张卡上，用的时候再临时拼回来，单卡显存压力直降 8 倍。
- **张量并行（TP）**：单个权重矩阵一张卡都塞不下时，把矩阵按列/行劈成几份放进同一台机器的 8 张卡里（需要极快的 NVLink 互联）。
- **流水线并行（PP）**：按层切分，1–16 层在机器 A，17–32 层在机器 B，微批次像流水线一样接力通过。

## 动手

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## 翻车

- **单卡硬追大 batch OOM（显存爆炸）**：优先减小 micro-batch 并开启**梯度累积**，再开启 **BF16 混合精度** 和 **梯度检查点（Activation Checkpointing）**。

## 下一章

**RMSNorm**（\`/cn/rmsnorm/\`）：从这里开始，我们正式拆开 Llama 3.2 1B 内部主干，逐块亲手写完每一个组件。

`,
  },
{
    id: 'rmsnorm',
    ep: '04',
    title: 'RMSNorm',
    summary: '为什么深层网络需要归一化？手算 2 个数字看懂 RMSNorm 如何比 LayerNorm 省算力并稳住 16 层数值。',
    script: 'chapters/01-inference/ep04_rmsnorm.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## 要点

一个词向量要连续穿过 16 层（甚至上百层）矩阵乘法。如果不做控制，每一层把数值稍微放大 1.2 倍，16 层之后就暴涨到 \`1.2^16 ≈ 18.5\` 倍，80 层之后直接溢出成 \`NaN\`；反之稍微缩小一点就会消失成 \`0\`。**RMSNorm（均方根归一化）** 就像每一层门口的「稳压器」：把每个词向量的幅度统一拉回 \`1\` 附近，再乘上一个可学习的缩放系数 \`γ\`。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="RMSNorm pipeline">
  <defs>
    <marker id="rms-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="136" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="76" y="46" font-weight="600">输入向量 x</text>
    <text x="76" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[3.0, 4.0]</text>
    <path d="M144 53h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#rms-arr)" />
    <rect x="172" y="18" width="186" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="265" y="46" font-weight="600">算均方根 RMS</text>
    <text x="265" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">√((9+16)/2 + ε) ≈ 3.54</text>
    <path d="M358 53h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#rms-arr)" />
    <rect x="386" y="18" width="150" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="461" y="46" font-weight="600">除以 RMS</text>
    <text x="461" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[0.85, 1.13]</text>
    <path d="M536 53h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#rms-arr)" />
    <rect x="564" y="18" width="166" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="647" y="46" font-weight="600">乘可学习 γ</text>
    <text x="647" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">恢复各维度权重</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">只对最后一个维度 D 单独做归一化：不跨词、不跨样本，FP32 算平方根防下溢</text>
  </g>
</svg>
</figure>

### 一、极小数字手算：RMSNorm 到底怎么算？

拿一个只有 2 维的词向量 \`x = [3.0, 4.0]\`（假设 \`ε = 1e-5\` 防止除零，可学习权重 \`γ = [1.0, 1.0]\`）：
1. **求平方平均**：\`(3² + 4²) / 2 = (9 + 16) / 2 = 12.5\`
2. **开根号得 RMS**：\`√(12.5 + 1e-5) ≈ 3.5355\`
3. **除以 RMS 再乘 \`γ\`**：\`[3.0 / 3.5355, 4.0 / 3.5355] ≈ [0.849, 1.131]\`

验证一下新向量的均方根：\`√((0.849² + 1.131²) / 2) = 1.0\`！不管输入原本放大到 \`[300, 400]\` 还是缩到 \`[0.03, 0.04]\`，过完 RMSNorm 都会稳稳落回同一尺度。

### 二、为什么现代大模型全从 LayerNorm 换成了 RMSNorm？

| 对比项 | 传统 LayerNorm（GPT-2 / BERT） | 现代 RMSNorm（Llama / Qwen / DeepSeek） |
| --- | --- | --- |
| **减均值（re-center）** | 需要先算均值 \`μ\` 再 \`x - μ\` | **直接省掉！** 实验证明稳住幅度就够了 |
| **参数** | \`γ\`（缩放）+ \`β\`（偏置） | 只有 \`γ\`（无偏置） |
| **速度与效果** | 多一次全局归约 | **快 ~10%–15%**，精度几乎无损 |

### 三、两个工程必记细节

1. **Pre-Norm（前置归一化）**：Llama 在进入注意力和 FFN **之前**做 RMSNorm，让主干残差通道保持畅通，深层训练极其稳定。
2. **FP32 精度计算**：即便主干跑在 BF16/FP16 下，RMSNorm 内部也会先 \`.float()\` 转成 FP32 算平方和与倒数平方根，再转回原精度，避免半精度平方溢出。

### 自测小题（2 分钟核对）

1. 向量 \`x = [1.0, 1.0]\`（忽略极小 \`ε\`、\`γ = [1, 1]\`）经过 RMSNorm 后是多少？
2. 为什么 RMSNorm 必须沿着 \`dim=-1\` 而不是 \`dim=1\`（序列维）计算？

<details>
<summary>点击核对答案</summary>

1. \`RMS = √((1 + 1)/2) = 1.0\`，输出仍为 \`[1.0, 1.0]\`。
2. 沿序列维会把后面未出现的词的信息混进前面，破坏因果掩码并导致训练/推理不一致。

</details>

## 动手

\`\`\`bash
python chapters/01-inference/ep04_rmsnorm.py
\`\`\`

## 翻车

- **在 \`dim=1\`（序列维）上做归一化**：灾难！必须沿最后一个维度 \`dim=-1\`（特征维 \`D\`），否则不同位置的词会互相泄漏信息。

## 下一章

**RoPE 旋转位置编码**（\`/cn/rope/\`）：注意力本身分不清词序，看看怎么用二维旋转把「谁在谁前面几格」刻进 Q 和 K 里。

`,
    latex:
      '\\mathrm{RMSNorm}(x) = \\frac{x}{\\sqrt{\\mathrm{mean}(x^2)+\\varepsilon}} \\odot \\gamma',
  },
{
    id: 'rope',
    ep: '05',
    title: 'RoPE 旋转位置编码',
    summary: '注意力本身分不清「猫追狗」和「狗追猫」？用二维时钟旋转手算看懂 RoPE 相对位置编码。',
    script: 'chapters/01-inference/ep05_rope.py',
    partId: 'trunk',
    estimatedMinutes: 16,
    demo: 'rope',
    markdown: `## 要点

Transformer 的自注意力本质上是一堆两两点积——如果你把句子里的词打乱顺序，点积结果竟然一模一样！也就是说，**纯注意力天生分不清 \`"猫追狗"\` 和 \`"狗追猫"\`**。**RoPE（Rotary Position Embedding，旋转位置编码）** 用一个极其优雅的几何动作解决了这个问题：**把第 \`m\` 个词的 \`Q\`、\`K\` 向量按两两分组，像钟表指针一样旋转 \`m · θ\` 角度。**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="RoPE 2D rotation by token position">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="16" y="14" width="212" height="90" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="122" y="38" font-weight="600">位置 m = 0（转 0°）</text>
    <circle cx="122" cy="74" r="20" fill="none" stroke="var(--ran-color-border, #ccc)" />
    <line x1="122" y1="74" x2="142" y2="74" stroke="var(--arche-teal, #0f766e)" stroke-width="2.4" />
    <rect x="264" y="14" width="212" height="90" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="370" y="38" font-weight="600">位置 m = 1（转 θ）</text>
    <circle cx="370" cy="74" r="20" fill="none" stroke="var(--ran-color-border, #ccc)" />
    <line x1="370" y1="74" x2="384" y2="60" stroke="var(--arche-teal, #0f766e)" stroke-width="2.4" />
    <rect x="512" y="14" width="212" height="90" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="618" y="38" font-weight="600">点积只看夹角差 (m - n)θ</text>
    <text x="618" y="64" font-size="11.5" fill="var(--ran-color-text-secondary, #555)">第 5 词与第 2 词相距 3</text>
    <text x="618" y="84" font-size="11.5" fill="var(--ran-color-text-secondary, #555)">= 第 105 词与第 102 词</text>
    <text x="370" y="122" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">旋转不改变向量长度，且自动把「绝对位置」转化为「相对距离」</text>
  </g>
</svg>
</figure>

### 一、为什么选「旋转」而不是直接加一个位置向量？

早期模型（如 GPT-2）是给每个位置加一个固定向量 \`x + pos_emb[m]\`，缺点是一旦句子超过训练长度，后面的 \`pos_emb\` 根本没学过。而**旋转有一个神奇的几何性质**：
- 把位置 \`m\` 的查询向量 \`q\` 旋转 \`mθ\`，把位置 \`n\` 的键向量 \`k\` 旋转 \`nθ\`；
- 算两者点积时，两支箭头的夹角差只取决于 **\`(m - n)θ\`**！
- 换句话说，无论这句话出现在文章第 5 行还是第 500 行，只要「吃」和「苹果」相隔 1 格，它们的相对夹角完全一致。

### 二、极小数字手算：二维旋转怎么写？

把 \`head_dim = 64\` 维拆成 32 组二维坐标 \`(x₀, x₁)\`，每组用不同转速 \`θ\`（像时钟的秒针、分针、时针，高频抓近邻、低频抓远距）：
\`\`\`text
x₀' = x₀·cos(mθ) - x₁·sin(mθ)
x₁' = x₀·sin(mθ) + x₁·cos(mθ)
\`\`\`
试一个极简数字：向量 \`[1, 0]\` 逆时针转 \`90°\`（\`cos 90° = 0, sin 90° = 1\`），直接变成 \`[0, 1]\`——长度依然是 \`1\`，只是方向转了 \`90°\`。

### 三、两个实战必记规则

1. **只转 \`Q\` 和 \`K\`，绝不转 \`V\`**：位置信息只需要影响「谁关注谁」（\`Q·K\` 打分），不要污染要搬运的内容 \`V\`。
2. **\`rope_theta\` 决定时钟转速**：Llama 3.2 把基频从早年的 \`10,000\` 提高到 **\`500,000\`**，让低频指针转得更慢，原生就能撑起更长的上下文（第 13 章会讲如何进一步外推到 128K）。

## 动手

\`\`\`bash
python chapters/01-inference/ep05_rope.py
\`\`\`

## 翻车

- **把 \`Q\`、\`K\` 切半方式搞混**：Hugging Face Llama 采用前后两半配对（\`rotate_half\`），而原始论文是相邻奇偶配对；加载官方权重时必须与 HF 的 \`rotate_half\` 写法保持一致，否则 logits 全部对不上！

## 下一章

**GQA 注意力**（\`/cn/gqa/\`）：把 \`Q\`、\`K\`、\`V\`、RoPE 和因果掩码组装起来，看看 Llama 3.2 为什么用分组查询省下 4 倍显存。

`,
    latex:
      'q_m^{\\prime} = R_{\\Theta,m} q_m,\\quad k_n^{\\prime} = R_{\\Theta,n} k_n',
  },
{
    id: 'gqa',
    ep: '06',
    title: 'GQA 注意力',
    summary: '手算一次缩放点积注意力与因果掩码，看懂 GQA 怎么用 8 组 KV 头喂饱 32 个查询头、把 KV 显存砍掉 4 倍。',
    script: 'chapters/01-inference/ep06_gqa.py',
    partId: 'trunk',
    estimatedMinutes: 18,
    demo: 'gqa',
    markdown: `## 要点

**自注意力（Self-Attention）** 是 Transformer 里唯一让不同词互相交流信息的模块：每个词发出一个**查询 \`Q\`**（我在找什么），去和前面所有词的**键 \`K\`**（我有什么）做点积打分，再用得分加权汇总所有词的**值 \`V\`**（把信息搬过来）。而 Llama 3.2 用的 **GQA（Grouped-Query Attention，分组查询注意力）**，核心升级是**让多个 \`Q\` 头共享同一组 \`K/V\` 头**，大幅瘦身推理显存。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="MHA vs GQA vs MQA head sharing">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="14" width="224" height="86" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="122" y="38" font-weight="600">传统 MHA (1:1)</text>
    <text x="122" y="60" font-size="11" fill="var(--ran-color-text-secondary, #666)">32 个 Q 头配 32 组 K/V</text>
    <text x="122" y="80" font-size="11" fill="var(--ran-color-text-secondary, #666)">效果好，但 KV 缓存极肥</text>
    <rect x="256" y="14" width="228" height="86" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="370" y="38" font-weight="600">Llama 3.2 GQA (4:1)</text>
    <text x="370" y="60" font-size="11" fill="var(--ran-color-text-secondary, #666)">32 个 Q 头共享 8 组 K/V</text>
    <text x="370" y="80" font-size="11" fill="var(--arche-teal, #0f766e)">KV 显存直降 4 倍，精度几乎持平</text>
    <rect x="506" y="14" width="224" height="86" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="618" y="38" font-weight="600">极端 MQA (32:1)</text>
    <text x="618" y="60" font-size="11" fill="var(--ran-color-text-secondary, #666)">全部 Q 头共享 1 组 K/V</text>
    <text x="618" y="80" font-size="11" fill="var(--ran-color-text-secondary, #666)">最省显存，但长文质量有掉点</text>
    <text x="370" y="120" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">GQA 是现代开源大模型（Llama 3 / Qwen / Mistral / Gemma）的绝对标配</text>
  </g>
</svg>
</figure>

### 一、手算一次完整注意力（4 步不跳步）

给定 \`Q\`、\`K\`、\`V\`（每头维度 \`d_k = 64\`）：
1. **两两点积打分并缩放**：\`scores = (Q @ K^T) / √d_k\`。为什么要除以 \`√64 = 8\`？因为维度高时点积数值动辄几十，直接进 Softmax 会变成非 0 即 1 的「死梯度」。
2. **盖上因果掩码（Causal Mask）**：把上三角（未来词的位置）全部填成 \`-∞\`，防止第 2 个词偷看第 3 个词的答案。
3. **Softmax 变百分比**：\`weights = softmax(scores, dim=-1)\`，因为 \`e^(-∞) = 0\`，未来词权重严格归零，过去词权重总和为 \`1\`。
4. **加权汇总 Value**：\`out = weights @ V\`，再把 32 个头的输出拼回 \`2,048\` 维，过一层输出投影 \`W_o\`。

### 二、GQA 代码里只多了一步：\`repeat_interleave\`

在 Llama 3.2 1B 里：\`num_heads = 32\`、\`num_kv_heads = 8\`、\`head_dim = 64\`。
- \`W_q\` 输出 \`32 × 64 = 2,048\` 维，而 \`W_k\`、\`W_v\` 只输出 \`8 × 64 = 512\` 维；
- 计算注意力前，把 8 组 \`K\`、\`V\` 每组复制 4 份（\`repeat_interleave(4, dim=1)\`）对齐成 32 组即可直接算；
- 线上推理缓存历史 \`K/V\` 时，只需要存那 **8 组**，**KV Cache 显存和带宽直接砍掉 75%！**

### 自测小题（2 分钟核对）

1. Llama 3.2 1B 有 \`32\` 个 Q 头和 \`8\` 个 KV 头，每几个 Q 头共享 1 组 KV？KV 缓存缩小了多少倍？
2. 因果掩码如果错误地把未来位置填成 \`0\` 而不是 \`-∞\`，\`Softmax\` 后会发生什么？

<details>
<summary>点击核对答案</summary>

1. 每 \`4\` 个 Q 头共享 1 组 KV；KV 缓存显存缩小 \`4\` 倍（节省 75%）。
2. 因为 \`e^0 = 1 > 0\`，未来词会分走正权重，模型直接偷看答案。

</details>

## 动手

\`\`\`bash
python chapters/01-inference/ep06_gqa.py
\`\`\`

## 翻车

- **因果掩码填成 \`0\` 而不是 \`-∞\`**：\`e^0 = 1\`，未来词不仅没被挡住，反而拿到了不小的权重！必须填 \`-inf\`（或极小负数）。
- **忘记先转 RoPE 再存 KV Cache**：缓存在 KV Cache 里的 \`K\` 必须是已经旋转过位置角度的 \`K\`。

## 下一章

**SwiGLU**（\`/cn/swiglu/\`）：注意力把不同词的信息汇到了一起，接下来每个词自己怎么在 FFN 里做非线性思考。

`,
  },
{
    id: 'swiglu',
    ep: '07',
    title: 'SwiGLU',
    summary: '注意力只负责跨词搬运信息，SwiGLU 负责单位置非线性加工：手算门控机制，看懂三矩阵 FFN 为何取代 ReLU。',
    script: 'chapters/01-inference/ep07_swiglu.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## 要点

如果说上一章的注意力层是「开会讨论」（把句子里相关词的信息汇总过来），那紧跟其后的 **FFN（前馈网络）** 就是「各自回工位消化思考」——它独立作用在每一个词向量上，不跨词交流，却通常占了整个模型 **三分之二的参数量**（大量世界事实知识就存在这里）。现代大模型（Llama / Qwen / DeepSeek）几乎全部用 **SwiGLU** 取代了早期的 \`ReLU\` 两层 FFN。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="SwiGLU gated feed-forward network">
  <defs>
    <marker id="sw-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="40" width="112" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="64" y="63" font-weight="600">输入 x</text>
    <text x="64" y="81" font-size="11" fill="var(--ran-color-text-secondary, #666)">2,048 维</text>
    <path d="M120 56 L166 36" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr)" />
    <path d="M120 76 L166 96" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr)" />
    <rect x="170" y="12" width="184" height="44" rx="8" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="262" y="38" font-weight="600">门控支路 SiLU(x W_gate)</text>
    <rect x="170" y="74" width="184" height="44" rx="8" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="262" y="100" font-weight="600">内容支路 x W_up</text>
    <path d="M354 34 L410 56" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr)" />
    <path d="M354 96 L410 74" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr)" />
    <circle cx="430" cy="65" r="18" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" />
    <text x="430" y="70" font-weight="700" font-size="15">⊙</text>
    <path d="M448 65h34" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr)" />
    <rect x="486" y="40" width="114" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="543" y="63" font-weight="600">W_down 降维</text>
    <text x="543" y="81" font-size="11" fill="var(--ran-color-text-secondary, #666)">8,192 → 2,048</text>
    <path d="M600 65h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr)" />
    <rect x="628" y="40" width="102" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="679" y="63" font-weight="600">输出</text>
    <text x="679" y="81" font-size="11" fill="var(--ran-color-text-secondary, #666)">2,048 维</text>
  </g>
</svg>
</figure>

### 一、极小数字手算：「门控（Gate）」到底在干什么？

SwiGLU 把输入 \`x\` 同时送进两条路，展开到高维（Llama 3.2 1B 里从 \`2,048\` 升到 \`8,192\`），再逐元素相乘（\`⊙\`），最后压回 \`2,048\`：
- **门控路**：先算 \`g = x W_gate\`，再过平滑激活 \`SiLU(g) = g · sigmoid(g)\`（正数几乎原样放行，负数平滑压近 \`0\`）。
- **内容路**：算 \`u = x W_up\`。
- **相乘开关**：假设某通道 \`g = 2.0\`（\`SiLU(2.0) ≈ 1.76\`）、\`u = 3.0\` → 输出 \`1.76 × 3.0 = 5.28\`（大门敞开，特征放大）；如果 \`g = -4.0\`（\`SiLU(-4.0) ≈ -0.07\`）→ 输出 \`-0.21\`（大门几乎关死，特征被抑制）。

这种**内容驱动的软开关**让网络表达能力远超死板的单路 \`ReLU\`，在相同计算量下预训练 loss 稳定更低。

### 二、三矩阵参数账（为什么没有 bias？）

Llama 的 SwiGLU 有三个无偏置线性层：\`gate_proj\`、\`up_proj\`（各 \`2,048 × 8,192\`）和 \`down_proj\`（\`8,192 × 2,048\`），单层 FFN 就有 \`3 × 2,048 × 8,192 ≈ 5,033 万\` 参数！

## 动手

\`\`\`bash
python chapters/01-inference/ep07_swiglu.py
\`\`\`

## 翻车

- **把 \`gate\` 和 \`up\` 矩阵名字映射反了**：加载开源权重时 \`SiLU\` 必须打在 \`gate_proj\`（即 Mixtral/Llama 原版里的 \`w1\`）上，打在 \`up_proj\` 上会导致输出全错。

## 下一章

**Transformer 块**（\`/cn/block/\`）：把前面 4 章手写的 RMSNorm、RoPE、GQA 和 SwiGLU 拼成一个完整的 Llama 解码层。

`,
    latex: '\\mathrm{FFN}(x)=W_d\\big(\\mathrm{SiLU}(W_g x)\\odot W_u x\\big)',
  },
{
    id: 'block',
    ep: '08',
    title: 'Transformer 块',
    summary: '把 RMSNorm、RoPE、GQA 和 SwiGLU 拼成一层解码块，看懂为什么残差连接 (x + ...) 是深层网络的生命线。',
    script: 'chapters/01-inference/ep08_block.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## 要点

前面四章你已经亲手造好了全部零件：**RMSNorm（稳压器）**、**RoPE（位置时钟）**、**GQA（跨词交流）**、**SwiGLU（单位置深加工）**。这一章只做一件事：把它们按 **Pre-Norm + 残差连接** 的顺序焊在一起，组成一个完整的 **Transformer 解码块（Decoder Block）**。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 126" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Pre-Norm Transformer decoder block with residual connections">
  <defs>
    <marker id="blk-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="42" width="76" height="44" rx="8" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="46" y="68" font-weight="600">输入 x</text>
    <path d="M84 64h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr)" />
    <rect x="114" y="42" width="160" height="44" rx="8" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="194" y="68" font-weight="600">RMSNorm → GQA</text>
    <path d="M96 64 V18 H312 V46" fill="none" stroke="var(--arche-teal, #0f766e)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#blk-arr)" />
    <text x="204" y="14" font-size="11" fill="var(--arche-teal, #0f766e)">残差直通高速公路 (+ x)</text>
    <path d="M274 64h20" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr)" />
    <circle cx="312" cy="64" r="14" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" />
    <text x="312" y="69" font-weight="700">+</text>
    <path d="M326 64h34" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr)" />
    <rect x="364" y="42" width="176" height="44" rx="8" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="452" y="68" font-weight="600">RMSNorm → SwiGLU</text>
    <path d="M342 64 V18 H578 V46" fill="none" stroke="var(--arche-teal, #0f766e)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#blk-arr)" />
    <path d="M540 64h20" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr)" />
    <circle cx="578" cy="64" r="14" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" />
    <text x="578" y="69" font-weight="700">+</text>
    <path d="M592 64h30" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr)" />
    <rect x="626" y="42" width="104" height="44" rx="8" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="678" y="68" font-weight="600">输出 (B,T,D)</text>
    <text x="370" y="114" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">进出形状完全不变，所以可以像乐高积木一样无缝叠上 16 层甚至 128 层</text>
  </g>
</svg>
</figure>

### 一、两行代码写完一整层

\`\`\`python
x = x + self.attn(self.attn_norm(x), cos, sin, mask)
x = x + self.mlp(self.mlp_norm(x))
\`\`\`

### 二、为什么残差连接（\`x + ...\`）这么重要？

没有 \`x +\` 时，输入经过 16 层连乘，反向传播的梯度会连乘 16 次导致梯度消失，浅层根本学不动。加上 \`x + f(x)\` 后：
- **几何直觉**：每一层不再被迫从头重构整个词向量，而只需在原向量上加一个**微小的增量修正 \`Δx\`**；
- **梯度直通车**：反传求导时 \`d(x + f(x))/dx = 1 + f'(x)\`，那个恒等于 \`1\` 的通路让梯度无损直达第 1 层！

## 动手

\`\`\`bash
python chapters/01-inference/ep08_block.py
\`\`\`

## 翻车

- **在 \`x = self.attn_norm(x)\` 上直接覆盖了 \`x\`**：如果你把归一化后的结果覆盖回 \`x\` 再加 \`attn(x)\`，残差主干就被破坏了！必须把未归一化的原 \`x\` 留着相加。

## 下一章

**堆叠 + LM head**（\`/cn/stack/\`）：把这 1 块叠 16 层，头尾接上嵌入表和输出头，完整的 Llama 3.2 1B 主干正式完工。

`,
  },
{
    id: 'stack',
    ep: '09',
    title: '堆叠 + LM head',
    summary: '把 16 个 Transformer 块叠起来，接上最终 RMSNorm 和词表输出头，拆解 Llama 3.2 1B 的 12.4 亿参数账本。',
    script: 'chapters/01-inference/ep09_stack.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## 要点

有了上一章进出形状完全一致的 \`(B, T, 2048)\` 解码块，组装完整的 Llama 3.2 1B 就像搭积木：**开头接嵌入表，中间循环跑 16 个解码块，末尾接一次最终 RMSNorm 和词表打分头 \`lm_head\`**，把 \`2,048\` 维向量投影成 \`128,256\` 个候选词的打分（logits）。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 122" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Full Llama 3.2 1B architecture from token IDs to logits">
  <defs>
    <marker id="stk-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="116" height="68" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="66" y="46" font-weight="600">Embedding</text>
    <text x="66" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">(B,T)→(B,T,2048)</text>
    <path d="M124 52h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#stk-arr)" />
    <rect x="150" y="18" width="176" height="68" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="238" y="46" font-weight="600">16 × Transformer 块</text>
    <text x="238" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">形状始终 (B,T,2048)</text>
    <path d="M326 52h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#stk-arr)" />
    <rect x="352" y="18" width="118" height="68" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="411" y="46" font-weight="600">最终 RMSNorm</text>
    <text x="411" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">稳住输出尺度</text>
    <path d="M470 52h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#stk-arr)" />
    <rect x="496" y="18" width="234" height="68" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="613" y="46" font-weight="600">LM Head（与嵌入权重绑定）</text>
    <text x="613" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">(B,T,2048) → logits (B,T,128256)</text>
    <text x="370" y="110" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">到此为止，你已经手写完了整个 Llama 3.2 1B 的前向主干！</text>
  </g>
</svg>
</figure>

### 一、算一笔账：Llama 3.2 1B 的 12.4 亿参数都花在哪了？

| 组件 | 形状 / 数量 | 参数量 | 占比 |
| --- | --- | --- | --- |
| **Embedding（与 \`lm_head\` 共享）** | \`128,256 × 2,048\` | **2.63 亿** | 21.3% |
| **16 层 GQA 注意力** | 每层 \`Q(2048×2048) + K,V(2048×512) + O(2048×2048)\` | **1.68 亿** | 13.6% |
| **16 层 SwiGLU FFN** | 每层 \`3 × (2048 × 8192)\` | **8.05 亿** | **65.1%** |
| **所有 RMSNorm \`γ\`** | \`33 × 2,048\` | **6.8 万** | < 0.01% |
| **合计** | — | **≈ 12.36 亿（1.24B）** | **100%** |

这张账本一下揭开了两个行业常识：**三分之二的参数藏在 FFN 里**，而**超大规模词表让小模型的嵌入表占掉了五分之一以上的体积**。

### 二、为什么最后还要多加一次 \`RMSNorm\`？

因为每一层都在往残差主干上不断累加增量 \`x + Δx\`，经过 16 层累加后 \`x\` 的方差已经变大；在送进 \`lm_head\` 算词表点积之前做一次最终 \`RMSNorm\`，能确保 logits 尺度稳定、Softmax 不会过早饱和。

## 动手

\`\`\`bash
python chapters/01-inference/ep09_stack.py
\`\`\`

## 翻车

- **把 \`lm_head\` 忘了和 \`embed_tokens\` 绑定**：不仅参数量莫名其妙多出 2.63 亿，加载 Llama 3.2 1B 官方权重时还会报缺键 \`lm_head.weight\`！

## 下一章

**加载权重**（\`/cn/weights/\`）：空壳主干已经写完，下一章把 Meta 训练好的官方 \`.safetensors\` 权重严丝合缝装进来。

`,
  },
{
    id: 'weights',
    ep: '10',
    title: '加载权重',
    summary: '把 Meta 官方 .safetensors 权重按名字严丝合缝装进手写主干，看懂键映射、mmap 与 strict=True 校验。',
    script: 'chapters/01-inference/ep10_load_weights.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## 要点

上一章你写完了完整的 Llama 3.2 1B 空壳主干，但它此刻装的还是随机小数。这一章我们把 Meta 开源的 **\`.safetensors\`** 权重文件读进来，按名字把几百张矩阵严丝合缝填进你的每一层模块——**从这一步起，你自己写的代码就真正「活」了。**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Safetensors weight loading and key mapping">
  <defs>
    <marker id="wt-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="164" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="90" y="46" font-weight="600">model.safetensors</text>
    <text x="90" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">HF 键名 + 纯张量二进制</text>
    <path d="M172 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#wt-arr)" />
    <rect x="204" y="18" width="236" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="322" y="46" font-weight="600">键名映射 + 形状核对</text>
    <text x="322" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">layers.0.self_attn.q_proj → blocks.0.attn.q</text>
    <path d="M440 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#wt-arr)" />
    <rect x="472" y="18" width="258" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="601" y="46" font-weight="600">load_state_dict(strict=True)</text>
    <text x="601" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">缺 1 个键或差 1 维立刻报错</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">永远不要用 strict=False 糊弄加载——漏掉一层权重模型会静默吐胡话</text>
  </g>
</svg>
</figure>

### 一、为什么现代权重全换成了 \`.safetensors\`？

早年 PyTorch 用 \`.bin\` / \`.pt\`（底层是 Python \`pickle\`），存在两大隐患：**反序列化时可能执行恶意代码**，且必须把整个文件先拷贝进内存。\`.safetensors\` 头部只存一段纯 JSON 元数据（每个张量的名字、dtype、shape 和字节偏移），后面紧跟原始浮点数组——**零代码执行风险，还支持操作系统 \`mmap\` 零拷贝秒开。**

### 二、HF 键名映射到 \`arche\` 模块的常见对照

| Hugging Face 官方键名 | 对应含义 |
| --- | --- |
| \`model.embed_tokens.weight\` | 词嵌入表（Llama 3.2 1B 同时绑定给 \`lm_head\`） |
| \`model.layers.{i}.input_layernorm.weight\` | 第 \`i\` 层注意力前的 RMSNorm \`γ\` |
| \`model.layers.{i}.self_attn.{q,k,v,o}_proj.weight\` | 第 \`i\` 层 GQA 四个投影矩阵 |
| \`model.layers.{i}.mlp.{gate,up,down}_proj.weight\` | 第 \`i\` 层 SwiGLU 三个矩阵 |
| \`model.norm.weight\` | 最终 RMSNorm \`γ\` |

## 动手

\`\`\`bash
python chapters/01-inference/ep10_load_weights.py
\`\`\`

## 翻车

- **\`Missing key(s): lm_head.weight\`**：Llama 3.2 1B 的权重文件里不单独存 \`lm_head.weight\`，因为它在配置里声明了 \`tie_word_embeddings: true\`，加载后手动把 \`lm_head.weight\` 指向 \`embed_tokens.weight\` 即可。

## 下一章

**文本生成**（\`/cn/generate/\`）：装好真实权重后，写一个自回归循环加上 Temperature / Top-k / Top-p 采样，让你的模型开口说话。

`,
  },
{
    id: 'generate',
    ep: '11',
    title: '文本生成',
    summary: '写通自回归逐词生成循环，手算 Temperature 温度、Top-k 和 Top-p（核采样）如何控制回答的严谨与创意。',
    script: 'chapters/01-inference/ep11_generate.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    markdown: `## 要点

模型前向传播一次，只吐出最后一个位置的 \`128,256\` 个候选词打分（logits）。**文本生成（Decoding / Sampling）** 做的事情非常直白：**按采样规则从中挑出 1 个词拼回句子末尾，再把变长的句子喂回模型猜下一个词**，直到撞上结束符 \`<|eot_id|>\` 或达到最大长度。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Sampling pipeline: logits to temperature, top-k, top-p, and next token">
  <defs>
    <marker id="gen-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="128" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="72" y="46" font-weight="600">原始 Logits</text>
    <text x="72" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[2.0, 1.0, -3.0]</text>
    <path d="M136 53h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#gen-arr)" />
    <rect x="162" y="18" width="142" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="233" y="46" font-weight="600">除以温度 T</text>
    <text x="233" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">T 小更稳 · T 大发散</text>
    <path d="M304 53h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#gen-arr)" />
    <rect x="330" y="18" width="184" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="422" y="46" font-weight="600">Top-k / Top-p 剪尾</text>
    <text x="422" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">砍掉极低概率乱码词</text>
    <path d="M514 53h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#gen-arr)" />
    <rect x="540" y="18" width="190" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="635" y="46" font-weight="600">按概率抽 1 词 → 拼回末尾</text>
    <text x="635" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">遇 EOS 停止</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">每次都选最高分叫贪心解码（Greedy）；适当采样才能写出自然多样的文字</text>
  </g>
</svg>
</figure>

### 一、极小数字手算：温度 \`T\` 怎么改变概率？

假设两个候选词原始分数是 \`[2.0, 1.0]\`：
- **\`T = 1.0\`（原样）**：\`Softmax([2.0, 1.0]) = [73%, 27%]\`；
- **\`T = 0.5\`（降温变严谨）**：先除以 \`0.5\` 变成 \`[4.0, 2.0]\` → \`Softmax = [88%, 12%]\`，第一名优势被急剧拉大；
- **\`T = 2.0\`（升温变发散）**：先除以 \`2.0\` 变成 \`[1.0, 0.5]\` → \`Softmax = [62%, 38%]\`，冷门词获得更多上场机会；
- **\`T → 0\`（贪心 Greedy）**：永远死选 \`argmax\` 第一名（适合写代码、算数学，但写故事容易陷入死循环复读）。

### 二、Top-k 与 Top-p（核采样）：防胡言乱语的安全网

词表有 12 万个词，哪怕最后 10 万个词每个只有 \`0.0001%\` 概率，合起来也有可能被抽中吐出乱码。
- **Top-k（如 \`k = 50\`）**：只保留分数最高的前 50 个词，其余概率清零；
- **Top-p（如 \`p = 0.9\`）**：从高到低累加概率，**刚凑满 90% 就一刀切掉后面的长尾**——模型很有把握时只留 2 个词，不确定时自动放宽到 40 个词，比固定 \`k\` 更聪明。

## 动手

\`\`\`bash
python chapters/01-inference/ep11_generate.py
\`\`\`

## 翻车

- **模型一直重复同一句话停不下来**：贪心解码（\`T=0\`）常见现象，调高 \`temperature=0.7\`、\`top_p=0.9\`，并确认循环里检查了 \`eos_token_id\`。

## 下一章

**HF logits 对齐**（\`/cn/hf-align/\`）：模型能吐英文不代表你的实现没 Bug——下一章拿官方 Transformers 逐位比对 \`logits\`，误差压到小数点后四位。

`,
  },
{
    id: 'hf-align',
    ep: '21',
    title: 'HF logits 对齐',
    summary: '模型能说出流利英语不代表代码没 Bug！拿官方 Transformers 做逐位 logits 数值对齐，专抓静默错误。',
    script: 'chapters/01-inference/ep21_hf_align.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## 要点

手写大模型时最危险的陷阱不是程序崩溃，而是**静默 Bug**——比如 RoPE 奇偶配对写反、RMSNorm 的 \`eps\` 写错、或者 GQA 分组顺序错了。模型依然能吐出看似通顺的英文，但质量早已暗中掉了一大截。业界唯一的黄金验收标准是**差分对齐（Differential Testing）**：把同一串 \`input_ids\` 同时喂给你的 \`arche.Llama\` 和 Hugging Face 官方实现，逐位比对输出 \`logits\` 矩阵的最大绝对误差！

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 120" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Differential logits alignment against Hugging Face Transformers">
  <defs>
    <marker id="al-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="34" width="144" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="82" y="57" font-weight="600">同一组 token IDs</text>
    <text x="82" y="75" font-size="11" fill="var(--ran-color-text-secondary, #666)">eval() · 无 dropout</text>
    <path d="M154 50 L206 32" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#al-arr)" />
    <path d="M154 70 L206 88" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#al-arr)" />
    <rect x="210" y="10" width="210" height="42" rx="8" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="315" y="36" font-weight="600">手写 arche.Llama → logits_a</text>
    <rect x="210" y="68" width="210" height="42" rx="8" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="315" y="94" font-weight="600">官方 HF Transformers → logits_b</text>
    <path d="M420 31 L472 52" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#al-arr)" />
    <path d="M420 89 L472 68" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#al-arr)" />
    <rect x="476" y="28" width="254" height="64" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" />
    <text x="603" y="54" font-weight="600">max(|logits_a - logits_b|)</text>
    <text x="603" y="76" font-size="11" fill="var(--arche-teal, #0f766e)">FP32 &lt; 1e-4 · BF16 &lt; 2e-2 即通过</text>
  </g>
</svg>
</figure>

### 一、如果误差超标，按这 4 步二分定位（5 分钟抓虫）

不要对着最后一层干瞪眼——从第 0 层开始逐层对比隐藏状态 \`h\`：
1. **嵌入层后就不一样**：检查 token ID 是否一致、是否漏加了 BOS 特殊符。
2. **第 0 层注意力后就不一样**：90% 是 **RoPE \`rotate_half\` 配对方式**、**\`rope_theta\` / \`rope_scaling\` 参数**，或 **GQA \`repeat_interleave\` 维度**写错。
3. **第 0 层 FFN 后就不一样**：检查 \`gate_proj\` 和 \`up_proj\` 权重是不是映射反了。
4. **只有最后一步 logits 不一样**：检查是否漏了最终 \`RMSNorm\` 或 \`norm_eps\`（Llama 3.2 是 \`1e-5\`）。

## 动手

\`\`\`bash
python chapters/01-inference/ep21_hf_align.py
\`\`\`

## 翻车

- **同一段代码在 GPU BF16 下误差 \`0.02\` 算失败吗？**：不算！BF16 尾数只有 7 位精度，16 层累加后 \`1e-2\` 级别误差完全正常；想要严格 \`1e-4\` 对齐请在 CPU FP32 下跑差分验证。

## 下一章

**SFT · DPO**（\`/cn/sft-dpo/\`）：主干已经 100% 对齐官方，接下来进入第 2 部分，看看怎么把只会续写的 Base 模型对齐成听话的对话助手。

`,
  },
{
    id: 'kv-cache',
    ep: '12',
    title: 'KV 缓存',
    summary: '为什么不用缓存生成 1,000 字会慢 500 倍？看懂 Prefill/Decode 两阶段与 Llama 3.2 1B 的 KV 显存账。',
    script: 'chapters/01-inference/ep12_kv_cache.py',
    partId: 'infer',
    estimatedMinutes: 15,
    demo: 'kv',
    markdown: `## 要点

在第 11 章的朴素生成循环里，每吐出 1 个新词，我们都把**整段历史从头再算一遍**——生成第 1,000 个词时，前 999 个词的 \`K\` 和 \`V\` 竟然被重复算了 999 次！**KV Cache（键值缓存）** 的想法极朴素：**把算过的所有历史词的 \`K\` 和 \`V\` 存在显存里，下一轮只算最新 1 个词的 \`Q/K/V\`，拼进缓存即可。**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Prefill vs Decode with KV cache">
  <defs>
    <marker id="kv-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="16" width="234" height="74" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="125" y="42" font-weight="600">阶段 1：Prefill（预填充）</text>
    <text x="125" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">一次并行吃完整段 Prompt (T 词)</text>
    <text x="125" y="80" font-size="11" fill="var(--ran-color-text-secondary, #666)">算力密集 · 填满初始 KV 缓存</text>
    <path d="M242 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#kv-arr)" />
    <rect x="274" y="16" width="234" height="74" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="391" y="42" font-weight="600">阶段 2：Decode（逐词解码）</text>
    <text x="391" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">每步只进 1 个新词 (T=1)</text>
    <text x="391" y="80" font-size="11" fill="var(--arche-teal, #0f766e)">只算新 K/V 追加 · 复杂度 O(T²)→O(T)</text>
    <path d="M508 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#kv-arr)" />
    <rect x="540" y="16" width="190" height="74" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="635" y="42" font-weight="600">KV Cache 显存</text>
    <text x="635" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">Llama 3.2 1B (BF16):</text>
    <text x="635" y="80" font-size="11" fill="var(--ran-color-text-secondary, #666)">仅 32 KB / token</text>
    <text x="370" y="114" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Prefill 吃满 GPU 算力（Compute-bound），Decode 瓶颈在显存带宽（Memory-bound）</text>
  </g>
</svg>
</figure>

### 一、手算 Llama 3.2 1B 的 KV Cache 显存账

每多存 1 个 token 需要多少显存？公式非常透明：
\`2 (K 和 V) × 16 层 × 8 个 KV 头 × 64 维 × 2 字节 (BF16) = 32,768 字节 = 32 KB / token\`！
- 4K 上下文：\`4,096 × 32 KB = 128 MB\`；
- 如果当初没有用 GQA（32 个 KV 头），同样长度就要 **512 MB**——这就是 GQA 的真正威力。

### 自测小题（2 分钟核对）

1. 已知 Llama 3.2 1B 每 token 占 \`32 KB\` KV 缓存，一段 \`8,192\` token 的对话需要多少 MB 显存存 KV？
2. Decode 阶段生成第 100 个新词时，喂给 \`RoPE\` 的位置索引 \`start_pos\` 应该是 \`0\` 还是 \`99\`？

<details>
<summary>点击核对答案</summary>

1. \`8,192 × 32 KB = 262,144 KB = 256 MB\`。
2. \`99\`（当前已缓存的历史长度），否则新词位置旋转错位。

</details>

## 动手

\`\`\`bash
python chapters/01-inference/ep12_kv_cache.py
\`\`\`

## 翻车

- **Decode 步忘记传 \`start_pos\` 给 RoPE**：第 50 个生成的词如果按位置 \`0\` 旋转，整个上下文立刻乱套！必须把当前缓存长度作为 \`start_pos\`。

## 下一章

**RoPE 缩放**（\`/cn/rope-scaling/\`）：当对话拉长到 32K 甚至 128K、远超预训练窗口时，怎么调整时钟转速不让模型崩掉。

`,
  },
{
    id: 'rope-scaling',
    ep: '13',
    title: 'RoPE 缩放',
    summary: '8K 训出来的模型为什么一到 32K 就胡言乱语？看懂 Llama 3 分段频率缩放如何保住近邻、拉长远距。',
    script: 'chapters/01-inference/ep13_rope_scaling.py',
    partId: 'infer',
    estimatedMinutes: 14,
    markdown: `## 要点

如果模型预训练时只见过 \`8K\` 长度，推理时突然塞给它 \`32K\`，RoPE 里转速慢的「时针」会转到训练时从未见过的角度区间，注意力瞬间崩盘。**RoPE 缩放（RoPE Scaling）** 通过**只放慢低频长距维度、保留高频近邻维度不变**，把上下文窗口平滑外推到 \`128K\`。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 120" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Llama 3 piecewise RoPE frequency scaling">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="16" width="224" height="74" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="122" y="42" font-weight="600">高频维度（秒针 · 看近邻）</text>
    <text x="122" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">保持原转速不动，短距语法不掉点</text>
    <rect x="256" y="16" width="228" height="74" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="370" y="42" font-weight="600">中频维度（分针 · 过渡带）</text>
    <text x="370" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">平滑线性插值过渡</text>
    <rect x="506" y="16" width="224" height="74" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="618" y="42" font-weight="600">低频维度（时针 · 看远距）</text>
    <text x="618" y="66" font-size="11" fill="var(--arche-teal, #0f766e)">频率除以 factor（如 32）拉长视野</text>
    <text x="370" y="110" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Llama 3.2 1B 官方参数：factor=32, low_freq_factor=1, high_freq_factor=4, orig_max=8192</text>
  </g>
</svg>
</figure>

### 一、为什么不能把所有维度一起除以 32？

早期线性插值（PI）把所有频率一起缩小，结果「秒针」也变慢了 32 倍，模型连紧挨着的前后两个词都分不清！Llama 3 的分段缩放（与 YaRN / NTK-aware 同思想）只拉慢波长超过原窗口的低频维度，兼顾了短文精准度和 128K 长文召回。

## 动手

\`\`\`bash
python chapters/01-inference/ep13_rope_scaling.py
\`\`\`

## 翻车

- **加载 Llama 3.2 权重但忘了开 \`rope_scaling\`**：哪怕在短文本上，低频维度的 \`cos/sin\` 表已经和官方不完全一致，会导致 \`ep21_hf_align\` 误差超标！

## 下一章

**设备 · INT8 · 对话模板**（\`/cn/device-quant-chat/\`）：把模型搬上 GPU/MPS，用 INT8 量化把显存砍半，并套上标准多轮对话模板。

`,
  },
{
    id: 'moe',
    ep: '14',
    title: 'MoE 混合专家',
    summary: '总参数 671B、每词只激活 37B 是怎么做到的？图解路由器 Top-K 选专家、共享专家与负载均衡。',
    script: 'chapters/01-inference/ep14_moe.py',
    partId: 'frontier',
    estimatedMinutes: 16,
    markdown: `## 要点

前面你手写的 Llama 3.2 1B 是**稠密模型（Dense）**：每算一个词，全部 12.4 亿参数都要参与乘法。如果把稠密模型硬撑到 6,000 亿参数，每吐一个字都要算完 6,000 亿次乘法，推理贵到用不起。**MoE（Mixture of Experts，混合专家）** 把每层里那块最胖的 SwiGLU FFN 拆成很多个小专家，配一个极轻量的**路由器（Router）**：**每个词进来只挑得分最高的 Top-K 个专家干活，其余专家全部休眠！**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Sparse Mixture of Experts routing top-2 experts">
  <defs>
    <marker id="moe-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="36" width="110" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="63" y="60" font-weight="600">词向量 x</text>
    <text x="63" y="78" font-size="11" fill="var(--ran-color-text-secondary, #666)">单 token</text>
    <path d="M118 62h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#moe-arr)" />
    <rect x="150" y="36" width="144" height="52" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="222" y="59" font-weight="600">Router 路由打分</text>
    <text x="222" y="77" font-size="11" fill="var(--arche-teal, #0f766e)">Top-2: E1(0.65), E3(0.35)</text>
    <path d="M294 52 L352 24" stroke="var(--arche-teal, #0f766e)" stroke-width="2" marker-end="url(#moe-arr)" />
    <path d="M294 72 L352 96" stroke="var(--arche-teal, #0f766e)" stroke-width="2" marker-end="url(#moe-arr)" />
    <rect x="356" y="8" width="150" height="30" rx="7" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="431" y="27" font-weight="600">Expert 1（激活 ✓）</text>
    <rect x="356" y="44" width="150" height="30" rx="7" fill="none" stroke="var(--ran-color-border, #ccc)" stroke-dasharray="4 3" />
    <text x="431" y="63" fill="var(--ran-color-text-secondary, #888)">Expert 2（休眠）</text>
    <rect x="356" y="80" width="150" height="30" rx="7" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="431" y="99" font-weight="600">Expert 3（激活 ✓）</text>
    <path d="M506 23 L564 54" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" marker-end="url(#moe-arr)" />
    <path d="M506 95 L564 68" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" marker-end="url(#moe-arr)" />
    <rect x="568" y="36" width="162" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="649" y="59" font-weight="600">加权合并输出</text>
    <text x="649" y="77" font-size="11" fill="var(--ran-color-text-secondary, #666)">0.65·E1(x) + 0.35·E3(x)</text>
    <text x="370" y="126" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">大知识容量（总参数大）+ 低推理算力（只算 Top-K 个专家）</text>
  </g>
</svg>
</figure>

### 一、为什么训练 MoE 必须做「负载均衡」？

如果没有约束，路由器很容易偷懒：每次都把所有词派给 Expert 1，导致 Expert 1 累死、其他 7 个专家永远没梯度变成废铁（**路由坍缩 / Routing Collapse**）。工业界通过两种机制解决：
1. **辅助负载均衡损失（Aux Balance Loss）** 或 DeepSeek-V3 的**无辅助损失动态偏置**：谁接活太多就悄悄调低它的路由分；
2. **常驻共享专家（Shared Expert）**：留 1–2 个专家处理所有词共有的基础语法，其余路由专家专攻垂直领域（代码、数学、古文）。

## 动手

\`\`\`bash
python chapters/01-inference/ep14_moe.py
\`\`\`

## 翻车

- **以为 MoE 省显存**：注意！MoE 省的是**每次计算量（FLOPs）**，但全部专家权重依然要常驻显存，显存按**总参数量**算。

## 下一章

**MLA 多头潜在注意力**（\`/cn/mla/\`）：MoE 把计算量打下来了，下一章看 DeepSeek 怎么用低秩压缩把长上下文 KV 缓存再砍 10 倍。

`,
  },
{
    id: 'mla',
    ep: '15',
    title: 'MLA 多头潜在注意力',
    summary: 'GQA 之后 KV 缓存还能再压缩 10 倍？图解 DeepSeek MLA 如何用低秩潜在向量 c_KV 与解耦 RoPE 极致瘦身。',
    script: 'chapters/01-inference/ep15_mla.py',
    partId: 'frontier',
    estimatedMinutes: 16,
    markdown: `## 要点

在第 6 章和第 12 章我们看到，GQA 把 KV 缓存砍掉了 4 倍。但到了 DeepSeek-V3（671B、128K 上下文）这个体量，GQA 的 KV 缓存依然吃掉巨额显存。**MLA（Multi-Head Latent Attention，多头潜在注意力）** 的破局点极巧妙：**不直接存展开后的大 \`K\` 和 \`V\`，而是把它们联合压缩进一个极窄的低秩「潜在向量 \`c_KV\`」存进缓存，算注意力时再临时还原！**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Multi-Head Latent Attention KV compression">
  <defs>
    <marker id="mla-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="128" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="72" y="46" font-weight="600">输入 x</text>
    <text x="72" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">7,168 维</text>
    <path d="M136 53h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#mla-arr)" />
    <rect x="166" y="18" width="212" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="272" y="46" font-weight="600">降维压缩 → 潜在向量 c_KV</text>
    <text x="272" y="68" font-size="11" fill="var(--arche-teal, #0f766e)">仅 512 维 · 缓存只存它！(省 10×+)</text>
    <path d="M378 53h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#mla-arr)" />
    <rect x="408" y="18" width="146" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="481" y="46" font-weight="600">升维还原 K / V</text>
    <text x="481" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">推理时可矩阵吸收</text>
    <path d="M554 53h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#mla-arr)" />
    <rect x="582" y="18" width="148" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="656" y="46" font-weight="600">拼接解耦 RoPE</text>
    <text x="656" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">64 维独立位置通道</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">矩阵吸收技巧：把升维矩阵 W_uk 直接乘进 W_q 里，推理时甚至不用把 K 还原出来！</text>
  </g>
</svg>
</figure>

### 一、为什么还要搞一个「解耦 RoPE（Decoupled RoPE）」？

本来推理时可以通过线性代数结合律 \`(Q W_q)(c_KV W_uk)^T = (Q W_q W_uk^T) c_KV^T\` 把升维矩阵提前吸收掉、完全省去还原 \`K\` 的算力；但如果往 \`K\` 上直接套位置相关的 RoPE 旋转矩阵，结合律就会被打破！DeepSeek 的绝招是**把带位置旋转的那 64 维单独拆成一小条旁路拼接上去**，主内容 \`c_KV\` 照样享受矩阵吸收和 10 倍显存压缩。

## 动手

\`\`\`bash
python chapters/01-inference/ep15_mla.py
\`\`\`

## 翻车

- **缓存时把展开后的 \`K/V\` 存下来了**：那就完全白写 MLA 了——KV Cache 里必须只存压缩态 \`c_KV\` 和那条极小的 \`k_rope\`。

## 下一章

**前沿检查点**（\`/cn/frontier-ckpt/\`）：MoE 和 MLA 的模块结构写好了，下一章看看怎么把 Mixtral / DeepSeek 等开源前沿模型的权重键名严丝合缝映射进来。

`,
  },
{
    id: 'device-quant-chat',
    ep: '16',
    title: '设备 · INT8 · 对话模板',
    summary: '手算对称 INT8 量化怎么把模型体积砍半、看懂 CPU/CUDA/MPS 切换与 Llama 3.2 标准多轮对话模板。',
    script: 'chapters/01-inference/ep16_device_quant_chat.py',
    partId: 'infer',
    estimatedMinutes: 15,
    demo: 'chat',
    markdown: `## 要点

模型能跑出正确结果后，想在普通笔记本上流畅聊天还需要三块拼图：**把张量放到加速设备（CUDA / Apple MPS）**、**用 INT8 权重量化把显存砍半**，以及**套上官方对话模板（Chat Template）**让 Instruct 模型知道谁在说话。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 120" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Symmetric INT8 weight quantization">
  <defs>
    <marker id="q-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="16" width="166" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="91" y="44" font-weight="600">原始 FP16 权重</text>
    <text x="91" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">[-0.50, 0.25, 1.00]</text>
    <path d="M174 52h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#q-arr)" />
    <rect x="204" y="16" width="224" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="316" y="44" font-weight="600">按行量化 (scale = max/127)</text>
    <text x="316" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">int8: [-64, 32, 127] · scale=0.00787</text>
    <path d="M428 52h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#q-arr)" />
    <rect x="458" y="16" width="272" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="594" y="44" font-weight="600">计算前反量化 (q × scale)</text>
    <text x="594" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">[-0.504, 0.252, 1.000] · 显存省 50%!</text>
    <text x="370" y="110" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Decode 阶段瓶颈是读权重带宽：体积砍半往往直接换来近 2 倍吐字提速</text>
  </g>
</svg>
</figure>

### 一、手算一次 INT8 对称量化

给定一行权重 \`[-0.50, 0.25, 1.00]\`：
1. 取绝对值最大值 \`1.00\`，算缩放因子 \`scale = 1.00 / 127 ≈ 0.007874\`；
2. 除以 \`scale\` 四舍五入存成 1 字节整数 \`int8\`：\`[-64, 32, 127]\`（体积比 FP16 省一半，比 FP32 省四分之三！）；
3. 推理时乘回 \`scale\` 得到 \`[-0.504, 0.252, 1.000]\`，误差不到 \`0.4%\`。

### 二、为什么 Instruct 模型必须套对话模板？

对话模型在 SFT 时认的是特殊控制符，而不是纯文本 \`"User:"\`：
\`\`\`text
<|begin_of_text|><|start_header_id|>user<|end_header_id|>
你好<|eot_id|><|start_header_id|>assistant<|end_header_id|>
\`\`\`
漏掉 \`<|eot_id|>\` 或写错 header，Instruct 模型会退化回乱续写。

## 动手

\`\`\`bash
python chapters/01-inference/ep16_device_quant_chat.py
\`\`\`

## 翻车

- **对 RMSNorm 和 Embedding 做粗暴 INT8 量化**：归一化层参数极少但极其敏感，业界只量化大线性层（\`Linear\`）。

## 下一章

**连续批处理**（\`/cn/continuous-batching/\`）：当 100 个用户同时发来长短不一的请求，服务端怎么避免「短请求傻等长请求」。

`,
  },
{
    id: 'continuous-batching',
    ep: '17',
    title: '连续批处理',
    summary: '为什么静态批处理会让短请求傻等长请求？图解迭代级连续批处理如何把线上吞吐拉高数倍。',
    script: 'chapters/01-inference/ep17_continuous_batching.py',
    partId: 'infer',
    estimatedMinutes: 14,
    demo: 'batch',
    markdown: `## 要点

线上服务同时进来 4 个用户请求：用户 A 只要答 5 个字，用户 B 要写 500 字长文。如果用传统的**静态批处理（Static Batching）**，整个 GPU 必须等最慢的 B 全部写完才能放行下一批，A 结束后它的槽位一直在空转烧电！**连续批处理（Continuous / Iteration-level Batching）** 在**每一个吐字步（iteration）结束后**重新调度：只要 A 吐出 \`<EOS>\`，下一步立刻把排队中的 D 塞进空位。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Static vs Continuous batching timeline">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="11.5" fill="var(--ran-color-text, #111)">
    <text x="14" y="22" font-weight="600" fill="var(--ran-color-text-secondary, #555)">静态批处理（槽位 1 完成后干等槽位 2，大量气泡浪费）：</text>
    <rect x="14" y="30" width="160" height="24" rx="5" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="94" y="46" text-anchor="middle">请求 A (短)</text>
    <rect x="178" y="30" width="380" height="24" rx="5" fill="none" stroke="var(--ran-color-border, #ccc)" stroke-dasharray="4 3" />
    <text x="368" y="46" text-anchor="middle" fill="var(--ran-color-text-secondary, #888)">空转等待请求 B 结束……</text>
    <text x="14" y="80" font-weight="600" fill="var(--arche-teal, #0f766e)">连续批处理（A 一结束，下一步立刻插入新请求 D，零空转）：</text>
    <rect x="14" y="88" width="160" height="24" rx="5" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="94" y="104" text-anchor="middle">请求 A (短)</text>
    <rect x="178" y="88" width="210" height="24" rx="5" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 22%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="283" y="104" text-anchor="middle">请求 D 立刻补位</text>
    <rect x="392" y="88" width="330" height="24" rx="5" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="557" y="104" text-anchor="middle">请求 E 无缝接力</text>
  </g>
</svg>
</figure>

### 一、为什么连续批处理能把吞吐拉高 5–10 倍？

Decode 阶段 GPU 主要卡在「从显存把权重读进计算核心」，**算 1 条请求和同时算 16 条请求读的都是同一份权重，耗时几乎一样**！只要用连续批处理把槽位时刻填满，单卡吞吐就能成倍暴涨。这也是 vLLM、SGLang、TensorRT-LLM 的核心引擎调度思想。

## 动手

\`\`\`bash
python chapters/01-inference/ep17_continuous_batching.py
\`\`\`

## 翻车

- **同一批里每条请求历史长度不同**：不能再共享同一个 \`start_pos\`，必须为每条活跃请求独立维护它的 \`seq_len\` 和独立 KV 槽位。

## 下一章

**Paged KV · CUDA Graph**（\`/cn/paged-cuda-graph/\`）：连续批处理让 KV 长度动态伸缩，下一章看怎么用操作系统「分页内存」消灭显存碎片，并用 CUDA Graph 压掉 CPU 启动开销。

`,
  },
{
    id: 'sft-dpo',
    ep: '19',
    title: 'SFT · DPO',
    summary: '为什么预训练完的模型不会好好聊天？看懂 SFT 掩掉提示词、DPO 偏好对比与冻结参考模型如何对齐助手。',
    script: 'chapters/02-training/ep19_sft_dpo.py',
    partId: 'train',
    estimatedMinutes: 18,
    demo: 'train',
    markdown: `## 要点

预训练出来的基座模型（Base Model）只会顺着上文「续写」——你问它「法国首都是哪里？」，它可能会接着续写「德国首都是哪里？意大利首都是哪里？」。**后训练对齐（Post-training Alignment）** 通过两步把它变成真正听话、安全、符合人类偏好的对话助手：**先做 SFT（有监督指令微调）教它怎么答，再做 DPO（直接偏好优化）教它什么是更好的答法。**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Post-training alignment pipeline from Base to SFT to DPO">
  <defs>
    <marker id="sft-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="160" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="88" y="46" font-weight="600">Base 基座模型</text>
    <text x="88" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">懂知识，但只会续写</text>
    <path d="M168 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sft-arr)" />
    <rect x="200" y="18" width="234" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="317" y="46" font-weight="600">1. SFT 指令微调</text>
    <text x="317" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Prompt 标 -100 · 只对回答算 CE</text>
    <path d="M434 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sft-arr)" />
    <rect x="466" y="18" width="264" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="598" y="46" font-weight="600">2. DPO 偏好对齐</text>
    <text x="598" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">拉高好回答 · 压低差回答 · 锚定 ref</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">对齐是在已有知识上「转向」，不是从零发明能力；数据质量远胜盲目多训</text>
  </g>
</svg>
</figure>

### 一、SFT 关键细节：为什么必须把 Prompt 掩掉（Mask Prompt）？

SFT 用的是和预训练完全一样的交叉熵公式，唯一区别是**只对助手回复部分算 loss**：
\`\`\`text
输入序列:  [用户] 法国首都是哪？  [助手] 巴黎。 <EOS>
计算 loss:   ×     ×     ×        ✓     ✓     ✓
\`\`\`
[\`arche/train/sft.py\`](https://github.com/chaxus/arche/blob/main/arche/train/sft.py) 把用户提问对应的标签全设成 \`ignore_index = -100\`——因为我们想教模型**像好示范那样回答问题**，而不是浪费梯度去背诵用户的提问方式。

### 二、DPO 关键细节：用「好/差对比对」替代复杂 RLHF

有些品质（简洁、有礼貌、不编造、拒绝危险请求）很难只靠写一条标准答案说清，但人类很容易判断「回答 A（\`chosen\`）比回答 B（\`rejected\`）更好」。
- **DPO 的直觉**：同时保留一份**冻结不动**的 SFT 副本作为参考模型（\`reference\`）。训练策略模型（\`policy\`）时，提高 \`chosen\` 相对 \`ref\` 的对数概率、压低 \`rejected\` 相对 \`ref\` 的对数概率。
- **为什么必须锚定冻结的 \`ref\` 模型？** 没有 \`ref\` 拉住缰绳，模型会为了无限拉大分数差而崩溃成胡言乱语（Reward Hacking）。超参数 \`β\` 控制缰绳松紧。

## 动手

\`\`\`bash
python chapters/02-training/ep19_sft_dpo.py
\`\`\`

## 翻车

- **SFT 训完发现模型变笨了（对齐税 / 灾难遗忘）**：通常是学习率太大（SFT 学习率应比预训练低 5–10 倍，如 \`1e-5\`）或低质量示范数据过多。
- **DPO 忘记冻结 \`ref\` 权重**：一定要用 \`with torch.no_grad():\` 跑参考模型，否则锚点跟着漂移。

## 下一章

**实战：TXT 切分小模型**（\`/cn/case-txt-toc/\`）：把学到的训练方法落到一个真实的非标文本工程问题上。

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
    demo: 'txt-toc',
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

### 自测小题（2 分钟核对）

1. 为什么切分几万本杂乱 TXT 书籍时，用 161 KB 双向 Encoder 而不是 1B 生成式 Decoder？
2. 如果把同一本书的前 80% 行放训练集、后 20% 行放验证集，评测 F1 虚高 0.99，问题出在哪？

<details>
<summary>点击核对答案</summary>

1. Encoder 一次前向同时给 64 行打分，速度快 50–100×、体积小上千倍，且字符下标由确定性代码追踪绝不幻觉。
2. 数据泄漏：模型背住了这本书的排版风格，遇到从未见过的新书会断崖掉分，必须严格按「书」切分。

</details>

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
    summary: '打通 Mixtral / DeepSeek 等 MoE/MLA 开源权重命名差异，用严格键映射完成存取往返。',
    script: 'chapters/02-training/ep20_frontier_ckpt.py',
    partId: 'frontier',
    estimatedMinutes: 14,
    markdown: `## 要点

纸上写完 MoE 和 MLA 只是半步——真正落地时，每家实验室给专家层起的名字都不一样（比如 Mixtral 叫 \`block_sparse_moe.experts.0.w1\`，而 Qwen/DeepSeek 叫 \`mlp.experts.0.gate_proj\`）。**前沿检查点存取**的核心，就是写一份清晰、零静默容错的**键名映射表（Key Remapper）**，确保每一个专家和潜在投影矩阵都严丝合缝对上号。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 116" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Mixtral to arche expert key mapping">
  <defs>
    <marker id="fc-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="16" width="286" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="153" y="42" font-weight="600">Mixtral 开源权重键名</text>
    <text x="153" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">...experts.{e}.{w1, w2, w3}.weight</text>
    <path d="M296 52h52" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" marker-end="url(#fc-arr)" />
    <text x="322" y="42" font-size="11" fill="var(--arche-teal, #0f766e)">映射</text>
    <rect x="352" y="16" width="378" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="541" y="42" font-weight="600">arche 统一模块键名 (strict=True)</text>
    <text x="541" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">w1→gate_proj · w2→down_proj · w3→up_proj</text>
    <text x="370" y="108" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">缺一个专家键必须立刻报错退出，绝不允许留着随机初始化专家混在推理里</text>
  </g>
</svg>
</figure>

## 动手

\`\`\`bash
python chapters/02-training/ep20_frontier_ckpt.py
\`\`\`

## 翻车

- **\`w1\` / \`w3\` 搞反**：Mixtral 里 \`w1\` 是带 \`SiLU\` 的门控（\`gate_proj\`）、\`w2\` 是降维（\`down_proj\`）、\`w3\` 是内容支路（\`up_proj\`）。

## 下一章

**分片 MoE / MLA**（\`/cn/sharded-frontier/\`）：当单个前沿模型权重高达几百 GB 时，如何通过 \`index.json\` 流式按分片加载而不撑爆内存。

`,
  },
{
    id: 'sharded-frontier',
    ep: '22',
    title: '分片 MoE / MLA',
    summary: '几百 GB 的前沿权重装不进单个文件：看懂 model.safetensors.index.json 与流式分片加载。',
    script: 'chapters/02-training/ep22_sharded_frontier.py',
    partId: 'frontier',
    estimatedMinutes: 14,
    markdown: `## 要点

1B 小模型所有权重加起来只有 ~2.5 GB，塞进单个 \`model.safetensors\` 轻轻松松；但 70B 或 DeepSeek-V3（671B）动辄 **140 GB ~ 700 GB**，既没法单文件传输，也没法一口气全读进内存。工业界统一采用 **分片存储（Sharded Safetensors）**：把权重切成几十个 \`~5 GB\` 的分片文件，再配一份轻量的目录索引 **\`model.safetensors.index.json\`**。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 120" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Sharded safetensors loading via index.json">
  <defs>
    <marker id="sh-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="212" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="114" y="45" font-weight="600">index.json (weight_map)</text>
    <text x="114" y="67" font-size="11" fill="var(--ran-color-text-secondary, #666)">张量名 → 分片文件名</text>
    <path d="M220 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sh-arr)" />
    <rect x="252" y="18" width="212" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="358" y="45" font-weight="600">逐个分片流式加载</text>
    <text x="358" y="67" font-size="11" fill="var(--ran-color-text-secondary, #666)">00001..00064.safetensors</text>
    <path d="M464 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sh-arr)" />
    <rect x="496" y="18" width="234" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="613" y="45" font-weight="600">按需装入目标 GPU / 层</text>
    <text x="613" y="67" font-size="11" fill="var(--ran-color-text-secondary, #666)">读完即释放 · 峰值内存大降</text>
    <text x="370" y="110" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">至此你已走完从第 0 章开机到前沿 MoE/MLA 分片加载的完整大模型工程地图！</text>
  </g>
</svg>
</figure>

### 一、恭喜完结全课！

从第 0 章打开终端，到亲手写出分词、嵌入、预训练、Llama 3.2 1B 主干、SFT/DPO、真实 TXT 小模型实战、KV 缓存 / PagedAttention，再到 MoE / MLA 与分片检查点——你已经打通了现代大语言模型从第一性原理到前沿工程的完整闭环。

## 动手

\`\`\`bash
python chapters/02-training/ep22_sharded_frontier.py
\`\`\`

## 翻车

- **把所有分片先合并成一个超大 \`dict\` 再 \`load_state_dict\`**：会导致主机内存瞬间翻倍 OOM；正确做法是按分片逐个打开、映射、拷贝进目标参数后立即释放句柄。

## 下一章

**回到首页**（\`/cn/\`）：恭喜走完 \`arche\` 全程！建议挑一个你自己的真实数据项目（如第 \`19b\` 章的实战），亲手训出属于你的第一个专用模型。

`,
  },
{
    id: 'paged-cuda-graph',
    ep: '23',
    title: 'Paged KV · CUDA Graph',
    summary: '把操作系统的「虚拟内存分页」搬进 KV 缓存消灭显存碎片，再用 CUDA Graph 压掉 Python 启动开销。',
    script: 'chapters/01-inference/ep23_paged_cuda_graph.py',
    partId: 'infer',
    estimatedMinutes: 16,
    markdown: `## 要点

上一章连续批处理虽然填满了算力，却带来一个显存噩梦：如果给每个请求提前按最大长度 \`4096\` 分配一整块连续 KV 显存，实际只答了 100 字，剩下 **97% 的显存全白白占着茅坑**！现代推理引擎（vLLM / SGLang）靠两项系统级绝招破局：**PagedAttention（分页 KV 池）** 解决显存碎片，**CUDA Graph** 解决单步发射延迟。

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Paged KV cache logical blocks mapped to physical GPU memory pool">
  <defs>
    <marker id="pg-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="184" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="100" y="44" font-weight="600">请求逻辑块</text>
    <text x="100" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[块 0 (16词)] [块 1 (16词)]</text>
    <path d="M192 54h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pg-arr)" />
    <rect x="224" y="18" width="184" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="316" y="44" font-weight="600">页表 (Block Table)</text>
    <text x="316" y="68" font-size="11" fill="var(--arche-teal, #0f766e)">块 0 → 物理 #7 · 块 1 → #2</text>
    <path d="M408 54h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pg-arr)" />
    <rect x="440" y="18" width="290" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="585" y="44" font-weight="600">物理显存块池（无需连续）</text>
    <text x="585" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[#0] [#1] [#2:B1] ... [#7:B0] 按需分配/秒回收</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">借鉴 OS 虚拟内存分页：碎片率从 60%+ 压到 &lt; 4%，还能轻松共享系统提示词前缀</text>
  </g>
</svg>
</figure>

### 一、PagedAttention：按 16-token 小块按需分配

把全局 KV 显存切成统一大小的物理块（每块存 16 个 token）。每个请求只维护一张极小的整数**块表（Block Table）**，写满 16 个字才向空闲池要下一块，请求一结束立刻归还，彻底消灭显存碎片，而且不同请求共用同一段 System Prompt 时直接指向同一批物理块（Prefix Caching）！

### 二、CUDA Graph：把几百次 Python 发射打包成 1 次回放

1B 小模型在高端 GPU 上算一步只要零点几毫秒，结果 CPU 跑 Python 循环发 CUDA 指令的时间比 GPU 真正计算还长！**CUDA Graph** 在预热时把固定 batch 大小的整步计算录制成一张静态执行图，线上推理时 CPU 只需发一条「回放」命令，把内核启动开销压到微秒级。

## 动手

\`\`\`bash
python chapters/01-inference/ep23_paged_cuda_graph.py
\`\`\`

## 翻车

- **在 CUDA Graph 录制期间动态改变张量 shape 或执行 \`if tensor.item()\`**：会导致录制失败；必须使用固定形状的静态缓冲区（padding 到预录桶尺寸，如 \`batch ∈ {1, 2, 4, 8}\`）。

## 下一章

**MoE 混合专家**（\`/cn/moe/\`）：服务加速走完，最后进入第 4 部分「前沿地图」，拆解 DeepSeek / Mixtral 背后的 MoE 与 MLA 架构。

`,
  },

];
