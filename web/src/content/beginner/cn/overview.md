## 要点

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

1. **硬件上为了 GPU 并行**：Python 的普通 `list` 把数据散落在内存各处，CPU 只能用 `for` 循环一个个算。张量把几十万个同类型浮点数紧凑排成一整块连续内存，直接打包丢给显卡里的几千个核心**同一拍算完**，速度快上千倍。
2. **数学上为了统一成矩阵乘法与自动求导**：大语言模型里 90% 以上的运算，剥开外壳后只剩一件事——**矩阵乘法（加权求和）**。把数据装进张量，整批句子的一次计算就能写成一行 `Y = X @ W`，而且 PyTorch 能沿着这行乘法自动反推出每个权重该往哪边微调（反向传播）。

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

那么数学上到底是怎么算的？我们拿一个极小的例子亲手算一遍。假设有 2 个词，每个词只用 3 个特征数表示，拼成输入矩阵 `X`，形状 `(2, 3)`；权重矩阵 `W` 形状 `(3, 2)`，用来把 3 维特征换算成 2 个候选词的打分：

```text
输入 X (2, 3)            权重 W (3, 2)           输出 Y = X @ W (2, 2)
第1词: [1, 0, 2]    ×    [[ 2,  1],       =     第1词打分: [4, 7]
第2词: [0, 3, 1]          [ 0, -1],             第2词打分: [1, 0]
                          [ 1,  3]]
```

里面的每一个输出数字，都是**拿左边一行、右边一列，对应相乘再相加**（数学上叫点积，作用是衡量两串数字的匹配程度，或者给特征做加权组合）：

- 第 1 词的第 1 个分数：`1×2 + 0×0 + 2×1 = 4`
- 第 1 词的第 2 个分数：`1×1 + 0×(-1) + 2×3 = 7`
- 第 2 词的第 1 个分数：`0×2 + 3×0 + 1×1 = 1`
- 第 2 词的第 2 个分数：`0×1 + 3×(-1) + 1×3 = 0`

你会发现一个极其有用的形状规律：**`(..., M, K) @ (K, N) → (..., M, N)`**，中间相同的维度 `K` 乘完相加后会消掉，只留下两头。真正在 Llama 3.2 1B 里，最后一步给词典打分就是 `(2, 5, 2048) @ (2048, 128256) → (2, 5, 128256)`——算术原理和上面 `1×2 + 0×0 + 2×1 = 4` **完全一样**，只是把规模放大了上千倍。想从几何直觉系统补一遍向量、点积、非方阵和仿射变换，可以顺手看延伸笔记 [线性代数：从几何直觉到大模型矩阵乘法](https://chaxus.com/cn/notes/math/linear_algebra/)。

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

- **为什么要有第 1 步（切词编号）？** 计算机和矩阵乘法只能算数字，不能直接算汉字，所以必须先用词典把文字切成整数 ID，2 句 × 5 词得到 `(2, 5)`。
- **为什么不能直接拿编号算，非要第 2 步（查词典向量）？** 因为编号大小没有语义——编号 200 的「猫」并不比编号 100 的「狗」大两倍。查表把每个编号换成 **2,048 个小数**，相当于把词放到一个 2,048 维空间里，意思相近的词坐标自然靠得近，形状变成 `(2, 5, 2048)`。
- **为什么查完表还不够，非要第 3 步（16 层加工车间）？** 查表时「苹果手机」和「吃苹果」查出来的「苹果」是同一个静态向量。只有经过多层 `TransformerBlock`——每层先通过**注意力**让词互相看上下文、再通过**前馈网络**把信息加工提炼——每个词的向量才会带上当前语境的准确含义。浅层通常先认词组和语法，深层再做整句逻辑与推理。
- **为什么第 4 步就能吐出下一个字？** 经过 16 层加工后，把最后一个词的 2,048 维向量，和词典里 128,256 个词的向量各做一次点积（矩阵乘法），算出来的 128,256 个分数就是每个候选词的匹配度，最高分（如「好」）胜出。

至于每层里那几个常见缩写（`RMSNorm`、`RoPE`、`GQA`、`SwiGLU`），本章先当成 4 个黑盒零件即可，后面第 4–7 章会一章拆一个。

### 为什么 `config.py` 里的尺寸是这些数字？

右侧打开的 [arche/config.py](https://github.com/chaxus/arche/blob/main/arche/config.py) 里没有任何复杂算法，它就是上面这套流水线的**尺寸规格表**。眼下只需先认准 4 个核心数字，顺便理解业界为什么这样权衡：

| 配置字段 | Llama 3.2 1B | Llama 3.2 3B | 含义与为什么选这个量级 |
| --- | --- | --- | --- |
| `vocab_size` | `128,256` | `128,256` | 词典大小。早年 GPT-2 只有 5 万；放大到 12.8 万后，中文、英文和代码切出来的词更少，推理更快 |
| `embed_dim` | `2,048` | `3,072` | 每个词用多少个数描述。太小装不下复杂语义，太大计算量按平方暴涨，1B 模型在 2,048 附近最均衡 |
| `num_layers` | `16` | `28` | 加工车间叠多少层。只加宽不加深很难做多步推理，缩放定律（第 18d 章）表明深度和宽度要同步增长 |
| `max_seq_len` | `131,072` | `131,072` | 一次最多能处理多长的上下文（约 128K 个 token） |

`config.py` 里剩下的几个字段（`num_heads`、`num_kv_heads`、`intermediate_dim`、`rope_theta`）分别控制注意力分组、前馈宽度和位置编码参数，等学到第 5、6、7 章再回头对照即可。

### 顺手算清：为什么叫「1B 模型」，权重为什么约 2.5 GB？

所谓「参数」，就是前面矩阵乘法里全部可调节的权重小数 `W`。对照上面的尺寸表，用小学乘法就能算清账本：

- **词典查表**：`128,256 个词 × 每词 2,048 个小数 ≈ 2.6 亿`（最后一步打分直接复用这张表，不用存两份）。
- **16 层加工车间**：每一层大概有 `6,080 万` 个小数（约 1,050 万用来看上下文，约 5,030 万用来做独立加工），16 层合起来约 `9.7 亿`。
- **总计**：`2.6 亿 + 9.7 亿 ≈ 12.4 亿` 个小数（英文 `1.24 Billion`，简称 **1B**）。
- **占多少空间**：主流模型用 **2 字节**存一个小数（`BF16` 半精度），`12.4 亿 × 2 字节 ≈ 2.47 GB`，普通笔记本内存就能轻松装下。

## 动手

在终端运行本章脚本，亲眼打印出 `llama32_1b()` 与 `llama32_3b()` 的配置清单（这一步只打印数字，还不是聊天）：

```bash
uv run python chapters/01-inference/ep01_overview.py
```

用 `venv + pip` 的读者先激活 `.venv`，再运行 `python chapters/01-inference/ep01_overview.py`。同时可以跑一次配置测试，确认所有尺寸约束全部通过：

```bash
uv run pytest tests/test_config.py -q
```

## 下一章

进入 [分词器](/cn/tokenizer/)，亲手把一段真实文字切成上面第一步里的整数编号。
