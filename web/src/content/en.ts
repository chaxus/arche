import type { Chapter } from './types';
import { PART0_EN } from './part0';

export const CHAPTERS_EN: Chapter[] = [
  ...PART0_EN,
{
    id: 'overview',
    ep: '01',
    title: 'Overview',
    summary: 'Course map: Llama 3.2 ~1B spine from tables through frontier.',
    script: 'chapters/01-inference/ep01_overview.py',
    partId: 'trunk',
    estimatedMinutes: 12,
    markdown: `## Idea

Part 0 gave you the big-picture map; this chapter steps inside the model. Before writing any neural-network code, let us clear up the three root questions that make LLMs feel mysterious: **which papers this architecture came from**, **why tensors and matrix multiplication are used**, and **why Llama 3.2 1B has these exact dimensions**.

### Where this architecture came from (3 landmark papers)

Modern LLMs did not appear out of thin air. They sit on three key papers and engineering milestones:

| Year | Landmark paper / model | Bottleneck it solved | What stayed in today's code |
| --- | --- | --- | --- |
| 2017 | **Attention Is All You Need** (Google, Vaswani et al.) | Earlier RNNs read one word at a time, could not run in parallel, and forgot long context | Introduced the **Transformer**: self-attention lets all tokens look at each other in parallel on GPUs |
| 2018 | **GPT-1** (OpenAI, Radford et al.) | The 2017 Transformer had both an encoder and a decoder, built mainly for translation | Showed a **decoder-only** stack trained solely on next-token prediction handles almost any text task |
| 2023–2024 | **LLaMA / Llama 2 / Llama 3.2** (Meta) | Vanilla Transformers were memory-heavy at long context and fragile at scale | Standardized the modern dense backbone: **RMSNorm + RoPE + GQA + SwiGLU** |

Llama 3.2 1B is a clean snapshot of that lineage: the 2017 self-attention idea, the 2018 decoder-only layout, and the 2023–2024 engineering upgrades shared across almost every open model today.

### Why Tensors, and what math actually happens?

Beginners often wonder: Python already has numbers and lists, so why invent something called a **Tensor**?

There are two concrete reasons—one hardware, one math:

1. **Hardware parallelism on GPUs**: A Python \`list\` scatters objects across memory, forcing the CPU to loop over them one by one. A Tensor packs thousands of floats of the same type into one contiguous block of memory so a GPU's thousands of cores can compute them **in a single parallel step**, often 1,000× faster.
2. **One unified math operation + automatic differentiation**: Strip away the jargon and over 90% of an LLM is a single linear-algebra operation—**matrix multiplication (weighted sums)**. Packing data into tensors turns an entire batch of sentences into one line, \`Y = X @ W\`, and lets PyTorch automatically compute gradients for every weight during training.

Visually, a Tensor is just a **multi-dimensional array with a fixed shape**:

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 144" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Tensor dimensions from 0D scalar to 3D tensor">
  <g font-family="var(--ran-font-family)" font-size="12" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="14" width="132" height="86" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="74" y="34" font-weight="600">0D Scalar</text>
    <rect x="52" y="48" width="44" height="32" rx="6" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <text x="74" y="69" font-family="var(--ran-font-mono)">87</text>
    <text x="74" y="120" font-size="11.5" fill="var(--ran-color-text-secondary)">one number</text>
    <rect x="160" y="14" width="164" height="86" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="242" y="34" font-weight="600">1D Vector</text>
    <rect x="182" y="48" width="40" height="32" rx="4" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="222" y="48" width="40" height="32" rx="4" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="262" y="48" width="40" height="32" rx="4" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <text x="202" y="69" font-family="var(--ran-font-mono)">1</text>
    <text x="242" y="69" font-family="var(--ran-font-mono)">2</text>
    <text x="282" y="69" font-family="var(--ran-font-mono)">3</text>
    <text x="242" y="120" font-size="11.5" fill="var(--ran-color-text-secondary)">one row, e.g. 1 sentence</text>
    <rect x="344" y="14" width="184" height="86" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="436" y="34" font-weight="600">2D Matrix</text>
    <rect x="376" y="46" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="416" y="46" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="456" y="46" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="376" y="68" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="416" y="68" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <rect x="456" y="68" width="40" height="22" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <text x="436" y="61" font-family="var(--ran-font-mono)" font-size="11">row 0: [1, 2, 3]</text>
    <text x="436" y="83" font-family="var(--ran-font-mono)" font-size="11">row 1: [4, 5, 6]</text>
    <text x="436" y="120" font-size="11.5" fill="var(--ran-color-text-secondary)">table (B, T): batch × len</text>
    <rect x="548" y="14" width="204" height="86" rx="8" fill="color-mix(in srgb, var(--arche-teal) 12%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="650" y="34" font-weight="600">3D Tensor (LLM core)</text>
    <rect x="588" y="54" width="108" height="36" rx="4" fill="var(--arche-paper)" stroke="var(--ran-color-border)" />
    <rect x="598" y="46" width="108" height="36" rx="4" fill="var(--arche-paper)" stroke="var(--arche-teal)" />
    <text x="652" y="68" font-family="var(--ran-font-mono)" font-size="11.5">(B, T, D)</text>
    <text x="650" y="120" font-size="11.5" fill="var(--ran-color-text-secondary)">batch × tokens × features</text>
  </g>
</svg>
</figure>

Let us compute one tiny matrix multiplication by hand. Suppose we have 2 tokens with 3 features each—an input matrix \`X\` of shape \`(2, 3)\`—and a weight matrix \`W\` of shape \`(3, 2)\` that converts those 3 features into scores for 2 candidate words:

\`\`\`text
Input X (2, 3)            Weight W (3, 2)         Output Y = X @ W (2, 2)
token 1: [1, 0, 2]   ×    [[ 2,  1],       =      token 1 scores: [4, 7]
token 2: [0, 3, 1]         [ 0, -1],              token 2 scores: [1, 0]
                           [ 1,  3]]
\`\`\`

Every output number is a **dot product**: multiply a row on the left by a column on the right, element by element, and sum them up (measuring how closely two vectors align, or taking a weighted sum of features):

- Token 1, score 1: \`1×2 + 0×0 + 2×1 = 4\`
- Token 1, score 2: \`1×1 + 0×(-1) + 2×3 = 7\`
- Token 2, score 1: \`0×2 + 3×0 + 1×1 = 1\`
- Token 2, score 2: \`0×1 + 3×(-1) + 1×3 = 0\`

Notice the shape rule: **\`(..., M, K) @ (K, N) → (..., M, N)\`**—the matching inner dimension \`K\` collapses when multiplied and summed, leaving the outer dimensions. In Llama 3.2 1B, the final scoring step is \`(2, 5, 2048) @ (2048, 128256) → (2, 5, 128256)\`: the exact same arithmetic as \`1×2 + 0×0 + 2×1 = 4\`, just scaled up a thousandfold. For a geometric refresher on vectors, dot products, non-square matrices, and affine layers, see [Linear algebra: from geometric intuition to LLM matrix math](https://chaxus.com/notes/math/linear_algebra/).

### Why these 4 stages exist (tracing one sentence)

Feed 2 sentences of 5 tokens each into the model. Every stage exists to solve a specific problem left by the stage before it:

<figure style="overflow-x:auto;margin:1.25em 0">
<svg viewBox="0 0 760 138" style="width:100%;min-width:600px;height:auto;display:block" role="img" aria-label="Llama 3.2 1B four-stage pipeline">
  <defs>
    <marker id="arr-ov-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--arche-teal)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family)" font-size="12.5" fill="var(--ran-color-text)" text-anchor="middle">
    <rect x="8" y="18" width="128" height="66" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="72" y="40" font-weight="600">1. Token IDs</text>
    <text x="72" y="58" font-size="11" fill="var(--ran-color-text-secondary)">2 sentences × 5</text>
    <text x="72" y="74" font-family="var(--ran-font-mono)" font-size="11" fill="var(--arche-teal)">(2, 5)</text>
    <rect x="164" y="18" width="144" height="66" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="236" y="40" font-weight="600">2. Table Lookup</text>
    <text x="236" y="58" font-size="11" fill="var(--ran-color-text-secondary)">2,048 floats / token</text>
    <text x="236" y="74" font-family="var(--ran-font-mono)" font-size="11" fill="var(--arche-teal)">(2, 5, 2048)</text>
    <rect x="336" y="12" width="224" height="78" rx="10" fill="color-mix(in srgb, var(--arche-teal) 14%, var(--arche-paper))" stroke="var(--arche-teal)" />
    <text x="448" y="34" font-weight="600">3. 16 Processing Layers</text>
    <text x="448" y="52" font-size="11" fill="var(--ran-color-text-secondary)">1) Read context (Attn) → 2) Think (FFN)</text>
    <text x="448" y="72" font-family="var(--ran-font-mono)" font-size="11" fill="var(--arche-teal)">always (2, 5, 2048) in &amp; out</text>
    <rect x="588" y="18" width="164" height="66" rx="8" fill="var(--arche-paper-deep)" stroke="var(--ran-color-border)" />
    <text x="670" y="40" font-weight="600">4. Score Vocab</text>
    <text x="670" y="58" font-size="11" fill="var(--ran-color-text-secondary)">128,256 candidates</text>
    <text x="670" y="74" font-family="var(--ran-font-mono)" font-size="11" fill="var(--arche-teal)">(2, 5, 128256)</text>
  </g>
  <g fill="none" stroke="var(--arche-teal)" stroke-width="1.6" marker-end="url(#arr-ov-en)">
    <path d="M136 51h24" />
    <path d="M308 51h24" />
    <path d="M560 51h24" />
  </g>
  <text x="380" y="118" font-family="var(--ran-font-family)" font-size="12" fill="var(--ran-color-text-secondary)" text-anchor="middle">Take the 128,256 scores at the last token, pick the winner (e.g. "great"), append it, and repeat</text>
</svg>
</figure>

- **Why Step 1 (Token IDs)?** Matrix multiplication only operates on numbers, not raw characters, so text is split into integer IDs: 2 sentences × 5 tokens gives \`(2, 5)\`.
- **Why Step 2 (Table lookup instead of raw IDs)?** Raw IDs carry fake numeric order—"cat" (ID 200) is not twice "dog" (ID 100). Replacing each ID with **2,048 floats** places every token as a point in 2,048-D space where related words live near each other, yielding \`(2, 5, 2048)\`.
- **Why Step 3 (16 processing layers)?** Out of the table, "bank" in "river bank" and "bank account" has the exact same vector. Stacking 16 \`TransformerBlock\` layers—each letting tokens **look at context** (attention) and then **process features** (feed-forward)—refines every token's vector from local phrases in early layers to sentence-level reasoning in deep layers.
- **Why Step 4 (Vocab scoring)?** Taking the dot product of the final 2,048-D vector against all 128,256 vocabulary vectors yields one score per candidate word; the highest score wins.

Treat the acronyms inside each block (\`RMSNorm\`, \`RoPE\`, \`GQA\`, \`SwiGLU\`) as four black-box parts for now; Chapters 4–7 open and build them one by one.

### Why \`config.py\` has these exact numbers

[arche/config.py](https://github.com/chaxus/arche/blob/main/arche/config.py) on the right is just the **size spec** for the pipeline above. Focus on these four numbers first—and notice the engineering tradeoffs behind them:

| Field | Llama 3.2 1B | Llama 3.2 3B | Meaning & why this size |
| --- | --- | --- | --- |
| \`vocab_size\` | \`128,256\` | \`128,256\` | Vocabulary size. Expanded from GPT-2's 50K so multilingual text and code split into fewer tokens and run faster |
| \`embed_dim\` | \`2,048\` | \`3,072\` | Floats per token. Too small cannot hold rich semantics; too large explodes compute quadratically; 2,048 is the 1B sweet spot |
| \`num_layers\` | \`16\` | \`28\` | Stacked processing layers. Wider alone hurts multi-step reasoning; scaling laws (Ch. 18d) grow depth and width together |
| \`max_seq_len\` | \`131,072\` | \`131,072\` | Maximum context length in tokens (~128K) |

The remaining fields (\`num_heads\`, \`num_kv_heads\`, \`intermediate_dim\`, \`rope_theta\`) tune attention grouping, feed-forward width, and position encoding; revisit them in Chapters 5–7.

### Why "1B" and why ~2.5 GB?

"Parameters" are simply all the tunable floats inside those weight matrices \`W\`. Grade-school multiplication verifies the headline size:

- **Vocabulary table**: \`128,256 words × 2,048 floats ≈ 263M\` (reused by the final scoring step, not stored twice).
- **16 processing layers**: Each layer holds ~\`60.8M\` floats (~10.5M for reading context + ~50.3M for independent processing), totaling ~\`973M\`.
- **Total**: \`263M + 973M ≈ 1.24B\` parameters—hence **"1B model"**.
- **Memory footprint**: At **2 bytes** per float (\`BF16\`), \`1.24B × 2 bytes ≈ 2.47 GB\`, small enough for an everyday laptop.

## Run

Print the full \`llama32_1b()\` and \`llama32_3b()\` config specs in your terminal (this prints sizes only—no chat yet):

\`\`\`bash
uv run python chapters/01-inference/ep01_overview.py
\`\`\`

If you used \`venv + pip\`, activate \`.venv\` first and run \`python chapters/01-inference/ep01_overview.py\`. You can also run the config unit tests to verify every dimension check passes:

\`\`\`bash
uv run pytest tests/test_config.py -q
\`\`\`

## Next

Move on to [Tokenizer](/tokenizer/) to split real text into the integer IDs from Step 1.

`,
  },
{
    id: 'tokenizer',
    ep: '02',
    title: 'Tokenizer',
    summary: 'Why text must be cut into subwords, a hand-worked BPE merge walkthrough, UTF-8 byte fallback, tradeoffs, and what open models ship.',
    script: 'chapters/01-inference/ep02_tokenizer.py',
    partId: 'trunk',
    estimatedMinutes: 22,
    demo: 'tokenizer',
    markdown: `## Idea

Computers only compute on numbers, not raw characters. A **tokenizer** is the very first gate of an LLM: it slices any text into pieces (**tokens**) and maps each piece to a fixed integer ID using a **vocabulary table**. When the model outputs new integer IDs, the **exact same table** decodes them back into readable text.

When building a model from scratch, the tokenizer is the **first foundation you freeze**—embedding row count, output head width, and effective context length are all locked to this integer ID space.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 126" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Tokenizer encode and decode pipeline">
  <defs>
    <marker id="tok-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="122" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="69" y="47" font-weight="600">Raw text</text>
    <text x="69" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">"I love AI"</text>
    <path d="M130 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#tok-arr-en)" />
    <rect x="156" y="18" width="146" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="229" y="47" font-weight="600">Subword cut (BPE)</text>
    <text x="229" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">["I", " love", " AI"]</text>
    <path d="M302 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#tok-arr-en)" />
    <rect x="328" y="18" width="146" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="401" y="47" font-weight="600">Integer IDs</text>
    <text x="401" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">[40, 3021, 15592]</text>
    <path d="M474 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#tok-arr-en)" />
    <rect x="500" y="18" width="102" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="551" y="47" font-weight="600">Embed + Trunk</text>
    <text x="551" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">Predict next ID</text>
    <path d="M602 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#tok-arr-en)" />
    <rect x="628" y="18" width="104" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="680" y="47" font-weight="600">Same table decode</text>
    <text x="680" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">Back to text</text>
    <text x="370" y="114" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">encode turns text into integers; decode turns integers back—both must lock to the same table</text>
  </g>
</svg>
</figure>

### 1. Why not split by single characters or whole words?

Both extremes fail quickly in practice:

| Strategy | Example (\`"unbelievable"\`) | Fatal flaw |
| --- | --- | --- |
| **By character / byte** | \`['u','n','b','e','l','i','e','v','a','b','l','e']\` (12 tokens) | Tiny vocab (256 bytes), but **sequences explode in length**—attention scales quadratically and wastes context just spelling words. |
| **By whole word** | \`['unbelievable']\` (1 token) | Short sequences, but **infinite vocab**: plurals, typos, camelCase code (\`getUserById\`), and new slang overflow into \`<UNK>\` (unknown), blinding the model. |
| **Subwords (Byte BPE)** | \`['un', 'believ', 'able']\` (3 tokens) | **Sweet spot**: common words stay whole, rare words and code split into reusable stems, and **256 UTF-8 base bytes** guarantee zero \`<UNK>\` for any language or emoji. |

This also explains a famous real-world quirk: **why do LLMs struggle to count the \`r\`s in \`"strawberry"\`?** Because the tokenizer slices it into \`["str", "aw", "berry"]\`—the model sees three opaque integer IDs rather than individual letters.

### 2. Hand-worked example: how Byte BPE grows a vocabulary

**Byte Pair Encoding (BPE)** is simple enough to run by hand: **start from the 256 raw UTF-8 bytes, repeatedly find the most frequent adjacent pair in the corpus, merge it into a new token ID, and stop at your target vocab size.**

Try a tiny corpus \`"aaabdaaabac"\`:

1. **Initial sequence** (length 11): \`a a a b d a a a b a c\`
2. **Merge 1**: \`(a, a)\` appears most (4×) → mint new ID **\`X = "aa"\`** → **\`X a b d X a b a c\`** (length 9).
3. **Merge 2**: \`(X, a)\` appears 2× → mint **\`Y = "Xa" = "aaa"\`** → **\`Y b d Y b a c\`** (length 7).
4. **Merge 3**: \`(Y, b)\` appears 2× → mint **\`Z = "Yb" = "aaab"\`** → **\`Z d Z a c\`** (length 5).

Three merges compress length from 11 to 5, and expanding \`Z → Yb → Xab → aaab\` recovers the original string **losslessly**.

Why does **UTF-8 byte fallback** matter for multilingual text? An ASCII letter takes 1 UTF-8 byte, whereas a Chinese character like \`"猫"\` takes **3 bytes** (\`[231, 140, 171]\`). If Chinese is underrepresented in the tokenizer corpus, those 3 bytes never merge into one token—so a single Chinese character costs 2–3 tokens, making non-English text slower and more expensive.

### 3. Seven steps to build a production vocabulary from zero

| Step | What you do | What it controls |
| --- | --- | --- |
| **1. Corpus mix** | Balance English, CJK, code, math, web text | Which pieces merge and which languages compress well |
| **2. Pretokenizer regex** | Split spaces, digits, punctuation, CJK boundaries first | Prevents \`"cat."\` and \`"cat?"\` from colliding; keeps digits clean for math |
| **3. 256-byte base** | Seed vocab with UTF-8 bytes \`0..255\` | 100% coverage, reversible, zero \`<UNK>\` |
| **4. BPE merges** | Merge top adjacent pairs up to target \`vocab_size\` (e.g. 128K) | Compression ratio and sequence length |
| **5. Special tokens** | Append control IDs (\`<|begin_of_text|>\`, \`<|eot_id|>\`, tool tags) | Unforgeable boundaries for system/user/assistant turns and tool calls |
| **6. Freeze & version** | Save \`tokenizer.json\` + merges and lock the version | All downstream IDs lock here |
| **7. Embed & pretrain** | Build embedding table of size \`vocab_size\` and train | **Swapping tables mid-way ≈ trashing embeddings & retraining** |

### 4. Judging and improving a tokenizer

**Four non-negotiables**: **reversible** (encode → decode recovers text), **full coverage** (no \`<UNK>\`), **deterministic**, and **identical across pretrain, fine-tune, and inference**.

Beyond that, every design is a **tradeoff**:
- **Compression / fertility** (pieces per word): fewer tokens mean longer effective context and lower cost.
- **Language parity**: equivalent sentences across languages should not blow up in token count.
- **Structure preservation**: 4-space code indents, JSON punctuation, and digit grouping matter hugely for code and tool use.
- **Vocab size \`V\`**: typically \`32K–200K\`. Larger \`V\` shortens sequences, but **embedding and LM-head params scale as \`V × D\`** (in Llama 3.2 1B, \`128,256 × 2,048\` is 262M params—over a quarter of the entire model!).

| Improvement lever | How | Whole-model impact |
| --- | --- | --- |
| **Adjust corpus mix** | Add more code / CJK / math | Better fertility in target domains; slight shift elsewhere |
| **Tune pretokenizer regex** | Protect indents, digits, CJK boundaries | Often beats blindly growing \`V\` |
| **Append special tokens** | Add at table tail without shifting old IDs | Expand embedding rows and continue training |
| **Swap algorithm / re-index** | BPE ↔ Unigram or fresh retrain | **Old weights break completely**; rebuild embeds & retrain |

### 5. What open models ship

| Model family | Engine & size | Notes |
| --- | --- | --- |
| **Llama 3 / 3.2** | Byte BPE (tiktoken-style), **128K+** | **Course running example**; 4× larger than Llama 2 (32K) for better multilingual & code compression |
| **GPT-4 / GPT-4o** | \`cl100k\` (~100K) → \`o200k\` (~200K) | Doubled vocab across generations for non-English efficiency; incompatible across tables |
| **Qwen 2.5 / 3** | Byte BPE, **~152K** | Strong Chinese/code compression + rich chat/tool specials |
| **DeepSeek-V3** | Byte BPE, **~128K** | Tuned pretokenizer and multilingual corpus balance |
| **Kimi K2** | tiktoken-style, **~163K** | Han-friendlier pretokenizer regex |
| **Legacy BERT / SentencePiece** | WordPiece / Unigram | Encoder-era or multilingual stacks; incompatible with decoder BPE |

### 6. In this course

Two companion scripts:
1. **Grow a tiny BPE table offline**: \`chapters/01-inference/ep02_teach_bpe.py\` (core in \`arche/teach_bpe.py\`), printing every merge step live.
2. **Inspect the official Llama 3.2 tokenizer**: \`chapters/01-inference/ep02_tokenizer.py\`.

\`\`\`python
from arche.tokenizer import load_tokenizer
tok = load_tokenizer()
ids = tok.encode("The cat sat on the mat.")
print(ids, "->", tok.decode(ids))
\`\`\`

### Quick self-check

1. On corpus \`"ababa"\`, which adjacent pair occurs most in Merge 1, and what length does the sequence shrink to?
2. For Llama 3.2 1B (\`V = 128,256\`, \`D = 2,048\`), how many parameters live in the embedding table alone?

<details>
<summary>Show answers</summary>

1. \`(a, b)\` and \`(b, a)\` tie at 2×; merging \`X = "ab"\` shrinks length from 5 to 3 (\`X X a\`).
2. \`128,256 × 2,048 ≈ 263M\` params (21.3% of the 1.24B model).

</details>

## Run

Run the zero-network teaching BPE first:

\`\`\`bash
python chapters/01-inference/ep02_teach_bpe.py
\`\`\`

Then try the official Llama 3.2 tokenizer (requires accepting the Llama 3.2 license on Hugging Face):

\`\`\`bash
huggingface-cli login
python chapters/01-inference/ep02_tokenizer.py
\`\`\`

Optional mirror: \`export HF_ENDPOINT=https://hf-mirror.com\`

## Fix

- **401 / 403 on \`ep02_tokenizer.py\`**: accept the Llama 3.2 license on Hugging Face and run \`huggingface-cli login\`. \`ep02_teach_bpe.py\` needs no network.
- **Shape mismatch after changing \`vocab_size\`**: checkpoint embedding rows are locked to the exact official vocabulary size.

## Next

**Embedding** (\`/embedding/\`): once the vocabulary is frozen and text becomes integer IDs, how the model turns each integer into a high-dimensional float vector.

`,
  },
{
    id: 'embedding',
    ep: '03',
    title: 'Embedding',
    summary: 'Why raw token IDs cannot enter a linear layer, a tiny table-lookup walkthrough, tied weights, and VRAM math.',
    script: 'chapters/01-inference/ep03_embedding.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    demo: 'embedding',
    markdown: `## Idea

In the previous chapter, the tokenizer turned text into integer IDs (\`"cat" → 37046\`, \`"dog" → 54026\`). The **embedding layer** does something surprisingly simple: it holds a large float lookup table and fetches row \`id\` for each integer, turning meaningless IDs into geometric **word vectors**.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Embedding table lookup from token IDs to dense vectors">
  <defs>
    <marker id="emb-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="20" width="146" height="76" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="83" y="48" font-weight="600">Token IDs (B, T)</text>
    <text x="83" y="72" font-size="11" fill="var(--ran-color-text-secondary, #666)">[2, 0, 4]</text>
    <path d="M156 58h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#emb-arr-en)" />
    <rect x="188" y="14" width="236" height="88" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="306" y="42" font-weight="600">Embedding Table W (V × D)</text>
    <text x="306" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">row 0: [ 0.1, -0.4,  0.8]</text>
    <text x="306" y="82" font-size="11" fill="var(--ran-color-text-secondary, #666)">row 2: [ 0.7,  0.2, -0.1] ...</text>
    <path d="M424 58h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#emb-arr-en)" />
    <rect x="456" y="20" width="272" height="76" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="592" y="48" font-weight="600">Output Tensor (B, T, D)</text>
    <text x="592" y="72" font-size="11" fill="var(--ran-color-text-secondary, #666)">[[0.7,0.2,-0.1], [0.1,-0.4,0.8], ...]</text>
    <text x="370" y="120" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">nn.Embedding is literally array indexing W[ids]—no matrix multiply, just row lookup</text>
  </g>
</svg>
</figure>

### 1. Why not feed integer IDs straight into a neural net?

If you pass \`"dog = 100"\`, \`"table = 150"\`, \`"cat = 200"\` as raw numbers into a linear layer, the math implies \`"cat"\` is twice \`"dog"\` and \`"table"\` sits halfway between them. Token IDs are **house numbers**, not quantities.

Looking up each ID in an embedding table turns every token into a point in high-dimensional space (\`2,048\` floats in Llama 3.2 1B). During pretraining, **related words naturally cluster together**, letting downstream dot products measure true semantic similarity.

### 2. Hand-worked tiny lookup

Suppose \`V = 5\` tokens and \`D = 3\` dimensions:

| Row (Token ID) | Vector (3 floats) |
| --- | --- |
| \`0\` (\`"sky"\`) | \`[ 0.1, -0.4,  0.8]\` |
| \`1\` (\`"blue"\`) | \`[-0.2,  0.5,  0.3]\` |
| \`2\` (\`"the"\`) | \`[ 0.7,  0.2, -0.1]\` |
| \`3\` (\`"is"\`) | \`[ 0.0,  0.9, -0.5]\` |
| \`4\` (\`"clear"\`) | \`[ 0.6,  0.6,  0.2]\` |

For \`ids = [2, 0, 4]\`, lookup simply stacks rows 2, 0, and 4: \`(3,) → (3, 3)\`. In a batched LLM pass, \`(B, T)\` integer IDs become a 3D float tensor **\`(B, T, D)\`**. In Llama 3.2 1B, \`128,256 × 2,048 ≈ 262M\` parameters live in this single table!

### 3. Where the numbers come from & weight tying

1. **Random start**: initialized from a small Gaussian (\`std ≈ 0.02\`), carrying zero meaning at step 0.
2. **Rewritten by pretraining**: backprop updates only the rows touched in each batch; after trillions of tokens, rich geometry emerges.
3. **Tied embeddings**: the final \`lm_head\` maps \`D → V\` (the exact same \`V × D\` shape). Compact models like Llama 3.2 1B share one physical matrix for both input lookup and output scoring—saving \`262M\` params (~500 MB in FP16!).

### 4. Locked to the tokenizer

| Change | Impact on embeddings |
| --- | --- |
| **Append 5 special tokens at tail** | Grow \`W\` by 5 new rows, keep old rows intact, continue fine-tuning |
| **Swap tokenizer / re-index IDs** | Every row index mismatches—**discard table and retrain** |

### 5. In this course

Implemented in [\`arche/model.py\`](https://github.com/chaxus/arche/blob/main/arche/model.py) via \`nn.Embedding(cfg.vocab_size, cfg.embed_dim)\`.

## Run

\`\`\`bash
python chapters/01-inference/ep03_embedding.py
\`\`\`

## Fix

- **\`IndexError: index out of range in self\`**: token ID ≥ \`vocab_size\`; check tokenizer and model config match.
- **Float tensor error**: \`nn.Embedding\` requires integer indices (\`torch.long\` / \`int64\`).

## Next

**Pretraining** (\`/pretrain/\`): how random embeddings and weights actually learn language by predicting the next token.

`,
    latex: 'X = \\mathrm{Embed}(t_{1:L}) \\in \\mathbb{R}^{L \\times d}',
  },
{
    id: 'pretrain',
    ep: '18',
    title: 'Pretraining',
    summary: 'How random weights learn language: shift-by-1 next-token targets, hand-worked cross-entropy loss, and the 5-line training loop.',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 18,
    demo: 'pretrain',
    markdown: `## Idea

At step 0, the embedding table and every weight matrix are random floats. **Pretraining** turns them into a language model with one deceptively simple self-supervised game over massive text: **read the prefix and predict the very next token.**

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 128" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Next-token pretraining loop">
  <defs>
    <marker id="pt-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="136" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="76" y="47" font-weight="600">1. Shift by 1</text>
    <text x="76" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">x=[:-1] · y=[1:]</text>
    <path d="M144 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pt-arr-en)" />
    <rect x="170" y="18" width="144" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="242" y="47" font-weight="600">2. Forward logits</text>
    <text x="242" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">logits (B, T, V)</text>
    <path d="M314 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pt-arr-en)" />
    <rect x="340" y="18" width="164" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="422" y="47" font-weight="600">3. Cross-Entropy</text>
    <text x="422" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">loss = -ln(p_target)</text>
    <path d="M504 54h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pt-arr-en)" />
    <rect x="530" y="18" width="202" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="631" y="47" font-weight="600">4. Backprop + Step</text>
    <text x="631" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">backward() → AdamW.step()</text>
    <text x="370" y="114" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Repeat these 4 steps across trillions of tokens and language structure emerges</text>
  </g>
</svg>
</figure>

### 1. Shift by 1: scoring all \`T - 1\` predictions in one pass

For a 4-token sentence \`["The", "cat", "sat", "down"]\`, shifting by 1 turns it into 3 simultaneous questions:

| Step | Visible prefix (future masked) | Target \`y\` |
| --- | --- | --- |
| \`0\` | \`["The"]\` | \`"cat"\` |
| \`1\` | \`["The", "cat"]\` | \`"sat"\` |
| \`2\` | \`["The", "cat", "sat"]\` | \`"down"\` |

\`\`\`python
shift_logits = logits[:, :-1, :]  # predictions at positions 0..T-2
shift_labels = ids[:, 1:]         # ground-truth next tokens 1..T-1
\`\`\`

### 2. Hand-worked Cross-Entropy Loss = "How surprised is the model?"

Suppose the vocab has 3 words \`["cat", "dog", "car"]\` and the true next word is \`"cat"\`:
- **Step 0 (guessing blindly)**: Softmax gives \`[0.10, 0.45, 0.45]\` → \`loss = -ln(0.10) ≈ 2.30\` (very surprised, big penalty).
- **After training**: Softmax gives \`[0.90, 0.05, 0.05]\` → \`loss = -ln(0.90) ≈ 0.105\` (confident and accurate).
- **Sanity-check baseline**: a randomly initialized model predicts \`1/V\` per token, so step-0 loss should always start near **\`ln(V)\`** (for \`V = 128,256\`, \`ln(128256) ≈ 11.76\`).

### 3. The universal 5-line training step

[\`arche/train/pretrain.py\`](https://github.com/chaxus/arche/blob/main/arche/train/pretrain.py) runs the exact same 5-line core used from toy models to frontier clusters:

\`\`\`python
opt.zero_grad()
logits = model(ids)
loss = next_token_loss(logits, ids)
loss.backward()
opt.step()
\`\`\`

### Quick self-check

1. With vocab size \`V = 1,000\`, what should step-0 cross-entropy loss look like on a randomly initialized model?
2. How many next-token predictions are scored in one forward pass of a 6-token sequence?

<details>
<summary>Show answers</summary>

1. Roughly \`ln(1000) ≈ 6.91\`.
2. \`5\` positions (steps \`0..4\` predict tokens \`1..5\`).

</details>

## Run

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## Fix

- **Loss drops to \`0\` immediately**: you aligned \`logits[:, :-1]\` with \`ids[:, :-1]\` (leaking the current token instead of shifting by 1).
- **Loss explodes to \`NaN\`**: learning rate too high or missing gradient clipping.

## Next

**Pretraining data** (\`/pretrain-data/\`): how variable-length documents get cleaned, packed, and batched into \`(B, T)\`.

`,
  },
{
    id: 'pretrain-data',
    ep: '18b',
    title: 'Pretraining data',
    summary: 'Turning variable-length documents into dense (B, T) batches: Padding waste vs Packing with <EOS> and data hygiene.',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## Idea

The training loop expects a rectangular integer tensor **\`(B, T)\`** (\`B\` sequences of exact length \`T\`). Real text varies wildly—from 15-token tweets to 200K-token books. The **pretraining data pipeline** cleans raw text and packs it into \`(B, T)\` without wasting GPU compute.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Padding vs Packing sequences for pretraining">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)">
    <text x="16" y="24" font-weight="600" fill="var(--ran-color-text-secondary, #555)">Naive Padding (wastes GPU FLOPs on empty PAD slots):</text>
    <rect x="16" y="32" width="180" height="28" rx="6" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="106" y="50" text-anchor="middle">Doc A (3 tokens)</text>
    <rect x="200" y="32" width="220" height="28" rx="6" fill="none" stroke="var(--ran-color-border, #ccc)" stroke-dasharray="4 3" />
    <text x="310" y="50" text-anchor="middle" fill="var(--ran-color-text-secondary, #888)">PAD  PAD  PAD  PAD (wasted)</text>
    <text x="16" y="84" font-weight="600" fill="var(--arche-teal, #0f766e)">Production Packing (concatenate + EOS separator, 100% full):</text>
    <rect x="16" y="92" width="150" height="28" rx="6" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="91" y="110" text-anchor="middle">Doc A (3)</text>
    <rect x="170" y="92" width="64" height="28" rx="6" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" />
    <text x="202" y="110" text-anchor="middle" font-size="11" font-weight="600">&lt;EOS&gt;</text>
    <rect x="238" y="92" width="120" height="28" rx="6" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="298" y="110" text-anchor="middle">Doc B (2)</text>
    <rect x="362" y="92" width="64" height="28" rx="6" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" />
    <text x="394" y="110" text-anchor="middle" font-size="11" font-weight="600">&lt;EOS&gt;</text>
    <rect x="430" y="92" width="290" height="28" rx="6" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="575" y="110" text-anchor="middle">Doc C start → fills entire row T</text>
  </g>
</svg>
</figure>

### 1. Padding vs Packing by numbers

With window \`T = 8\`, two short docs of length 3 and 2 put in separate padded rows waste **11 of 16 slots (69%)**. **Packing** joins documents into one stream separated by \`<EOS>\` and slices fixed blocks of length \`T\`—giving **100% token utilization** (optionally paired with a document-boundary attention mask so Doc B never attends across \`<EOS>\` into Doc A).

### 2. Four data hygiene pillars

1. **Deduplication**: remove mirrored web pages and boilerplate so the model generalizes instead of memorizing.
2. **Quality filtering**: drop garbled OCR, SEO spam, and low-signal text.
3. **Domain mixture**: balance web, books, code, and math—high-quality code and textbooks reliably lift reasoning across the board.
4. **Decontamination**: strip evaluation benchmarks from training data so scores reflect real capability.

## Run

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## Fix

- **Forgot \`ignore_index=pad_id\`**: if padding is used without masking loss, the model learns to spam \`PAD\`.
- **Missing \`<EOS>\` between packed docs**: the model never learns when to stop generating.

## Next

**Pretraining optimization** (\`/pretrain-optim/\`): AdamW, warmup + cosine schedules, gradient clipping, and accumulation.

`,
  },
{
    id: 'pretrain-optim',
    ep: '18c',
    title: 'Pretraining optimization',
    summary: 'Why plain SGD fails on Transformers: AdamW, Warmup + Cosine LR schedules, gradient clipping, and accumulation.',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    markdown: `## Idea

Computing gradients is only half the story. Applying naive \`w -= lr * grad\` to a deep Transformer quickly explodes into \`NaN\`. **AdamW, learning-rate schedules, and gradient clipping** are the suspension, gearbox, and speed limiter that keep pretraining fast and stable.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 144" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Warmup and cosine learning rate schedule">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="11.5" fill="var(--ran-color-text, #111)">
    <rect x="16" y="12" width="708" height="106" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <line x1="60" y1="98" x2="690" y2="98" stroke="var(--ran-color-text-secondary, #888)" stroke-width="1.2" />
    <line x1="60" y1="26" x2="60" y2="98" stroke="var(--ran-color-text-secondary, #888)" stroke-width="1.2" />
    <path d="M 60 96 L 145 32 C 300 32, 460 88, 680 90" fill="none" stroke="var(--arche-teal, #0f766e)" stroke-width="2.6" />
    <line x1="145" y1="26" x2="145" y2="98" stroke="var(--arche-teal, #0f766e)" stroke-width="1" stroke-dasharray="4 3" />
    <text x="102" y="24" text-anchor="middle" font-weight="600" fill="var(--arche-teal, #0f766e)">1. Warmup</text>
    <text x="380" y="48" text-anchor="middle" font-weight="600" fill="var(--arche-teal, #0f766e)">2. Cosine decay (peak → ~10%)</text>
    <text x="44" y="36" text-anchor="end" fill="var(--ran-color-text-secondary, #666)">lr_max</text>
    <text x="44" y="96" text-anchor="end" fill="var(--ran-color-text-secondary, #666)">0</text>
    <text x="370" y="134" text-anchor="middle" fill="var(--ran-color-text-secondary, #666)">Ramp up gently from random weights, descend fast mid-run, polish with small steps at the end</text>
  </g>
</svg>
</figure>

### 1. Why AdamW is the universal default

1. **First moment \`m\` (momentum)**: smooths noisy batch gradients.
2. **Second moment \`v\` (per-parameter adaptive scaling)**: automatically brakes steep parameters and speeds up flat ones.
3. **Decoupled Weight Decay (\`W\`)**: gently shrinks weights toward zero (\`weight_decay ≈ 0.1\`, skipped on norms/biases).

> **VRAM reality**: AdamW stores two FP32 states (\`m\`, \`v\`) per parameter—\`8 bytes × 1B = 8 GB\` for optimizer state alone!

### 2. Three stability essentials

| Tool | What it prevents | Standard recipe |
| --- | --- | --- |
| **Warmup + Cosine LR** | Early gradient blow-up on random weights | Linearly ramp \`0 → lr_max\` over 1–3% of steps, then cosine decay to \`0.1 × lr_max\` |
| **Gradient Clipping** | One bad batch spiking gradients to 500 | \`clip_grad_norm_(params, 1.0)\` rescales total grad norm back to \`1.0\` |
| **Gradient Accumulation** | Running out of VRAM on large batches | Run 4 micro-batches of 16, accumulate grads, then call \`opt.step()\` once (mathematically identical to batch=64) |

Modern runs also use **BF16 mixed precision** (half the memory, 2×+ speed, same exponent range as FP32 so it rarely overflows).

## Run

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## Fix

- **Sudden loss spikes**: verify \`clip_grad_norm_\` is enabled and check learning rate.
- **Forgot \`opt.zero_grad()\`**: gradients accumulate indefinitely and diverge within steps.

## Next

**Pretraining scale** (\`/pretrain-scale/\`): Chinchilla scaling laws, modern over-training, and DP/TP/PP parallelism.

`,
  },
{
    id: 'pretrain-scale',
    ep: '18d',
    title: 'Pretraining scale',
    summary: 'Scaling the same next-token loop to trillions of tokens: Chinchilla laws, modern over-training, and 3D parallelism.',
    script: 'chapters/02-training/ep18_pretrain.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## Idea

From a 1M-param laptop toy to Llama 3.2 1B (9T tokens) or a 405B frontier model, **the next-token loss equation never changes**. What changes at scale are **how you budget parameters vs. tokens, multi-stage training, and how you split work across GPUs**.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="3D parallelism: Data, Tensor, and Pipeline parallelism">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="16" width="226" height="82" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="123" y="42" font-weight="600">Data Parallel (DP / FSDP)</text>
    <text x="123" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">Each GPU gets different batches</text>
    <text x="123" y="82" font-size="11" fill="var(--ran-color-text-secondary, #666)">Average grads across GPUs</text>
    <rect x="256" y="16" width="226" height="82" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="369" y="42" font-weight="600">Tensor Parallel (TP)</text>
    <text x="369" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">Slice single matmuls across GPUs</text>
    <text x="369" y="82" font-size="11" fill="var(--ran-color-text-secondary, #666)">Needs fast intra-node NVLink</text>
    <rect x="502" y="16" width="228" height="82" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="616" y="42" font-weight="600">Pipeline Parallel (PP)</text>
    <text x="616" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">Layers 1–8 on A, 9–16 on B</text>
    <text x="616" y="82" font-size="11" fill="var(--ran-color-text-secondary, #666)">Relay micro-batches in stages</text>
    <text x="370" y="120" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">1B models only need DP/FSDP; 70B–405B+ models combine DP + TP + PP</text>
  </g>
</svg>
</figure>

### 1. Scaling laws: why feed 9 trillion tokens to a 1B model?

- **Chinchilla compute-optimal (2022)**: ~20 tokens per parameter (\`D ≈ 20N\`), which puts a 1B model at 20B tokens for cheapest training.
- **Inference-optimal over-training (modern practice)**: once shipped, a small model runs billions of inferences cheaply. So labs deliberately **over-train** small models—Llama 3.2 1B saw **9 trillion tokens (9,000× its parameter count!)**.

### 2. Three stages of modern pretraining

1. **Main pretraining (~90% FLOPs)**: trillions of tokens at \`4K–8K\` context.
2. **High-quality annealing (final ~5%)**: decay LR sharply on top-grade textbooks, code, and math for a big jump in accuracy.
3. **Long-context extension**: adjust RoPE scaling (Chapter 13) and continue training from \`8K\` out to \`128K\`.

### 3. Splitting across GPUs

- **DP / FSDP (ZeRO-3)**: shard weights and optimizer states across GPUs while splitting data batches.
- **TP**: slice individual weight matrices across GPUs inside a single NVLink node.
- **PP**: assign consecutive layer blocks to different nodes and stream micro-batches through.

## Run

\`\`\`bash
python chapters/02-training/ep18_pretrain.py
\`\`\`

## Fix

- **OOM on a single GPU**: shrink micro-batch + use gradient accumulation, BF16 mixed precision, and activation checkpointing.

## Next

**RMSNorm** (\`/rmsnorm/\`): now we open up the Llama 3.2 1B trunk and hand-write every building block one by one.

`,
  },
{
    id: 'rmsnorm',
    ep: '04',
    title: 'RMSNorm',
    summary: 'Why deep nets need normalization: hand-worked 2-number RMSNorm trace, why it replaces LayerNorm, and Pre-Norm FP32 stability.',
    script: 'chapters/01-inference/ep04_rmsnorm.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## Idea

A token vector passes through 16 (or 100+) matrix multiplies. Without stabilization, a 1.2× drift per layer explodes into \`1.2^16 ≈ 18.5×\`—or \`NaN\` in deep models. **RMSNorm** acts as a voltage regulator before every sublayer, rescaling each vector's root-mean-square magnitude back to \`1\` and multiplying by a learned gain \`γ\`.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="RMSNorm pipeline">
  <defs>
    <marker id="rms-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="136" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="76" y="46" font-weight="600">Input x</text>
    <text x="76" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[3.0, 4.0]</text>
    <path d="M144 53h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#rms-arr-en)" />
    <rect x="172" y="18" width="186" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="265" y="46" font-weight="600">Compute RMS</text>
    <text x="265" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">√((9+16)/2 + ε) ≈ 3.54</text>
    <path d="M358 53h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#rms-arr-en)" />
    <rect x="386" y="18" width="150" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="461" y="46" font-weight="600">Divide by RMS</text>
    <text x="461" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[0.85, 1.13]</text>
    <path d="M536 53h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#rms-arr-en)" />
    <rect x="564" y="18" width="166" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="647" y="46" font-weight="600">Scale by learned γ</text>
    <text x="647" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Per-feature gain</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Normalizes only the last dim D per token; computes squares in FP32 to avoid underflow</text>
  </g>
</svg>
</figure>

### 1. Hand-worked 2-number trace

For \`x = [3.0, 4.0]\` (\`ε = 1e-5\`, \`γ = [1, 1]\`):
1. Mean square: \`(9 + 16) / 2 = 12.5\`
2. \`RMS = √(12.5 + 1e-5) ≈ 3.5355\`
3. Output: \`[3.0 / 3.5355, 4.0 / 3.5355] ≈ [0.849, 1.131]\` (new RMS = \`1.0\`).

### 2. Why RMSNorm replaced LayerNorm

RMSNorm drops mean-centering (\`x - μ\`) and bias \`β\`, saving ~10–15% kernel time with virtually identical accuracy. Llama applies it **Pre-Norm** (before attention and FFN) and upcasts to FP32 inside the variance reduction.

### Quick self-check

1. What does RMSNorm output for \`x = [1.0, 1.0]\` (ignoring tiny \`ε\`, \`γ = [1, 1]\`)?
2. Why must RMSNorm reduce over \`dim=-1\` rather than \`dim=1\` (sequence axis)?

<details>
<summary>Show answers</summary>

1. \`RMS = √((1 + 1)/2) = 1.0\`, so output stays \`[1.0, 1.0]\`.
2. Reducing over the sequence axis leaks future tokens backward, breaking causality.

</details>

## Run

\`\`\`bash
python chapters/01-inference/ep04_rmsnorm.py
\`\`\`

## Fix

- **Normalizing over \`dim=1\` (sequence)**: leaks future tokens across positions; always normalize over \`dim=-1\`.

## Next

**RoPE** (\`/rope/\`): injecting relative word order into Q and K via 2D rotation.

`,
    latex:
      '\\mathrm{RMSNorm}(x) = \\frac{x}{\\sqrt{\\mathrm{mean}(x^2)+\\varepsilon}} \\odot \\gamma',
  },
{
    id: 'rope',
    ep: '05',
    title: 'RoPE',
    summary: 'Self-attention is order-blind: see how rotating Q and K like clock hands turns absolute positions into relative distances.',
    script: 'chapters/01-inference/ep05_rope.py',
    partId: 'trunk',
    estimatedMinutes: 16,
    demo: 'rope',
    markdown: `## Idea

Pure self-attention is permutation-invariant—it cannot tell \`"dog bites man"\` from \`"man bites dog"\`. **RoPE (Rotary Position Embedding)** solves this geometrically: split \`Q\` and \`K\` into 2D pairs and rotate token \`m\` by angle \`m·θ\`.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="RoPE 2D rotation by token position">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="16" y="14" width="212" height="90" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="122" y="38" font-weight="600">Pos m = 0 (0°)</text>
    <circle cx="122" cy="74" r="20" fill="none" stroke="var(--ran-color-border, #ccc)" />
    <line x1="122" y1="74" x2="142" y2="74" stroke="var(--arche-teal, #0f766e)" stroke-width="2.4" />
    <rect x="264" y="14" width="212" height="90" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="370" y="38" font-weight="600">Pos m = 1 (+θ)</text>
    <circle cx="370" cy="74" r="20" fill="none" stroke="var(--ran-color-border, #ccc)" />
    <line x1="370" y1="74" x2="384" y2="60" stroke="var(--arche-teal, #0f766e)" stroke-width="2.4" />
    <rect x="512" y="14" width="212" height="90" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="618" y="38" font-weight="600">Dot depends on (m - n)θ</text>
    <text x="618" y="64" font-size="11.5" fill="var(--ran-color-text-secondary, #555)">Distance 5 - 2 = 3</text>
    <text x="618" y="84" font-size="11.5" fill="var(--ran-color-text-secondary, #555)">equals 105 - 102 = 3</text>
    <text x="370" y="122" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Rotation preserves norms and automatically encodes relative distance</text>
  </g>
</svg>
</figure>

### 1. Why rotation works

When \`q\` at position \`m\` rotates by \`mθ\` and \`k\` at position \`n\` rotates by \`nθ\`, their dot product depends **only on \`(m - n)θ\`**—the relative distance! Each 2D pair uses a different frequency (fast hands track nearby words, slow hands track long-range context).

### 2. Two rules to remember

1. **Rotate \`Q\` and \`K\` only—never \`V\`**.
2. **Match HF \`rotate_half\` pairing** (first half paired with second half) when loading Llama checkpoints; Llama 3.2 uses \`rope_theta = 500,000\` for longer context.

## Run

\`\`\`bash
python chapters/01-inference/ep05_rope.py
\`\`\`

## Fix

- **Logits mismatch against HF**: interleaved even/odd pairing vs \`rotate_half\` split-half pairing—always match the checkpoint convention.

## Next

**GQA attention** (\`/gqa/\`): combining Q, K, V, RoPE, causal masking, and 4× KV-head sharing.

`,
    latex:
      'q_m^{\\prime} = R_{\\Theta,m} q_m,\\quad k_n^{\\prime} = R_{\\Theta,n} k_n',
  },
{
    id: 'gqa',
    ep: '06',
    title: 'GQA attention',
    summary: 'Step-by-step scaled dot-product attention with causal masking, and how GQA shares 8 KV heads across 32 Q heads to cut KV cache 4×.',
    script: 'chapters/01-inference/ep06_gqa.py',
    partId: 'trunk',
    estimatedMinutes: 18,
    demo: 'gqa',
    markdown: `## Idea

**Self-attention** is the only layer where tokens talk to each other: each token's **Query \`Q\`** dot-products with earlier **Keys \`K\`** to score relevance, then takes a weighted sum of **Values \`V\`**. **GQA (Grouped-Query Attention)** lets multiple \`Q\` heads share one \`K/V\` head, slashing inference memory by 4× in Llama 3.2 1B.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="MHA vs GQA vs MQA head sharing">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="14" width="224" height="86" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="122" y="38" font-weight="600">Classic MHA (1:1)</text>
    <text x="122" y="60" font-size="11" fill="var(--ran-color-text-secondary, #666)">32 Q heads, 32 KV heads</text>
    <text x="122" y="80" font-size="11" fill="var(--ran-color-text-secondary, #666)">Heavy KV cache</text>
    <rect x="256" y="14" width="228" height="86" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="370" y="38" font-weight="600">Llama 3.2 GQA (4:1)</text>
    <text x="370" y="60" font-size="11" fill="var(--ran-color-text-secondary, #666)">32 Q heads share 8 KV heads</text>
    <text x="370" y="80" font-size="11" fill="var(--arche-teal, #0f766e)">4× smaller KV cache, near-MHA quality</text>
    <rect x="506" y="14" width="224" height="86" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="618" y="38" font-weight="600">Extreme MQA (32:1)</text>
    <text x="618" y="60" font-size="11" fill="var(--ran-color-text-secondary, #666)">All Q heads share 1 KV head</text>
    <text x="618" y="80" font-size="11" fill="var(--ran-color-text-secondary, #666)">Smallest cache, slight quality drop</text>
    <text x="370" y="120" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">GQA is the standard across Llama 3, Qwen, Mistral, and Gemma</text>
  </g>
</svg>
</figure>

### 1. Four steps of causal attention

1. **Scaled dot product**: \`scores = (Q @ K^T) / √d_k\` (dividing by \`√64 = 8\` keeps Softmax out of saturation).
2. **Causal mask**: fill the upper triangle (future tokens) with \`-inf\`.
3. **Softmax**: \`weights = softmax(scores, dim=-1)\` (\`e^(-inf) = 0\`, so future tokens get zero weight).
4. **Weighted Value sum**: \`out = weights @ V\`, concatenate heads, and project with \`W_o\`.

### 2. GQA in one line

Expand the 8 KV heads to 32 via \`repeat_interleave(4, dim=1)\` during attention, while caching only the 8 KV heads during serving—cutting KV memory by 75%.

### Quick self-check

1. With \`32\` Q heads and \`8\` KV heads in Llama 3.2 1B, how many Q heads share one KV head and how much KV memory is saved?
2. What goes wrong if a causal mask fills future positions with \`0\` instead of \`-inf\`?

<details>
<summary>Show answers</summary>

1. \`4\` Q heads per KV head; KV cache shrinks \`4×\` (75% savings).
2. \`e^0 = 1 > 0\`, so future tokens receive positive Softmax weight and leak answers.

</details>

## Run

\`\`\`bash
python chapters/01-inference/ep06_gqa.py
\`\`\`

## Fix

- **Masking with \`0\` instead of \`-inf\`**: \`e^0 = 1\` leaks future tokens into Softmax.

## Next

**SwiGLU** (\`/swiglu/\`): the gated per-token feed-forward network that holds two-thirds of the model's parameters.

`,
  },
{
    id: 'swiglu',
    ep: '07',
    title: 'SwiGLU',
    summary: 'Attention mixes across tokens; SwiGLU processes each token through a learned soft gate. Hand-worked gating trace and 3-matrix parameter budget.',
    script: 'chapters/01-inference/ep07_swiglu.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## Idea

If attention is a "team meeting" across tokens, the **FFN (Feed-Forward Network)** is each token returning to its desk to think independently—holding **two-thirds of the model's parameters**. Modern LLMs replace 2-matrix ReLU MLPs with **SwiGLU**: a 3-matrix gated block \`down(SiLU(gate(x)) ⊙ up(x))\`.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="SwiGLU gated feed-forward network">
  <defs>
    <marker id="sw-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="40" width="112" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="64" y="63" font-weight="600">Input x</text>
    <text x="64" y="81" font-size="11" fill="var(--ran-color-text-secondary, #666)">2,048-D</text>
    <path d="M120 56 L166 36" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr-en)" />
    <path d="M120 76 L166 96" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr-en)" />
    <rect x="170" y="12" width="184" height="44" rx="8" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="262" y="38" font-weight="600">Gate: SiLU(x W_gate)</text>
    <rect x="170" y="74" width="184" height="44" rx="8" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="262" y="100" font-weight="600">Value: x W_up</text>
    <path d="M354 34 L410 56" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr-en)" />
    <path d="M354 96 L410 74" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr-en)" />
    <circle cx="430" cy="65" r="18" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" />
    <text x="430" y="70" font-weight="700" font-size="15">⊙</text>
    <path d="M448 65h34" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr-en)" />
    <rect x="486" y="40" width="114" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="543" y="63" font-weight="600">W_down</text>
    <text x="543" y="81" font-size="11" fill="var(--ran-color-text-secondary, #666)">8,192 → 2,048</text>
    <path d="M600 65h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sw-arr-en)" />
    <rect x="628" y="40" width="102" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="679" y="63" font-weight="600">Output</text>
    <text x="679" y="81" font-size="11" fill="var(--ran-color-text-secondary, #666)">2,048-D</text>
  </g>
</svg>
</figure>

### 1. Hand-worked gate intuition

For a channel where \`gate = 2.0\` (\`SiLU(2.0) ≈ 1.76\`) and \`up = 3.0\`, the product is \`5.28\` (wide open); when \`gate = -4.0\` (\`SiLU(-4.0) ≈ -0.07\`), the channel is nearly shut off (\`-0.21\`). That content-dependent soft switch consistently beats plain ReLU at the same compute budget.

## Run

\`\`\`bash
python chapters/01-inference/ep07_swiglu.py
\`\`\`

## Fix

- **Swapping \`gate_proj\` and \`up_proj\` when loading weights**: \`SiLU\` must be applied to \`gate_proj\` (\`w1\`), never \`up_proj\` (\`w3\`).

## Next

**Transformer block** (\`/block/\`): wiring RMSNorm, RoPE, GQA, and SwiGLU into one Pre-Norm residual decoder layer.

`,
    latex: '\\mathrm{FFN}(x)=W_d\\big(\\mathrm{SiLU}(W_g x)\\odot W_u x\\big)',
  },
{
    id: 'block',
    ep: '08',
    title: 'Transformer block',
    summary: 'Wiring RMSNorm, RoPE, GQA, and SwiGLU into one Pre-Norm residual layer, and why residual highways keep deep gradients alive.',
    script: 'chapters/01-inference/ep08_block.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## Idea

All four parts are built. One **Llama Transformer block** wires them together in two clean lines using **Pre-Norm + Residual Connections**:

\`\`\`python
x = x + self.attn(self.attn_norm(x), cos, sin, mask)
x = x + self.mlp(self.mlp_norm(x))
\`\`\`

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 126" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Pre-Norm Transformer decoder block with residual connections">
  <defs>
    <marker id="blk-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="42" width="76" height="44" rx="8" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="46" y="68" font-weight="600">Input x</text>
    <path d="M84 64h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr-en)" />
    <rect x="114" y="42" width="160" height="44" rx="8" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="194" y="68" font-weight="600">RMSNorm → GQA</text>
    <path d="M96 64 V18 H312 V46" fill="none" stroke="var(--arche-teal, #0f766e)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#blk-arr-en)" />
    <text x="204" y="14" font-size="11" fill="var(--arche-teal, #0f766e)">Residual highway (+ x)</text>
    <path d="M274 64h20" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr-en)" />
    <circle cx="312" cy="64" r="14" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" />
    <text x="312" y="69" font-weight="700">+</text>
    <path d="M326 64h34" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr-en)" />
    <rect x="364" y="42" width="176" height="44" rx="8" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="452" y="68" font-weight="600">RMSNorm → SwiGLU</text>
    <path d="M342 64 V18 H578 V46" fill="none" stroke="var(--arche-teal, #0f766e)" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#blk-arr-en)" />
    <path d="M540 64h20" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr-en)" />
    <circle cx="578" cy="64" r="14" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" />
    <text x="578" y="69" font-weight="700">+</text>
    <path d="M592 64h30" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#blk-arr-en)" />
    <rect x="626" y="42" width="104" height="44" rx="8" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="678" y="68" font-weight="600">Out (B,T,D)</text>
    <text x="370" y="114" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Identical input/output shape lets you stack 16 to 128 blocks cleanly</text>
  </g>
</svg>
</figure>

### Why residual connections (\`x + ...\`) are non-negotiable

Each layer only needs to predict a small refinement \`Δx\`, and during backpropagation \`d(x + f(x))/dx = 1 + f'(x)\` creates an unobstructed gradient highway all the way back to layer 1.

## Run

\`\`\`bash
python chapters/01-inference/ep08_block.py
\`\`\`

## Fix

- **Overwriting \`x = norm(x)\` before adding**: always add the sublayer output to the *un-normalized* residual stream \`x\`.

## Next

**Stack + LM head** (\`/stack/\`): stacking 16 blocks and projecting back to 128,256 vocab logits.

`,
  },
{
    id: 'stack',
    ep: '09',
    title: 'Stack + LM head',
    summary: 'Stacking 16 Transformer blocks, adding the final RMSNorm + tied LM head, and auditing Llama 3.2 1B\'s 1.24B parameter budget.',
    script: 'chapters/01-inference/ep09_stack.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## Idea

Because every block preserves \`(B, T, 2048)\`, assembling the complete Llama 3.2 1B forward pass is straightforward: **Embedding → 16 × Transformer Block → Final RMSNorm → tied \`lm_head\` (\`2,048 → 128,256\` logits)**.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 122" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Full Llama 3.2 1B architecture from token IDs to logits">
  <defs>
    <marker id="stk-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="116" height="68" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="66" y="46" font-weight="600">Embedding</text>
    <text x="66" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">(B,T)→(B,T,2048)</text>
    <path d="M124 52h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#stk-arr-en)" />
    <rect x="150" y="18" width="176" height="68" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="238" y="46" font-weight="600">16 × Blocks</text>
    <text x="238" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Always (B,T,2048)</text>
    <path d="M326 52h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#stk-arr-en)" />
    <rect x="352" y="18" width="118" height="68" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="411" y="46" font-weight="600">Final RMSNorm</text>
    <text x="411" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Stabilize scale</text>
    <path d="M470 52h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#stk-arr-en)" />
    <rect x="496" y="18" width="234" height="68" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="613" y="46" font-weight="600">LM Head (tied to Embedding)</text>
    <text x="613" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">(B,T,2048) → logits (B,T,128256)</text>
    <text x="370" y="110" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">With this chapter, you have hand-written the entire Llama 3.2 1B trunk</text>
  </g>
</svg>
</figure>

### Llama 3.2 1B parameter budget

| Component | Params | Share |
| --- | --- | --- |
| **Embedding (tied with \`lm_head\`)** | **263M** | 21.3% |
| **16 × GQA Attention** | **168M** | 13.6% |
| **16 × SwiGLU FFN** | **805M** | **65.1%** |
| **All RMSNorm \`γ\`** | **68K** | < 0.01% |
| **Total** | **≈ 1.24B** | **100%** |

## Run

\`\`\`bash
python chapters/01-inference/ep09_stack.py
\`\`\`

## Fix

- **Missing \`lm_head.weight\` when loading checkpoints**: tie \`lm_head.weight = embed_tokens.weight\`.

## Next

**Load weights** (\`/weights/\`): loading Meta's official \`.safetensors\` weights into your hand-written model.

`,
  },
{
    id: 'weights',
    ep: '10',
    title: 'Load weights',
    summary: 'Loading official Meta .safetensors weights into your hand-written Llama trunk: key mapping, zero-copy mmap, and strict=True checks.',
    script: 'chapters/01-inference/ep10_load_weights.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## Idea

Your Llama 3.2 1B skeleton is complete, but its matrices still hold random numbers. This chapter loads Meta's official **\`.safetensors\`** weights into every layer by name—bringing your hand-written code to life.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Safetensors weight loading and key mapping">
  <defs>
    <marker id="wt-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="164" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="90" y="46" font-weight="600">model.safetensors</text>
    <text x="90" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">HF keys + raw tensor bytes</text>
    <path d="M172 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#wt-arr-en)" />
    <rect x="204" y="18" width="236" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="322" y="46" font-weight="600">Key map + shape check</text>
    <text x="322" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">layers.0.self_attn.q_proj → blocks.0.attn.q</text>
    <path d="M440 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#wt-arr-en)" />
    <rect x="472" y="18" width="258" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="601" y="46" font-weight="600">load_state_dict(strict=True)</text>
    <text x="601" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Fail loudly on any mismatch</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Never hide bugs with strict=False—one uninitialized layer silently ruins output</text>
  </g>
</svg>
</figure>

### Why \`.safetensors\` replaced \`.bin\`

Legacy PyTorch \`.bin\` files use Python \`pickle\` (arbitrary code execution risk + full memory copy). \`.safetensors\` stores a pure JSON header plus raw contiguous tensor bytes—safe and zero-copy \`mmap\`-friendly.

## Run

\`\`\`bash
python chapters/01-inference/ep10_load_weights.py
\`\`\`

## Fix

- **\`Missing key: lm_head.weight\`**: Llama 3.2 1B ties \`lm_head.weight\` to \`embed_tokens.weight\` (\`tie_word_embeddings: true\`), so bind them in code.

## Next

**Text generation** (\`/generate/\`): autoregressive decoding with Temperature, Top-k, and Top-p sampling.

`,
  },
{
    id: 'generate',
    ep: '11',
    title: 'Text generation',
    summary: 'The autoregressive decode loop: hand-worked Temperature math, Top-k, and Top-p (nucleus) sampling.',
    script: 'chapters/01-inference/ep11_generate.py',
    partId: 'trunk',
    estimatedMinutes: 15,
    markdown: `## Idea

One forward pass returns \`128,256\` candidate logits for the next position. **Autoregressive generation** picks one token via sampling, appends it to the sequence, and feeds the sequence back in until \`<|eot_id|>\` or \`max_new_tokens\`.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Sampling pipeline: logits to temperature, top-k, top-p, and next token">
  <defs>
    <marker id="gen-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="128" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="72" y="46" font-weight="600">Raw Logits</text>
    <text x="72" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[2.0, 1.0, -3.0]</text>
    <path d="M136 53h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#gen-arr-en)" />
    <rect x="162" y="18" width="142" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="233" y="46" font-weight="600">Divide by Temp T</text>
    <text x="233" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Low=sharp · High=flat</text>
    <path d="M304 53h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#gen-arr-en)" />
    <rect x="330" y="18" width="184" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="422" y="46" font-weight="600">Top-k / Top-p trim</text>
    <text x="422" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Cut junk tail tokens</text>
    <path d="M514 53h22" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#gen-arr-en)" />
    <rect x="540" y="18" width="190" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="635" y="46" font-weight="600">Sample 1 token → append</text>
    <text x="635" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Stop on EOS</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Always picking argmax is greedy; calibrated sampling produces natural text</text>
  </g>
</svg>
</figure>

### Hand-worked Temperature & Top-p

For logits \`[2.0, 1.0]\`: \`T=1.0\` gives \`[73%, 27%]\`; \`T=0.5\` sharpens to \`[88%, 12%]\`; \`T=2.0\` flattens to \`[62%, 38%]\`. **Top-k** keeps the top \`k\` tokens; **Top-p** (e.g. \`0.9\`) keeps the smallest top set whose cumulative probability reaches \`90%\`, adapting dynamically to model confidence.

## Run

\`\`\`bash
python chapters/01-inference/ep11_generate.py
\`\`\`

## Fix

- **Repetitive loops**: switch from greedy (\`T=0\`) to \`temperature=0.7, top_p=0.9\` and stop on \`eos_token_id\`.

## Next

**HF logits align** (\`/hf-align/\`): proving numerical parity against official Hugging Face Transformers.

`,
  },
{
    id: 'hf-align',
    ep: '21',
    title: 'HF logits align',
    summary: 'Fluent English is not proof of correctness: differential logits testing against official Hugging Face Transformers.',
    script: 'chapters/01-inference/ep21_hf_align.py',
    partId: 'trunk',
    estimatedMinutes: 14,
    markdown: `## Idea

The sneakiest LLM bugs don't crash—they quietly degrade quality. The gold-standard check is **differential logits testing**: feed the exact same \`input_ids\` into your \`arche.Llama\` and \`transformers.AutoModelForCausalLM\`, and assert \`max(|logits_a - logits_b|) < 1e-4\` in FP32 (\`< 2e-2\` in BF16).

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 120" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Differential logits alignment against Hugging Face Transformers">
  <defs>
    <marker id="al-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="34" width="144" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="82" y="57" font-weight="600">Same token IDs</text>
    <text x="82" y="75" font-size="11" fill="var(--ran-color-text-secondary, #666)">eval() · no dropout</text>
    <path d="M154 50 L206 32" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#al-arr-en)" />
    <path d="M154 70 L206 88" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#al-arr-en)" />
    <rect x="210" y="10" width="210" height="42" rx="8" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="315" y="36" font-weight="600">arche.Llama → logits_a</text>
    <rect x="210" y="68" width="210" height="42" rx="8" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="315" y="94" font-weight="600">HF Transformers → logits_b</text>
    <path d="M420 31 L472 52" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#al-arr-en)" />
    <path d="M420 89 L472 68" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#al-arr-en)" />
    <rect x="476" y="28" width="254" height="64" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--arche-teal, #0f766e)" />
    <text x="603" y="54" font-weight="600">max(|logits_a - logits_b|)</text>
    <text x="603" y="76" font-size="11" fill="var(--arche-teal, #0f766e)">FP32 &lt; 1e-4 · BF16 &lt; 2e-2 passes</text>
  </g>
</svg>
</figure>

### Binary-searching a mismatch

Compare activations layer by layer: mismatch after embedding → BOS/token IDs; after layer-0 attention → RoPE \`rotate_half\` or GQA repeat dim; after layer-0 FFN → swapped \`gate_proj\`/\`up_proj\`; only at logits → missing final \`RMSNorm\` or wrong \`norm_eps\`.

## Run

\`\`\`bash
python chapters/01-inference/ep21_hf_align.py
\`\`\`

## Fix

- **BF16 diff of \`0.02\`**: normal for 7-bit mantissas across 16 layers; test in FP32 on CPU for \`1e-4\` verification.

## Next

**SFT · DPO** (\`/sft-dpo/\`): aligning a base next-token predictor into a helpful assistant.

`,
  },
{
    id: 'kv-cache',
    ep: '12',
    title: 'KV cache',
    summary: 'Why naive decoding recomputes O(T²) K/V vectors, Prefill vs Decode, and Llama 3.2 1B\'s exact 32 KB/token KV cache math.',
    script: 'chapters/01-inference/ep12_kv_cache.py',
    partId: 'infer',
    estimatedMinutes: 15,
    demo: 'kv',
    markdown: `## Idea

Without caching, generating token 1,000 recomputes \`K\` and \`V\` for the first 999 tokens all over again (\`O(T²)\` work). **KV Caching** saves past \`K\` and \`V\` tensors per layer so each decode step computes only the single new token (\`T=1\`) and appends it, slashing complexity to \`O(T)\`.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Prefill vs Decode with KV cache">
  <defs>
    <marker id="kv-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="16" width="234" height="74" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="125" y="42" font-weight="600">Stage 1: Prefill</text>
    <text x="125" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">Process full prompt in parallel</text>
    <text x="125" y="80" font-size="11" fill="var(--ran-color-text-secondary, #666)">Compute-bound · fills initial KV</text>
    <path d="M242 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#kv-arr-en)" />
    <rect x="274" y="16" width="234" height="74" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="391" y="42" font-weight="600">Stage 2: Decode</text>
    <text x="391" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">1 new token/step (T=1)</text>
    <text x="391" y="80" font-size="11" fill="var(--arche-teal, #0f766e)">Append K/V · O(T²) → O(T)</text>
    <path d="M508 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#kv-arr-en)" />
    <rect x="540" y="16" width="190" height="74" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="635" y="42" font-weight="600">KV Cache Size</text>
    <text x="635" y="64" font-size="11" fill="var(--ran-color-text-secondary, #666)">Llama 3.2 1B (BF16):</text>
    <text x="635" y="80" font-size="11" fill="var(--ran-color-text-secondary, #666)">Only 32 KB / token</text>
    <text x="370" y="114" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Prefill is compute-bound; Decode is memory-bandwidth-bound</text>
  </g>
</svg>
</figure>

### Exact VRAM math for Llama 3.2 1B

\`2 (K,V) × 16 layers × 8 kv_heads × 64 head_dim × 2 bytes (BF16) = 32 KB/token\` (\`128 MB\` for 4K context—4× smaller thanks to GQA).

### Quick self-check

1. At \`32 KB/token\`, how much VRAM does an \`8,192\`-token KV cache take in Llama 3.2 1B?
2. When decoding the 100th token, should \`start_pos\` for RoPE be \`0\` or \`99\`?

<details>
<summary>Show answers</summary>

1. \`8,192 × 32 KB = 256 MB\`.
2. \`99\` (current cached length), otherwise positional rotation is misaligned.

</details>

## Run

\`\`\`bash
python chapters/01-inference/ep12_kv_cache.py
\`\`\`

## Fix

- **Forgot \`start_pos\` in RoPE during decode**: rotating every new token at position \`0\` corrupts attention immediately.

## Next

**RoPE scaling** (\`/rope-scaling/\`): stretching context windows far beyond pretraining length.

`,
  },
{
    id: 'rope-scaling',
    ep: '13',
    title: 'RoPE scaling',
    summary: 'Why 8K-trained models break at 32K, and how Llama 3\'s piecewise frequency scaling slows long-range bands without hurting local grammar.',
    script: 'chapters/01-inference/ep13_rope_scaling.py',
    partId: 'infer',
    estimatedMinutes: 14,
    markdown: `## Idea

Extending an 8K-trained model to 32K or 128K pushes slow RoPE dimensions into unseen angles. **Llama 3 piecewise RoPE scaling** leaves high-frequency local dimensions untouched and divides only low-frequency long-range bands by \`scale_factor\` (\`32\` in Llama 3.2 1B).

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 120" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Llama 3 piecewise RoPE frequency scaling">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="16" width="224" height="74" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="122" y="42" font-weight="600">High freq (local syntax)</text>
    <text x="122" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">Untouched — keeps local precision</text>
    <rect x="256" y="16" width="228" height="74" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="370" y="42" font-weight="600">Mid freq (transition)</text>
    <text x="370" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">Smooth linear blend</text>
    <rect x="506" y="16" width="224" height="74" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="618" y="42" font-weight="600">Low freq (long range)</text>
    <text x="618" y="66" font-size="11" fill="var(--arche-teal, #0f766e)">Divided by factor=32</text>
    <text x="370" y="110" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Llama 3.2 1B config: factor=32, low_freq=1, high_freq=4, orig_max=8192</text>
  </g>
</svg>
</figure>

## Run

\`\`\`bash
python chapters/01-inference/ep13_rope_scaling.py
\`\`\`

## Fix

- **Logits drift on Llama 3.2**: make sure \`rope_scaling\` is enabled even for short prompts—its low-frequency table already differs from unscaled RoPE.

## Next

**Device · INT8 · Chat template** (\`/device-quant-chat/\`): accelerating on GPU/MPS, halving weight memory with INT8, and formatting chat turns.

`,
  },
{
    id: 'moe',
    ep: '14',
    title: 'MoE',
    summary: 'How 671B models run at 37B active compute: sparse top-K expert routing, shared experts, and load balancing.',
    script: 'chapters/01-inference/ep14_moe.py',
    partId: 'frontier',
    estimatedMinutes: 16,
    markdown: `## Idea

In a dense model, every token multiplies every parameter. **Sparse MoE (Mixture of Experts)** replaces the giant SwiGLU block with many smaller experts plus a lightweight **Router** that activates **only the top-K experts per token** (e.g., 2 of 8 in Mixtral, or 8 of 256 + shared experts in DeepSeek-V3)—giving huge total capacity at a fraction of the FLOPs.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Sparse Mixture of Experts routing top-2 experts">
  <defs>
    <marker id="moe-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="36" width="110" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="63" y="60" font-weight="600">Token x</text>
    <text x="63" y="78" font-size="11" fill="var(--ran-color-text-secondary, #666)">Single vector</text>
    <path d="M118 62h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#moe-arr-en)" />
    <rect x="150" y="36" width="144" height="52" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="222" y="59" font-weight="600">Router gate</text>
    <text x="222" y="77" font-size="11" fill="var(--arche-teal, #0f766e)">Top-2: E1(0.65), E3(0.35)</text>
    <path d="M294 52 L352 24" stroke="var(--arche-teal, #0f766e)" stroke-width="2" marker-end="url(#moe-arr-en)" />
    <path d="M294 72 L352 96" stroke="var(--arche-teal, #0f766e)" stroke-width="2" marker-end="url(#moe-arr-en)" />
    <rect x="356" y="8" width="150" height="30" rx="7" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="431" y="27" font-weight="600">Expert 1 (active ✓)</text>
    <rect x="356" y="44" width="150" height="30" rx="7" fill="none" stroke="var(--ran-color-border, #ccc)" stroke-dasharray="4 3" />
    <text x="431" y="63" fill="var(--ran-color-text-secondary, #888)">Expert 2 (idle)</text>
    <rect x="356" y="80" width="150" height="30" rx="7" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="431" y="99" font-weight="600">Expert 3 (active ✓)</text>
    <path d="M506 23 L564 54" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" marker-end="url(#moe-arr-en)" />
    <path d="M506 95 L564 68" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" marker-end="url(#moe-arr-en)" />
    <rect x="568" y="36" width="162" height="52" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="649" y="59" font-weight="600">Weighted sum</text>
    <text x="649" y="77" font-size="11" fill="var(--ran-color-text-secondary, #666)">0.65·E1(x) + 0.35·E3(x)</text>
    <text x="370" y="126" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">High total knowledge capacity with low per-token FLOPs</text>
  </g>
</svg>
</figure>

To avoid **routing collapse** (every token piling onto one expert), MoE adds load-balancing loss (or dynamic bias) and often pairs routed experts with always-on **shared experts**.

## Run

\`\`\`bash
python chapters/01-inference/ep14_moe.py
\`\`\`

## Fix

- **Assuming MoE saves VRAM**: MoE saves *FLOPs*, not *memory*—all experts still reside in VRAM.

## Next

**MLA** (\`/mla/\`): compressing KV cache 10×+ further via low-rank latent projections.

`,
  },
{
    id: 'mla',
    ep: '15',
    title: 'MLA',
    summary: 'Compressing KV cache 10×+ beyond GQA: DeepSeek\'s Multi-Head Latent Attention with low-rank c_KV and decoupled RoPE.',
    script: 'chapters/01-inference/ep15_mla.py',
    partId: 'frontier',
    estimatedMinutes: 16,
    markdown: `## Idea

Even with GQA, KV cache dominates memory at 128K context on 671B models. **MLA (Multi-Head Latent Attention)** projects \`x\` into one compact low-rank latent vector **\`c_KV\`** (e.g., 512 dims) and caches *only* \`c_KV\`—cutting KV cache 10–20×—while placing RoPE on a tiny decoupled side key so up-projection matrices can be algebraically absorbed into \`W_q\` at inference.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Multi-Head Latent Attention KV compression">
  <defs>
    <marker id="mla-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="128" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="72" y="46" font-weight="600">Input x</text>
    <text x="72" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">7,168-D</text>
    <path d="M136 53h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#mla-arr-en)" />
    <rect x="166" y="18" width="212" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="272" y="46" font-weight="600">Compress → Latent c_KV</text>
    <text x="272" y="68" font-size="11" fill="var(--arche-teal, #0f766e)">512-D · cache ONLY this (10× smaller)</text>
    <path d="M378 53h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#mla-arr-en)" />
    <rect x="408" y="18" width="146" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="481" y="46" font-weight="600">Up-project K / V</text>
    <text x="481" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Absorb into W_q at infer</text>
    <path d="M554 53h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#mla-arr-en)" />
    <rect x="582" y="18" width="148" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="656" y="46" font-weight="600">Concat Decoupled RoPE</text>
    <text x="656" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">64-D position channel</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Matrix absorption folds W_uk into W_q so K never even needs to be materialized</text>
  </g>
</svg>
</figure>

## Run

\`\`\`bash
python chapters/01-inference/ep15_mla.py
\`\`\`

## Fix

- **Caching expanded \`K/V\` instead of \`c_KV\`**: defeats the entire memory benefit of MLA.

## Next

**Frontier checkpoints** (\`/frontier-ckpt/\`): mapping Mixtral and DeepSeek MoE/MLA weight names cleanly.

`,
  },
{
    id: 'device-quant-chat',
    ep: '16',
    title: 'Device · INT8 · Chat',
    summary: 'Hand-worked symmetric INT8 quantization (2× smaller than FP16), CUDA/MPS placement, and Llama 3.2\'s chat template.',
    script: 'chapters/01-inference/ep16_device_quant_chat.py',
    partId: 'infer',
    estimatedMinutes: 15,
    demo: 'chat',
    markdown: `## Idea

Running smoothly on a laptop takes three practical steps: moving tensors to **CUDA / Apple MPS**, shrinking weights 2× with **symmetric per-channel INT8 quantization**, and wrapping prompts in the exact **chat template** the Instruct model was trained with.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 120" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Symmetric INT8 weight quantization">
  <defs>
    <marker id="q-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="16" width="166" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="91" y="44" font-weight="600">FP16 weights</text>
    <text x="91" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">[-0.50, 0.25, 1.00]</text>
    <path d="M174 52h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#q-arr-en)" />
    <rect x="204" y="16" width="224" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="316" y="44" font-weight="600">Quantize (scale = max/127)</text>
    <text x="316" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">int8: [-64, 32, 127] · s=0.00787</text>
    <path d="M428 52h26" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#q-arr-en)" />
    <rect x="458" y="16" width="272" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="594" y="44" font-weight="600">Dequantize (q × scale)</text>
    <text x="594" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">[-0.504, 0.252, 1.000] · 50% VRAM!</text>
    <text x="370" y="110" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Because Decode is memory-bandwidth-bound, halving weights nearly doubles speed</text>
  </g>
</svg>
</figure>

## Run

\`\`\`bash
python chapters/01-inference/ep16_device_quant_chat.py
\`\`\`

## Fix

- **Quantizing RMSNorm or Embedding**: leave norms in FP16/FP32 and quantize only large \`Linear\` layers.

## Next

**Continuous batching** (\`/continuous-batching/\`): keeping GPU slots 100% full when serving concurrent users.

`,
  },
{
    id: 'continuous-batching',
    ep: '17',
    title: 'Continuous batching',
    summary: 'Why static batches idle waiting for the longest reply, and how iteration-level scheduling multiplies serving throughput.',
    script: 'chapters/01-inference/ep17_continuous_batching.py',
    partId: 'infer',
    estimatedMinutes: 14,
    demo: 'batch',
    markdown: `## Idea

In **static batching**, a 5-token reply sits idle waiting for a 500-token essay in the same batch to finish. **Continuous (iteration-level) batching** reschedules after *every* decode step: the moment Request A emits \`<EOS>\`, queued Request D steps straight into its slot.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 132" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Static vs Continuous batching timeline">
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="11.5" fill="var(--ran-color-text, #111)">
    <text x="14" y="22" font-weight="600" fill="var(--ran-color-text-secondary, #555)">Static batching (slot 1 idles while slot 2 finishes):</text>
    <rect x="14" y="30" width="160" height="24" rx="5" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="94" y="46" text-anchor="middle">Req A (short)</text>
    <rect x="178" y="30" width="380" height="24" rx="5" fill="none" stroke="var(--ran-color-border, #ccc)" stroke-dasharray="4 3" />
    <text x="368" y="46" text-anchor="middle" fill="var(--ran-color-text-secondary, #888)">Idle waiting for Req B...</text>
    <text x="14" y="80" font-weight="600" fill="var(--arche-teal, #0f766e)">Continuous batching (Req D fills the slot immediately on the next step):</text>
    <rect x="14" y="88" width="160" height="24" rx="5" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="94" y="104" text-anchor="middle">Req A (short)</text>
    <rect x="178" y="88" width="210" height="24" rx="5" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 22%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="283" y="104" text-anchor="middle">Req D slots right in</text>
    <rect x="392" y="88" width="330" height="24" rx="5" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 14%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="557" y="104" text-anchor="middle">Req E follows with zero bubble</text>
  </g>
</svg>
</figure>

Because Decode is bandwidth-bound on reading weights, running 16 active requests costs almost the same per step as running 1—yielding 5–10× higher throughput.

## Run

\`\`\`bash
python chapters/01-inference/ep17_continuous_batching.py
\`\`\`

## Fix

- **Shared \`start_pos\` across requests**: each active sequence in a continuous batch needs its own \`seq_len\` and KV slot.

## Next

**Paged KV · CUDA Graph** (\`/paged-cuda-graph/\`): eliminating KV memory fragmentation and Python kernel-launch overhead.

`,
  },
{
    id: 'sft-dpo',
    ep: '19',
    title: 'SFT · DPO',
    summary: 'Why base models keep completing prompts instead of answering: prompt-masked SFT and preference-based DPO with a frozen reference.',
    script: 'chapters/02-training/ep19_sft_dpo.py',
    partId: 'train',
    estimatedMinutes: 18,
    demo: 'train',
    markdown: `## Idea

A pretrained **Base Model** only knows how to continue text. **Post-training alignment** turns it into an assistant in two stages: **SFT** teaches it how to answer by masking prompt loss, and **DPO** nudges it toward preferred (\`chosen\`) over \`rejected\` replies while anchored to a frozen reference model.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Post-training alignment pipeline from Base to SFT to DPO">
  <defs>
    <marker id="sft-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="160" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="88" y="46" font-weight="600">Base Model</text>
    <text x="88" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Knows facts, only completes</text>
    <path d="M168 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sft-arr-en)" />
    <rect x="200" y="18" width="234" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="317" y="46" font-weight="600">1. SFT (Prompt-Masked)</text>
    <text x="317" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Mask prompt (-100) · CE on reply</text>
    <path d="M434 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sft-arr-en)" />
    <rect x="466" y="18" width="264" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="598" y="46" font-weight="600">2. DPO Preference Alignment</text>
    <text x="598" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">Boost chosen · suppress rejected · ref anchor</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Alignment steers existing knowledge; high-quality data beats blind training steps</text>
  </g>
</svg>
</figure>

### 1. SFT: mask prompt tokens with \`-100\`

[\`arche/train/sft.py\`](https://github.com/chaxus/arche/blob/main/arche/train/sft.py) computes cross-entropy **only on the assistant's reply**, masking user prompt positions with \`ignore_index = -100\` so the model learns how to respond instead of memorizing user questions.

### 2. DPO: preference pairs + frozen reference anchor

Given \`(prompt, chosen, rejected)\`, [\`arche/train/dpo.py\`](https://github.com/chaxus/arche/blob/main/arche/train/dpo.py) widens the log-probability margin of \`chosen\` over \`rejected\` relative to a **frozen \`reference\` copy** (scaled by \`β\`), preventing the policy from drifting into gibberish.

## Run

\`\`\`bash
python chapters/02-training/ep19_sft_dpo.py
\`\`\`

## Fix

- **Model gets dumber after SFT**: learning rate too high (use 5–10× lower LR than pretraining) or noisy demos.
- **Policy collapses in DPO**: make sure \`reference\` runs under \`torch.no_grad()\` and stays frozen.

## Next

**Case study: TXT heading & segmentation model** (\`/case-txt-toc/\`): applying model training to a real messy-text engineering problem.

`,
  },
{
    id: 'case-txt-toc',
    ep: '19b',
    title: 'Case: TXT Splitter Model',
    summary: 'When should you train a model? Full zero-black-box walkthrough from tokenization, embeddings, and pretraining tradeoffs to error analysis and ONNX INT8 deployment.',
    script: 'chapters/02-training/ep19b_txt_toc_classifier.py',
    partId: 'train',
    estimatedMinutes: 30,
    demo: 'txt-toc',
    markdown: `## Idea

After pretraining and SFT, learners naturally ask two questions: **beyond text completion and chat, what real engineering problems actually justify training a model?** And **how do tokenization, embeddings, pretraining, and Transformer blocks actually connect inside a small specialist model?**

This chapter walks step by step—without skipping a single link—through a real messy-text problem: **splitting tens of thousands of multilingual, rule-less \`.txt\` books into contiguous \`startIndex / endIndex\` JSON articles and classifying them**, from the decision ladder all the way to ONNX INT8 offline deployment.

### 1. Decision ladder: when should you train your own model?

Follow the four-step engineering ladder before touching a GPU:

| Tier | Best fit | Examples | Train a custom model? |
| --- | --- | --- | --- |
| **1. Deterministic rules** | Finite, exact patterns | JSON/CSV parsing, tax rules, structured logs | **No** — plain code is faster and exact |
| **2. Cloud LLM API + Prompt** | Small volume (dozens–thousands), shifting specs, open generation | Weekly reports, ad-hoc summaries | **No** — prompt and ship |
| **3. Tree models (LightGBM)** | Tabular numeric / categorical data | Forecasting, fraud detection, churn | **Train a tree model** — faster and stronger than deep nets |
| **4. Fine-tuned tiny specialist** | **Hit ≥ 2 signals below** | Messy TXT segmentation & classification, moderation, intent routing, OCR cleanup | **Yes — ideal fit** |

Train a specialist model when at least two signals hold: **① fuzzy semantics rules cannot enumerate**, **② high volume & tight latency/cost** (5 GB of books ≈ 1.5–2B tokens—far too expensive for cloud APIs), **③ clear measurable I/O**, and **④ offline / private / edge deployment**.

### 2. Connecting every block: where did tokenization, embeddings, and pretraining go?

Compare **Llama 3.2 1B** side by side with our **161 KB specialist model** and a **pretrained-backbone fine-tuned version**:

| Building block from earlier chapters | LLM (Llama 3.2 1B) | Our ultra-fast specialist (\`161 KB\`) | Full pretrained fine-tune (\`20–40 MB\`) |
| --- | --- | --- | --- |
| **02 Tokenizer** | Byte BPE (128K vocab) | **Char 1-gram / 2-gram hash tokenizer** mapping text fragments to integer IDs | Pretrained multilingual BPE / WordPiece tokenizer |
| **03 Embedding** | \`nn.Embedding(128256, 2048)\` | **\`nn.Embedding(2048, 32)\` lookup + mean pool**, concatenated with layout features | Pretrained \`nn.Embedding(vocab, 384)\` |
| **18 Pretraining** | Trillions of tokens next-token prediction | **Skipped (supervised from scratch)**: learns layout rhythm + common heading words from hundreds of books | **Reuses an open pretrained backbone** (someone else paid for pretraining; we fine-tune in minutes) |
| **04–07 Transformer backbone** | 16-layer **Causal Decoder** (generates token by token) | 2-layer **Bidirectional Encoder** (reads 64 lines at once, both before and after) | 6-layer Bidirectional Encoder (e.g. \`MiniLM\` / \`bge-small\`) |
| **Head & loss** | \`Linear(2048, 128256)\` next-token CE | **\`Linear(48, 2)\` binary head** + class-weighted CE | \`Linear(384, 2)\` head + fine-tuning |

**When can you skip pretraining, and when is a pretrained backbone essential?**
- Most book headings carry clear **contextual rhythm and layout contrast** (blank-line isolation, sudden length drop, common heading cues), so our 161 KB model trained from scratch in 1 minute already hits \`F1 = 0.935\`.
- For extreme cases with **no blank lines and identical length to body text** where only world/semantic knowledge separates a heading from an ingredient list (e.g., an essay title vs. two herb names in a classical medical recipe), a from-scratch 161 KB model has never learned those word meanings—that is when loading a **pretrained backbone** and fine-tuning a classification head pushes F1 to \`0.97+\`.

### 3. The complete 6-step end-to-end pipeline

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="End-to-end TXT heading segmentation and ONNX deployment pipeline">
  <defs>
    <marker id="toc-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="128" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="72" y="47" font-weight="600">1. Decode & Spans</text>
    <text x="72" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">Auto-encoding · start/end</text>
    <path d="M136 54h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#toc-arr-en)" />
    <rect x="164" y="18" width="166" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="247" y="47" font-weight="600">2. Tokenize + Embed</text>
    <text x="247" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">n-gram lookup · layout feats</text>
    <path d="M330 54h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#toc-arr-en)" />
    <rect x="358" y="18" width="174" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="445" y="47" font-weight="600">3–5. Encoder & Iterate</text>
    <text x="445" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">64-line window · error analysis</text>
    <path d="M532 54h24" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#toc-arr-en)" />
    <rect x="560" y="18" width="172" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="646" y="47" font-weight="600">6. Smooth + ONNX INT8</text>
    <text x="646" y="69" font-size="11" fill="var(--ran-color-text-secondary, #666)">Book smoothing → JSON</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Model handles fuzzy context; deterministic code owns exact offsets & zero-loss slicing</text>
  </g>
</svg>
</figure>

#### Step 1: Auto-decoding & exact offset tracking
Neural networks are poor at counting exact character indices. Let deterministic code auto-detect \`UTF-8 / UTF-16 / GB18030\` and record \`(line_no, text, start, end)\` for every line; the model only scores each \`line_no\`, and code stitches contiguous spans with zero bytes lost.

#### Step 2: Tokenization → Embedding lookup → Implicit layout features
Trace one line (\`"THE STAR"\`) into tensors:
1. **Char n-gram hash tokenizer**: split into 1-grams and 2-grams (\`['t','h','e',...,'th','he',...]\`), hash each into \`1..2047\` (\`0\` = pad), pad to length 16—works across Chinese, English, and numbers with zero vocab file.
2. **Embedding lookup + mean pooling**: look up \`nn.Embedding(2048, 32)\` and average non-pad slots into a **32-D text vector** (initialize with small variance like \`std=0.05\` on small datasets so unseen hash buckets do not drown out layout signals).
3. **Concatenate implicit layout features**: 10–18 zero-cost signals per line—length ratio vs. neighboring 3 lines, blank lines before/after, sentence-ending punctuation, leading quote, uppercase ratio, and **whether the previous line ended cleanly with sentence punctuation** (killing hard-wrapped line tails).

#### Step 3: Data engineering & leak-free splits (70% of the win)
- **Weak supervision**: strip existing markup or standard \`Chapter\` headers for free positives;
- **LLM distillation**: label 100–200 hard, rule-less books once with a strong LLM;
- **Hard negatives**: deliberately include short dialogue, poems, front-matter TOC blocks, and scraped nav noise;
- **Split strictly by book + class weighting**: 80% train books / 20% unseen val books (never mix lines from the same book), and use \`CrossEntropyLoss(weight=[1.0, 4.0])\` so the model cannot cheat by predicting all zeros.

#### Step 4: Bidirectional Transformer Encoder & training loop
- Feed 64 consecutive lines as \`(Batch, 64, d_model)\` into a **bidirectional** \`TransformerEncoder\`, scoring all 64 lines in one forward pass (50–100× faster than an autoregressive Decoder).
- **Positional bias tip**: on tiny 3-book demos, use translation-invariant \`nn.Conv1d(kernel_size=3, padding=1)\` so the net does not memorize exact line indices; on real multi-book corpora, use \`pos_emb\` + **50% overlapping sliding windows (stride=32)** at inference to eliminate window-edge blindness.

#### Step 5: Evaluation, error analysis & 3-iteration real benchmark

Track **Precision**, **Recall**, and **F1** (never raw Accuracy). Across a real 23,000-book (5.16 GB) multilingual TXT archive (trained 15–70s on Apple Silicon MPS, evaluated on pure CPU ONNX INT8):

| Iteration & model | Train / Unseen Val (by book) | ONNX INT8 size | CPU throughput | Unseen-book metrics |
| --- | --- | --- | --- | --- |
| **v1 TOC splitter** | 48 / 12 books (1.88M chars) | **157.1 KB** | 4.03M chars/sec | \`P=0.805\` / \`R=0.825\` / **\`F1=0.815\`** |
| **v2 + more books + smoothing** | 192 / 48 books (5.36M chars) | **157.2 KB** | 3.53M chars/sec | \`P=0.843\` / \`R=0.905\` / **\`F1=0.873\`** |
| **v3 + pos_emb + hard-wrap + overlap** | 192 / 48 books (same split) | **161.4 KB** | 2.92M chars/sec (1.84s) | \`P=0.920\` / \`R=0.950\` / **\`F1=0.935\`** (\`th=0.80\`) |
| **6-class category net** | 288 / 72 books (FastText hash emb) | **133.6 KB** | \`< 1 ms/book\` | Unseen accuracy **87.5%** (combined: **295 KB**) |

Adding just **4.2 KB** lifted F1 by **+12 points (0.815 → 0.935)** purely via inspecting real FP/FN rows:
1. **v1 → v2 (+5.8 F1)**: added **book-level style consistency smoothing** (removing a 5-char letter sign-off FP in a 540K-char novel) and 45 single-title uppercase English short stories (fixing \`THE STAR\`).
2. **v2 → v3 (+6.2 F1, cutting FP and FN in half)**: added \`pos_emb\`, 4 hard-wrap/metadata features (wiping out 40-char hard-wrapped classical text tails), and 50% overlapping sliding windows.

#### Step 6: Book-level post-processing, JSON output & ONNX INT8 deployment

1. **Book-level post-processing**: drop dense front-matter TOC blocks (headings < 60 chars apart), apply book-level style consistency smoothing, and emit contiguous zero-loss JSON (plus optional UTF-8 \`byteStart / byteEnd\` for instant \`seek\` on 40 MB anthologies):

\`\`\`json
{
  "file": "book.txt",
  "encoding": "utf-8",
  "category": "Novel",
  "totalChars": 541306,
  "articles": [
    { "index": 0, "title": "Preamble", "startIndex": 0, "contentStart": 0, "endIndex": 5284, "charCount": 5284 },
    { "index": 1, "title": "Chapter 1", "startIndex": 5284, "contentStart": 5294, "endIndex": 31173, "charCount": 25879 }
  ]
}
\`\`\`

2. **Export to ONNX + INT8 dynamic quantization (zero PyTorch runtime)**: shrink weights ~3× and run on CPU from Python, Node.js, Rust, or desktop apps:

\`\`\`python
import torch, onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

torch.onnx.export(
    model.eval().cpu(),
    (torch.zeros(1, 64, 18), torch.zeros(1, 64, 16, dtype=torch.long)),
    "toc_v3.fp32.onnx",
    input_names=["layout", "char_ids"],
    output_names=["logits"],
    opset_version=17,
)
quantize_dynamic("toc_v3.fp32.onnx", "toc_v3.int8.onnx", weight_type=QuantType.QInt8)

# Production inference (zero PyTorch dependency!)
sess = ort.InferenceSession("toc_v3.int8.onnx", providers=["CPUExecutionProvider"])
logits = sess.run(None, {"layout": layout_np, "char_ids": char_ids_np})[0]
\`\`\`

The companion script \`ep19b_txt_toc_classifier.py\` (~300 lines, \`29,314\` params) implements the entire chain: **char n-gram tokenizer → \`nn.Embedding\` lookup → layout concat → local Conv1d + Bidirectional Transformer → class-weighted training → book smoothing → JSON**.

### Quick self-check

1. Why use a 161 KB bidirectional Encoder instead of a 1B autoregressive Decoder to segment tens of thousands of TXT books?
2. Why is splitting one book's first 80% of lines into train and last 20% into val a serious bug?

<details>
<summary>Show answers</summary>

1. An Encoder scores 64 lines in one pass (50–100× faster, >1000× smaller) while deterministic code tracks exact offsets without hallucinating indices.
2. Data leakage: the model memorizes that book's formatting and drops sharply on unseen books. Always split by book.

</details>

## Run

Run the built-in multi-style demo and observe tokenization, embedding, training loss, \`F1 = 1.00\` on an unseen book, and JSON output:

\`\`\`bash
python chapters/02-training/ep19b_txt_toc_classifier.py
\`\`\`

Or test it directly on any local \`.txt\` file (auto-detects UTF-8 / UTF-16 / GB18030):

\`\`\`bash
python chapters/02-training/ep19b_txt_toc_classifier.py --file path/to/your_book.txt
\`\`\`

## Next

**KV cache** (\`/kv-cache/\`): move into Part 3 to make serving and decoding fast.

`,
  },
{
    id: 'frontier-ckpt',
    ep: '20',
    title: 'Frontier checkpoints',
    summary: 'Mapping real-world MoE/MLA weight names (such as Mixtral w1/w2/w3) with strict round-trip verification.',
    script: 'chapters/02-training/ep20_frontier_ckpt.py',
    partId: 'frontier',
    estimatedMinutes: 14,
    markdown: `## Idea

Open frontier labs use different naming schemes for experts (Mixtral uses \`w1/w2/w3\`; Qwen/DeepSeek use \`gate_proj/down_proj/up_proj\`). A clean, strict **key remapper** ensures every expert weight lands in the right slot—failing loudly on any missing key rather than leaving random experts behind.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 116" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Mixtral to arche expert key mapping">
  <defs>
    <marker id="fc-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="10" y="16" width="286" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="153" y="42" font-weight="600">Mixtral checkpoint keys</text>
    <text x="153" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">...experts.{e}.{w1, w2, w3}.weight</text>
    <path d="M296 52h52" stroke="var(--arche-teal, #0f766e)" stroke-width="1.8" marker-end="url(#fc-arr-en)" />
    <text x="322" y="42" font-size="11" fill="var(--arche-teal, #0f766e)">remap</text>
    <rect x="352" y="16" width="378" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="541" y="42" font-weight="600">arche unified keys (strict=True)</text>
    <text x="541" y="66" font-size="11" fill="var(--ran-color-text-secondary, #666)">w1→gate_proj · w2→down_proj · w3→up_proj</text>
    <text x="370" y="108" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">Always fail loudly on missing keys—never leave silent random experts</text>
  </g>
</svg>
</figure>

## Run

\`\`\`bash
python chapters/02-training/ep20_frontier_ckpt.py
\`\`\`

## Fix

- **Swapping \`w1\` and \`w3\`**: in Mixtral, \`w1\` is \`gate_proj\` (SiLU), \`w2\` is \`down_proj\`, and \`w3\` is \`up_proj\`.

## Next

**Sharded MoE / MLA** (\`/sharded-frontier/\`): streaming multi-hundred-GB weights via \`index.json\`.

`,
  },
{
    id: 'sharded-frontier',
    ep: '22',
    title: 'Sharded MoE / MLA',
    summary: 'Loading 100GB+ frontier weights without blowing up RAM: model.safetensors.index.json and streaming shard loading.',
    script: 'chapters/02-training/ep22_sharded_frontier.py',
    partId: 'frontier',
    estimatedMinutes: 14,
    markdown: `## Idea

Frontier checkpoints (70B–671B) span hundreds of gigabytes—too large for one file or one RAM copy. Labs split them into ~5 GB \`.safetensors\` shards indexed by **\`model.safetensors.index.json\`** (\`weight_map\`), letting loaders stream one shard at a time directly into target layers.

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 120" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Sharded safetensors loading via index.json">
  <defs>
    <marker id="sh-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="212" height="70" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="114" y="45" font-weight="600">index.json (weight_map)</text>
    <text x="114" y="67" font-size="11" fill="var(--ran-color-text-secondary, #666)">tensor name → shard file</text>
    <path d="M220 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sh-arr-en)" />
    <rect x="252" y="18" width="212" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="358" y="45" font-weight="600">Stream shard by shard</text>
    <text x="358" y="67" font-size="11" fill="var(--ran-color-text-secondary, #666)">00001..00064.safetensors</text>
    <path d="M464 53h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#sh-arr-en)" />
    <rect x="496" y="18" width="234" height="70" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="613" y="45" font-weight="600">Copy into target layer</text>
    <text x="613" y="67" font-size="11" fill="var(--ran-color-text-secondary, #666)">Release immediately · low RAM</text>
    <text x="370" y="110" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">You have completed the full arche path from first principles to frontier MoE/MLA!</text>
  </g>
</svg>
</figure>

## Run

\`\`\`bash
python chapters/02-training/ep22_sharded_frontier.py
\`\`\`

## Fix

- **Merging all shards into one giant dict first**: doubles peak host RAM; stream one shard at a time and release handles immediately.

## Next

**Home** (\`/\`): congratulations on finishing \`arche\`! Pick a real dataset (like Chapter \`19b\`) and train your first specialist model.

`,
  },
{
    id: 'paged-cuda-graph',
    ep: '23',
    title: 'Paged KV · CUDA Graph',
    summary: 'Borrowing OS virtual-memory paging to eliminate KV fragmentation, and using CUDA Graphs to erase Python launch overhead.',
    script: 'chapters/01-inference/ep23_paged_cuda_graph.py',
    partId: 'infer',
    estimatedMinutes: 16,
    markdown: `## Idea

Pre-allocating contiguous max-length KV buffers wastes over 60% of GPU memory. Modern serving engines (vLLM, SGLang) pair **PagedAttention** (fixed 16-token physical KV blocks mapped via a lightweight block table, slashing fragmentation below 4% and enabling prefix sharing) with **CUDA Graphs** (recording a fixed-shape decode step once and replaying it in microseconds without Python overhead).

<figure style="overflow-x:auto;margin:1.25rem 0">
<svg viewBox="0 0 740 124" style="width:100%;min-width:560px;height:auto;display:block" role="img" aria-label="Paged KV cache logical blocks mapped to physical GPU memory pool">
  <defs>
    <marker id="pg-arr-en" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M1 1l8 4-8 4z" fill="var(--ran-color-text-secondary, #555)" />
    </marker>
  </defs>
  <g font-family="var(--ran-font-family, system-ui, sans-serif)" font-size="12" fill="var(--ran-color-text, #111)" text-anchor="middle">
    <rect x="8" y="18" width="184" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="100" y="44" font-weight="600">Logical blocks</text>
    <text x="100" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[B0 (16 tok)] [B1 (16 tok)]</text>
    <path d="M192 54h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pg-arr-en)" />
    <rect x="224" y="18" width="184" height="72" rx="10" fill="color-mix(in srgb, var(--arche-teal, #0f766e) 12%, var(--arche-paper-deep, #f4f1ea))" stroke="var(--arche-teal, #0f766e)" />
    <text x="316" y="44" font-weight="600">Block Table</text>
    <text x="316" y="68" font-size="11" fill="var(--arche-teal, #0f766e)">B0 → Phys #7 · B1 → #2</text>
    <path d="M408 54h28" stroke="var(--ran-color-text-secondary, #555)" stroke-width="1.6" marker-end="url(#pg-arr-en)" />
    <rect x="440" y="18" width="290" height="72" rx="10" fill="var(--arche-paper-deep, #f4f1ea)" stroke="var(--ran-color-border, #ddd)" />
    <text x="585" y="44" font-weight="600">Physical GPU Pool (non-contiguous)</text>
    <text x="585" y="68" font-size="11" fill="var(--ran-color-text-secondary, #666)">[#0] [#1] [#2:B1] ... [#7:B0] alloc on demand</text>
    <text x="370" y="112" font-size="11.5" fill="var(--ran-color-text-secondary, #666)">OS virtual-memory paging for KV cache: &lt;4% waste + instant prefix sharing</text>
  </g>
</svg>
</figure>

## Run

\`\`\`bash
python chapters/01-inference/ep23_paged_cuda_graph.py
\`\`\`

## Fix

- **Dynamic shapes or \`.item()\` inside CUDA Graph capture**: capture requires static buffers padded to fixed bucket sizes (\`1, 2, 4, 8\`).

## Next

**MoE** (\`/moe/\`): entering Part 4 (Frontier Map) to unpack Mixture-of-Experts and Multi-Head Latent Attention.

`,
  },

];
