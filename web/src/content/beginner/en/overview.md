## Idea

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

1. **Hardware parallelism on GPUs**: A Python `list` scatters objects across memory, forcing the CPU to loop over them one by one. A Tensor packs thousands of floats of the same type into one contiguous block of memory so a GPU's thousands of cores can compute them **in a single parallel step**, often 1,000× faster.
2. **One unified math operation + automatic differentiation**: Strip away the jargon and over 90% of an LLM is a single linear-algebra operation—**matrix multiplication (weighted sums)**. Packing data into tensors turns an entire batch of sentences into one line, `Y = X @ W`, and lets PyTorch automatically compute gradients for every weight during training.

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

Let us compute one tiny matrix multiplication by hand. Suppose we have 2 tokens with 3 features each—an input matrix `X` of shape `(2, 3)`—and a weight matrix `W` of shape `(3, 2)` that converts those 3 features into scores for 2 candidate words:

```text
Input X (2, 3)            Weight W (3, 2)         Output Y = X @ W (2, 2)
token 1: [1, 0, 2]   ×    [[ 2,  1],       =      token 1 scores: [4, 7]
token 2: [0, 3, 1]         [ 0, -1],              token 2 scores: [1, 0]
                           [ 1,  3]]
```

Every output number is a **dot product**: multiply a row on the left by a column on the right, element by element, and sum them up (measuring how closely two vectors align, or taking a weighted sum of features):

- Token 1, score 1: `1×2 + 0×0 + 2×1 = 4`
- Token 1, score 2: `1×1 + 0×(-1) + 2×3 = 7`
- Token 2, score 1: `0×2 + 3×0 + 1×1 = 1`
- Token 2, score 2: `0×1 + 3×(-1) + 1×3 = 0`

Notice the shape rule: **`(..., M, K) @ (K, N) → (..., M, N)`**—the matching inner dimension `K` collapses when multiplied and summed, leaving the outer dimensions. In Llama 3.2 1B, the final scoring step is `(2, 5, 2048) @ (2048, 128256) → (2, 5, 128256)`: the exact same arithmetic as `1×2 + 0×0 + 2×1 = 4`, just scaled up a thousandfold. For a geometric refresher on vectors, dot products, non-square matrices, and affine layers, see [Linear algebra: from geometric intuition to LLM matrix math](https://chaxus.com/notes/math/linear_algebra/).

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

- **Why Step 1 (Token IDs)?** Matrix multiplication only operates on numbers, not raw characters, so text is split into integer IDs: 2 sentences × 5 tokens gives `(2, 5)`.
- **Why Step 2 (Table lookup instead of raw IDs)?** Raw IDs carry fake numeric order—"cat" (ID 200) is not twice "dog" (ID 100). Replacing each ID with **2,048 floats** places every token as a point in 2,048-D space where related words live near each other, yielding `(2, 5, 2048)`.
- **Why Step 3 (16 processing layers)?** Out of the table, "bank" in "river bank" and "bank account" has the exact same vector. Stacking 16 `TransformerBlock` layers—each letting tokens **look at context** (attention) and then **process features** (feed-forward)—refines every token's vector from local phrases in early layers to sentence-level reasoning in deep layers.
- **Why Step 4 (Vocab scoring)?** Taking the dot product of the final 2,048-D vector against all 128,256 vocabulary vectors yields one score per candidate word; the highest score wins.

Treat the acronyms inside each block (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`) as four black-box parts for now; Chapters 4–7 open and build them one by one.

### Why `config.py` has these exact numbers

[arche/config.py](https://github.com/chaxus/arche/blob/main/arche/config.py) on the right is just the **size spec** for the pipeline above. Focus on these four numbers first—and notice the engineering tradeoffs behind them:

| Field | Llama 3.2 1B | Llama 3.2 3B | Meaning & why this size |
| --- | --- | --- | --- |
| `vocab_size` | `128,256` | `128,256` | Vocabulary size. Expanded from GPT-2's 50K so multilingual text and code split into fewer tokens and run faster |
| `embed_dim` | `2,048` | `3,072` | Floats per token. Too small cannot hold rich semantics; too large explodes compute quadratically; 2,048 is the 1B sweet spot |
| `num_layers` | `16` | `28` | Stacked processing layers. Wider alone hurts multi-step reasoning; scaling laws (Ch. 18d) grow depth and width together |
| `max_seq_len` | `131,072` | `131,072` | Maximum context length in tokens (~128K) |

The remaining fields (`num_heads`, `num_kv_heads`, `intermediate_dim`, `rope_theta`) tune attention grouping, feed-forward width, and position encoding; revisit them in Chapters 5–7.

### Why "1B" and why ~2.5 GB?

"Parameters" are simply all the tunable floats inside those weight matrices `W`. Grade-school multiplication verifies the headline size:

- **Vocabulary table**: `128,256 words × 2,048 floats ≈ 263M` (reused by the final scoring step, not stored twice).
- **16 processing layers**: Each layer holds ~`60.8M` floats (~10.5M for reading context + ~50.3M for independent processing), totaling ~`973M`.
- **Total**: `263M + 973M ≈ 1.24B` parameters—hence **"1B model"**.
- **Memory footprint**: At **2 bytes** per float (`BF16`), `1.24B × 2 bytes ≈ 2.47 GB`, small enough for an everyday laptop.

## Run

Print the full `llama32_1b()` and `llama32_3b()` config specs in your terminal (this prints sizes only—no chat yet):

```bash
uv run python chapters/01-inference/ep01_overview.py
```

If you used `venv + pip`, activate `.venv` first and run `python chapters/01-inference/ep01_overview.py`. You can also run the config unit tests to verify every dimension check passes:

```bash
uv run pytest tests/test_config.py -q
```

## Next

Move on to [Tokenizer](/tokenizer/) to split real text into the integer IDs from Step 1.
