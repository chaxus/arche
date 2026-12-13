# arche

**ἀρχή** — origin, first principle.

**From zero toward frontier-ready—one path.** See what a chatbot computes by writing one: grow tables, learn **next-token training**, hand-write the dense trunk, align, serve, then map MoE/MLA. **Llama 3.2 ~1B** is the running example. Site: **[arche.chaxus.com](https://arche.chaxus.com)** (EN / 中文).

从零对接前沿——一条路：建表 → **猜词训练** → 手写 dense 积木 → 对齐 → 服务 → 前沿地图。**Llama 3.2 ~1B** 是贯穿例子。学习站：[arche.chaxus.com/cn/](https://arche.chaxus.com/cn/)。

| Plain path | What’s inside |
| --- | --- |
| **1 Tables, next-token train, dense bricks** | Tokenizer → embedding → **objective → data → optim → scale** → RMSNorm…stack → load/generate → HF check |
| **2 Align & apply** | SFT / DPO — steer after the base next-token skill, plus a real-world TXT heading-segmentation specialist model (`ep19b`) |
| **3 Generate & serve faster** | KV cache, RoPE scaling, device/quant/chat, continuous batching, paged KV / CUDA Graph |
| **4 Frontier structures** | MoE, MLA, frontier checkpoints, sharded loads |

In-course = runnable principles + a map into tip papers and engines. Full production stacks (vLLM-class, huge trainers, multimodal) are the **next** climb—with that map, not from zero.

**New here?** Open the site → **Continue** / Part 0, then `python chapters/00-start/ep00_check_setup.py`.

- License: [Apache-2.0](LICENSE)

## Why Llama 3.2 ~1B as the example

**Frontier dense architecture, teachable scale, cleanest baseline.**

Llama 3.2 is the small open sibling of Meta’s **Llama 3** line—the lowest common denominator of modern open dense LLMs: **Byte BPE, pre-RMSNorm, RoPE (with long-context scaling), GQA, SwiGLU, bias-free linears**. You are not learning a 2019 classroom toy net.

- **Architecture** = current frontier-shaped dense trunk (what you will recognize across Llama / Qwen / Mistral-class models and vLLM / SGLang serving code)
- **Scale ~1B (~2.5 GB weights, 16 layers, 2048 dim, 32 Q / 8 KV)** = fits on a laptop for real `from_pretrained` loading, generation, and layer-by-layer HF logits alignment—unlike 8B+ (~16 GB) or tiny scratch toys with no industry weights
- **Official tokenizer + weights** = fair handwritten vs industry check (`ep10` / `ep11` / `ep21`)
- **Dense first** = MoE / MLA come later in Part 4 as dedicated primers, not Day-1 complexity

### Why not another model as the Day-1 trunk?

| Alternative | Why not as the Day-1 trunk | How `arche` handles it |
| --- | --- | --- |
| **GPT-2 / nanoGPT** | 2019 architecture (absolute PE, LayerNorm, MHA, GELU, biases) — misses modern GQA / RoPE / RMSNorm / SwiGLU | Replaced by Llama 3.2 as the modern dense baseline |
| **7B / 8B / 70B** | Heavy downloads (~16 GB+ for 8B) and slow local CPU/laptop alignment runs | Same brick set at ~1B (~2.5 GB), numbers stay countable |
| **DeepSeek V2/V3 / Mixtral** | Adds **MoE routing** + **MLA latent KV compression** on Day 1, obscuring the core decoder trunk | Covered explicitly in Part 4 ([`arche/moe.py`](arche/moe.py), [`arche/mla.py`](arche/mla.py)) after the dense trunk |
| **Gemma 2 / 3** | Family-specific quirks (embedding × $\sqrt{d}$, logit soft-capping, 4 RMSNorms/layer, alternating sliding window) | Avoided in the trunk to keep the core recipe clean and general |
| **Qwen 2.5 (0.5B / 1.5B)** | Nearly isomorphic to Llama 3, mainly adding QKV `bias=True`; Llama 3.2 is strictly bias-free and the de facto reference layout in HF / vLLM / llama.cpp | Once you write Llama 3.2, reading or adapting Qwen is trivial |

Not “best chatbot,” not “train 70B at home”—one clean recipe for from-zero writing and industry-shaped reading.

## Quick start

Recommended (modern standard via [`uv`](https://docs.astral.sh/uv/) + `pyproject.toml`):

```bash
git clone https://github.com/chaxus/arche.git
cd arche
uv sync --extra dev
uv run python chapters/00-start/ep00_check_setup.py
```

Or with Python's built-in `venv` + `pip`:

```bash
git clone https://github.com/chaxus/arche.git
cd arche
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run chapters (each script is standalone). Order below matches the **from-zero site path** (next-token train early, then bricks, then align/serve):

```bash
python chapters/00-start/ep00_check_setup.py
python chapters/01-inference/ep01_overview.py
python chapters/01-inference/ep02_teach_bpe.py          # tiny tokenizer table (no HF)
python chapters/01-inference/ep03_embedding.py          # gather + one toy update
python chapters/02-training/ep18_pretrain.py            # next-token loop (writes floats)
python chapters/01-inference/ep04_rmsnorm.py
python chapters/01-inference/ep05_rope.py
python chapters/01-inference/ep06_gqa.py
python chapters/01-inference/ep07_swiglu.py
python chapters/01-inference/ep08_block.py
python chapters/01-inference/ep09_stack.py
python chapters/02-training/ep19_sft_dpo.py             # align after base skill
python chapters/02-training/ep19b_txt_toc_classifier.py # real-world specialist model case study
python chapters/01-inference/ep12_kv_cache.py           # serve
python chapters/01-inference/ep13_rope_scaling.py
python chapters/01-inference/ep16_device_quant_chat.py
python chapters/01-inference/ep17_continuous_batching.py
python chapters/01-inference/ep23_paged_cuda_graph.py
python chapters/01-inference/ep14_moe.py                # frontier
python chapters/01-inference/ep15_mla.py
python chapters/02-training/ep20_frontier_ckpt.py
python chapters/02-training/ep22_sharded_frontier.py
```

Tokenizer / weights / generation / HF align need the official Llama 3.2 artifacts (Hugging Face gated). After you accept the license:

```bash
huggingface-cli login
python chapters/01-inference/ep02_tokenizer.py
python chapters/01-inference/ep10_load_weights.py
python chapters/01-inference/ep11_generate.py
python chapters/01-inference/ep21_hf_align.py
```

Optional HF logits alignment (skipped in CI without weights):

```bash
ARCH_HF_ALIGN=1 pytest tests/test_align_hf.py -q
```

Mainland network tip:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## Site

```bash
cd web && npm install && npm run dev
```

Open the printed local URL (CN: `/cn/`). Content lives in `web/src/content/beginner/{en,cn}/`; `python tools/apply_beginner_md.py` injects into `en.ts` / `cn.ts`.
