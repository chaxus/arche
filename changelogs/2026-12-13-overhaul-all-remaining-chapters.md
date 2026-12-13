# 2026-12-13 — Overhaul All 24 Remaining Chapters (03–23) with Zero-Background Pedagogy & Inline SVGs

## Background & Goals

Following the overhaul of Part 0 (`00a`–`00f`), Chapter `01` (`overview`), Chapter `02` (`tokenizer`), and Chapter `19b` (`case-txt-toc`), the remaining 24 chapters across Parts 1–4 (`03` through `23`) still used brief shorthand notes without hand-worked numeric examples or visual diagrams. The goal was to bring every single chapter in the entire 33-chapter bilingual curriculum up to the same zero-background, visual, self-contained standard.

## Decisions, Options Considered, and Tradeoffs

- Organized the 24 chapters into 5 thematic batches so transitions, terminology, and diagrams stay consistent end to end:
  1. **Foundations & Pretraining (`03`, `18`, `18b`, `18c`, `18d`)**: `5×3` embedding table lookup & tied-weight VRAM math; shift-by-1 next-token & `-ln(p)` cross-entropy intuition; Padding vs Packing with `<EOS>`; AdamW + Warmup/Cosine + grad clip/accum; Chinchilla vs modern over-training (9T tokens for 1B) & 3D parallelism (DP/TP/PP).
  2. **Core Llama 3.2 1B Trunk (`04`, `05`, `06`, `07`, `08`, `09`)**: `[3, 4]` hand-worked RMSNorm; 2D clock-hand RoPE & `(m - n)θ` relative distance; MHA vs GQA (4× smaller KV cache) vs MQA; SwiGLU soft-gate scalar trace; Pre-Norm residual highway; full 1.24B parameter budget table.
  3. **Weights, Generation, Parity & Alignment (`10`, `11`, `21`, `19`)**: `.safetensors` zero-copy mmap & `strict=True` key mapping; Temperature (`T=0.5 / 1.0 / 2.0`), Top-k & Top-p hand-worked probabilities; differential logits alignment against Hugging Face (`FP32 < 1e-4`, `BF16 < 2e-2`); prompt-masked SFT (`-100`) & DPO with frozen reference anchor.
  4. **Inference & Serving (`12`, `13`, `16`, `17`, `23`)**: Prefill vs Decode & exact `32 KB/token` Llama 3.2 1B KV cache math; Llama 3 piecewise RoPE frequency scaling; symmetric INT8 weight quantization trace (`[-0.50, 0.25, 1.00]`) & chat template; Static vs Continuous batching timeline; PagedAttention logical-to-physical block table & CUDA Graph static replay.
  5. **Frontier Map (`14`, `15`, `20`, `22`)**: Sparse MoE top-K routing, load balancing & shared experts; DeepSeek MLA low-rank `c_KV` compression + decoupled RoPE & matrix absorption; Mixtral `w1/w2/w3` → `arche` strict key remapping; sharded `model.safetensors.index.json` streaming loader.
- Every single chapter now includes a theme-aware inline `<figure><svg>` diagram with zero blank lines inside `<figure>`, strict `--arche-paper-deep` / `--arche-teal` / `--ran-color-*` tokens, concrete troubleshooting in `## 翻车` / `## Fix`, and full EN/CN parity.

## File-Level Summary

- `web/src/content/cn.ts` & `web/src/content/en.ts`: Overhauled all 24 remaining chapters (`embedding`, `pretrain`, `pretrain-data`, `pretrain-optim`, `pretrain-scale`, `rmsnorm`, `rope`, `gqa`, `swiglu`, `block`, `stack`, `weights`, `generate`, `hf-align`, `sft-dpo`, `kv-cache`, `rope-scaling`, `device-quant-chat`, `continuous-batching`, `paged-cuda-graph`, `moe`, `mla`, `frontier-ckpt`, `sharded-frontier`).
- `changelogs/2026-12-13-overhaul-all-remaining-chapters.md` & `changelogs/README.md`: Added this changelog entry and index row.

## Pitfalls Encountered & Resolutions

- Some chapter objects in `cn.ts` / `en.ts` have trailing properties (`demo`, `latex`) after `markdown: \`...\``; matching the closing `\n[ \t]*\`,\` preserved all metadata fields intact across all 33 chapters.

## Verification Commands & Outcomes

- `cd web && npm run lint:content` → `ok: 33 chapters (strict-template)`
- `cd web && npm run build` → `tsc --noEmit` clean, `vite build` succeeded in `1.39s`, `verify-dist ok: 68 html pages, 66 markdown endpoints, sitemap + llms + meta.json verified`
- Audited all 27 main chapters in `cn.ts`: 27/27 have inline `<svg>` diagrams, 0 raw `mermaid` fences remain.

## Remaining Follow-ups / Leftovers

- Final pre-deploy holistic polish:
  - Fixed `ep10_weights.py` → `ep10_load_weights.py` in Chapter `10` (`cn.ts` & `en.ts`) discovered during full-repo script-reference audit.
  - Synced `README.md` with Chapter `19b` (`ep19b_txt_toc_classifier.py`).
  - Added `.lesson-prose ol li::marker` lining/tabular numerals and `.lesson-prose figure` responsive touch-scroll styling in `web/src/styles.css`.
  - Pushed to `origin/main` to deploy `arche.chaxus.com`.
