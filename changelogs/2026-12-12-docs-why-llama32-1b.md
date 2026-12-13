# 2026-12-12 — Enrich "Why Llama 3.2 ~1B" Docs & Part 0 Welcome Chapter

## Background & Goals

Readers arriving at the repo `README.md`, Part 0 (`start-welcome`), or Chapter 1 (`overview`) often ask why `arche` uses **Llama 3.2 ~1B** instead of GPT-2, 7B/8B models, Qwen 2.5, Gemma 2/3, or DeepSeek V2/V3. The existing copy stated the conclusion briefly without contrasting concrete alternatives, and `start-welcome` was short enough that it had only two `##` headings (so the right-hand TOC did not showcase the full chapter structure).

## Decisions & Tradeoffs

- Kept the tone direct and first-principles across all three touchpoints (`README.md`, `start-welcome`, `overview`) while adding a compact comparison table covering **GPT-2/nanoGPT**, **7B/8B+**, **DeepSeek/Mixtral**, **Gemma 2/3**, and **Qwen 2.5**.
- **Writing style pass (`atlas-writing`):** Rewrote `start-welcome` (`00a`) and `start-llm-idea` (`00b`) in both EN and CN to follow a clean three-pass editorial standard: conclusion-bearing `##` headings, breathable 2–3 sentence paragraphs, no `- **Label**:` bullet walls, no habitual `——` / `—` dashes, restrained bolding, and replaced the raw `mermaid` code block with theme-aware inline `<svg>` diagrams (next-token inference loop + Tool Calling / MCP loop) using `--ran-*` / `--arche-*` CSS variables.

## File-Level Changes

- `README.md`: Expanded `## Why Llama 3.2 ~1B as the example` with a comparison table against major open-model alternatives.
- `web/src/content/part0.ts` & `web/src/content/part0-cn.ts`:
  - Enriched `start-welcome` (`00a`) with the expanded 5-stage roadmap, "Why Llama 3.2 ~1B (and not another model)" table, and "How to use this course" section.
  - Enriched `start-llm-idea` (`00b`) with foundational ML intuition (traditional rule-based `if` code vs machine learning weights, loss, backpropagation, overfitting/test sets, and the neuron bridge from house-price regression to 128,256-token logits) plus three new sections: **Tool calling & MCP** (two-party host/model loop + USB-C protocol metaphor), **Small specialist models** (intent routing, guardrails, embeddings, rerankers, NLI, NER + 4 build recipes: head swap, contrastive learning, distillation, narrow SFT + constrained decoding), and a **6-family industry AI model map** (general/reasoning LLMs, FIM code completion, discriminative/retrieval/reward, multimodal VLM/speech, diffusion/flow generation, vertical/RecSys/VLA robotics).
  - Enriched `start-setup` (`00c`) and `README.md` Quick start to lead with **`uv` + `pyproject.toml`** (`uv sync --extra dev` + `uv run`) as the modern industry standard while keeping stdlib `venv + pip` as a zero-install fallback, plus a cross-ecosystem comparison table (Python `uv` / JS / Go / Rust), a 5-package dependency role table, expected `ep00_check_setup.py` `OK` output, and troubleshooting (PATH reload, Windows PowerShell execution policy, PyPI / HF mirrors).
  - Rewrote `start-terminal` (`00d`) for true beginners: 6 everyday terminal habits (`pwd`, `ls`, `cd`, `cd ..`, `Tab` completion, `Ctrl + C`), a real Python traceback with bottom-up reading steps, and hands-on `uv run` + `pytest` practice.
  - Rewrote `start-reading-code` (`00e`) and `start-map` (`00f`) for beginners: 5-landmark script skimming guide mapped to line numbers in `ep00_check_setup.py`, tensor-shape `(batch, seq, dim)` preview, a theme-aware inline `<svg>` five-stage roadmap (replacing the raw `mermaid` block), a 3-phase / 7-step modern LLM training pipeline diagram & mapping table (Pre-training → Mid-training → SFT → DPO/RLHF → RLVR/GRPO → Distillation/Quantization), and an offline (21 scripts) vs Hugging Face (4 scripts) clarity table.
- `web/src/content/beginner/{en,cn}/overview.md` + injected `web/src/content/{en,cn}.ts` via `python3 tools/apply_beginner_md.py overview`: Rewrote `01 Overview` from first principles for zero-background beginners: traced the 3-paper lineage (2017 *Attention Is All You Need* → 2018 *GPT-1* Decoder-only → 2023–2024 *Llama 1/2/3.2*), explained why Tensors exist (contiguous GPU memory + matrix multiplication + autograd) with a hand-worked `(2, 3) @ (3, 2) → (2, 2)` dot-product calculation scaling directly to `(B, T, 2048) @ (2048, 128256)`, traced why each of the 4 forward stages exists, and explained the engineering tradeoffs behind `vocab_size = 128,256`, `embed_dim = 2,048`, `num_layers = 16`, and the 1.24B / 2.47 GB size.
- `web/src/features/source.ts`: Fixed page scroll hijacking on chapters with source callouts (`overview`, etc.) by replacing `target.scrollIntoView({ block: 'nearest', behavior: 'smooth' })` inside `setActiveCallout()` with `code.scrollTo({ top: ..., behavior: 'smooth' })` so only the inner `.wt-code` pane scrolls and `window` / `.instrument-rail` are never pulled away from the reader.
- `web/src/ssg/compile.ts`, `web/vite.config.ts`, `web/src/vite-env.d.ts`, `web/src/features/source.ts`, `web/src/styles.css`: Pre-highlighted all `arche/**/*.py` and `chapters/**/*.py` files at build time with Shiki dual-theme via a new `virtual:arche-sources` module so the right-hand Code panel renders with full light/dark syntax highlighting, clean horizontal scrolling (`white-space: pre`), line hover, and clickable callout jump links.
- Fixed SVG label overflow in `start-llm-idea` (`00b`) diagrams by widening `viewBox` (`760`/`780`), expanding box widths (`142px`/`164px`/`172px`), and widening arrow gaps (`132px`) with concise labels.

## Pitfalls & Resolutions

- Remembered to run `python3 tools/apply_beginner_md.py overview` after editing `web/src/content/beginner/{en,cn}/overview.md` so `web/src/content/{en,cn}.ts` stays in sync with the Markdown source.

## Verification

- `python3 tools/apply_beginner_md.py overview` → `EN overview` / `CN overview`.
- `cd web && npm run build` → `tsc --noEmit`, `vite build`, and `verify-dist ok: 66 html pages, 64 markdown endpoints, sitemap + llms + meta.json verified`.
- `cd web && npm run lint:content` → `ok: 32 chapters (strict-template)`.

## Follow-ups

- Commit and deploy once local visual review is complete.
