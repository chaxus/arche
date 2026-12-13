# 2026-12-13 — Overhaul Chapter 02 (Tokenizer) for Zero-Background Clarity

## Background & Goals

Chapter `02` (`tokenizer`) previously relied on telegraphic tables and a raw Mermaid code fence without explaining *why* character-level and word-level splitting fail, *how* Byte Pair Encoding (BPE) actually merges bytes step by step, or *why* UTF-8 multi-byte characters and subword cuts cause real-world behaviors (such as Chinese token overhead and the `"strawberry"` letter-counting quirk).

## Decisions, Options Considered, and Tradeoffs

- Replaced the raw `mermaid` block with a theme-aware inline `<figure><svg>` encode/decode diagram (zero blank lines inside `<figure>`, using `--arche-paper-deep`, `--arche-teal`, and `--ran-color-*` tokens).
- Restructured both CN and EN around the Four-Step Pedagogy:
  1. Intuition: char-level vs whole-word vs Byte-level BPE comparison table + `"strawberry"` (`["str", "aw", "berry"]`) quirk.
  2. Hand-worked tiny arithmetic: 3-round BPE merge trace on `"aaabdaaabac"` (length `11 → 9 → 7 → 5`) + UTF-8 3-byte Chinese character (`"猫" = [231, 140, 171]`) explanation.
  3. Production engineering: 7-step vocabulary build order, 4 non-negotiables + fertility/parity/vocab-size (`V × D` parameter cost in Llama 3.2 1B) tradeoffs, improvement levers, and open-model comparison (Llama 3.2, GPT-4o, Qwen, DeepSeek-V3, Kimi K2).
  4. Runnable code: offline `ep02_teach_bpe.py` + official `ep02_tokenizer.py` with actionable troubleshooting in `## 翻车` / `## Fix`.

## File-Level Summary

- `web/src/content/cn.ts` & `web/src/content/en.ts`: Rewrote Chapter `02` (`id: 'tokenizer'`) with full bilingual parity.
- `changelogs/2026-12-13-rewrite-ch02-tokenizer.md` & `changelogs/README.md`: Added this changelog entry and index row.

## Pitfalls Encountered & Resolutions

- Verified all inline backticks inside template literals are escaped as `` \` `` and inline `<svg>` contains zero blank lines so `ranui/markdown-static` renders cleanly.

## Verification Commands & Outcomes

- `cd web && npm run lint:content` → `ok: 33 chapters (strict-template)`
- `cd web && npm run build` → `tsc --noEmit`, `vite build`, and `verify-dist.mjs` all passed (`68 html pages, 66 markdown endpoints`).

## Remaining Follow-ups / Leftovers

- Committed locally only (not pushed/deployed) while the user reviews chapters sequentially on `http://localhost:5173`.
