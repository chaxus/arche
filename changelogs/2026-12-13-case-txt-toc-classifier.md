# 2026-12-13 — Add Chapter 19b Real-World Case Study: TXT Heading Segmentation & Classification Model

## Background & Goals

After covering pretraining (`18`–`18d`) and alignment (`19 SFT · DPO`), beginners often ask two practical questions:
1. Beyond text completion and chat, what real-world engineering problems actually justify training or fine-tuning a model?
2. How do you solve a messy, rule-less plain-text problem—such as splitting tens of thousands of multilingual `.txt` books (classical texts, English novels, unnumbered modern essays) into structured `{title, startIndex, contentStart, endIndex, category}` JSON articles—while keeping the deployed model tiny, fast, and easy to ship?

This change adds a bilingual practical case-study chapter (`19b` / `case-txt-toc`) and a self-contained runnable PyTorch script (`chapters/02-training/ep19b_txt_toc_classifier.py`) right after `19 SFT · DPO` in Part 2 (`train`).

## Decisions, Options Considered, and Tradeoffs

- **Where to place the chapter**: Placed as `ep: '19b'` (`id: 'case-txt-toc'`, `partId: 'train'`) immediately after `19 SFT · DPO` rather than creating a new top-level part. This keeps `PART_ORDER` (`start → trunk → train → infer → frontier`) untouched and connects post-training directly to real-world specialist model training before moving into Part 3 (`kv-cache`).
- **Encoder vs. Decoder framing**: Rather than using a 1B autoregressive Decoder to emit character offsets (slow, prone to hallucinating indices, 600MB+), the chapter teaches the production pattern: let a tiny bidirectional **Encoder** score multi-line windows (`Self-Attention` over 16–64 lines + 10 zero-cost layout features) and let deterministic code track exact `startIndex / contentStart / endIndex` offsets, then export to ONNX + INT8 dynamic quantization (15–40 MB, zero PyTorch runtime dependency).
- **Self-contained companion script**: `chapters/02-training/ep19b_txt_toc_classifier.py` ships with built-in multilingual rule-less synthetic books (including poetry and short dialogue hard negatives), splits strictly by book (`train_books` vs `val_books`), uses class-weighted `CrossEntropyLoss` for rare headings, reports Precision / Recall / F1, outputs contiguous JSON spans, and also accepts `--file <path>` with auto-encoding detection (`utf-8-sig`, `utf-16`, `gb18030`, `latin-1`). No local machine paths or private files are referenced anywhere.

## File-Level Summary

- `chapters/02-training/ep19b_txt_toc_classifier.py`: Added ~260-line runnable PyTorch prototype (`TinyContextHeadingNet`, ~25K params) implementing multi-line context heading classification, leak-free book-level split, Precision/Recall/F1 evaluation, contiguous `[startIndex, contentStart, endIndex]` JSON segmentation, and optional `--file` CLI testing.
- `web/src/content/cn.ts` & `web/src/content/en.ts`: Added bilingual chapter `19b` (`case-txt-toc`) with the 4-tier "when to train a model" decision ladder, `startIndex / endIndex` JSON schema, theme-aware inline SVG pipeline diagram, data-engineering recipe (weak supervision, distillation, hard negatives, book-level split), ONNX INT8 sizing/speed targets, and updated `19 sft-dpo`'s Next link to point to `case-txt-toc`.
- `changelogs/2026-12-13-case-txt-toc-classifier.md` & `changelogs/README.md`: Added this changelog entry and index row.

## Pitfalls Encountered & Resolutions

- **Inline SVG CommonMark block integrity**: Kept zero blank lines inside `<figure><svg>...</svg></figure>` and used `--arche-paper-deep` / `--arche-teal` / `--ran-color-*` CSS variables so both light and dark themes render cleanly under `ranui/markdown-static`.
- **Strict template linting**: Verified `## 要点` / `## 动手` / `## 下一章` (CN) and `## Idea` / `## Run` / `## Next` (EN) plus exact EN/CN chapter ID ordering (`33 chapters (strict-template)`).

## Verification Commands & Outcomes

- `python3 -m py_compile chapters/02-training/ep19b_txt_toc_classifier.py` → `Syntax OK`
- `cd web && npm run lint:content` → `ok: 33 chapters (strict-template)`
- `cd web && npm run build` → `tsc --noEmit` clean, `vite build` succeeded in `1.74s`, `verify-dist ok: 68 html pages, 66 markdown endpoints, sitemap + llms + meta.json verified`

## Remaining Follow-ups / Leftovers

- Committed locally only per user request (not pushed or deployed yet) so the user can review locally on `http://localhost:5173/cn/case-txt-toc/`.
- Once reviewed, optionally run `ep19b_txt_toc_classifier.py` in a PyTorch venv to capture observed Precision/Recall/F1 numbers and push/deploy when ready.
