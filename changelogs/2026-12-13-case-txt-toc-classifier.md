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

- **v2 real-archive benchmark & error-analysis pass (local only, not pushed)**:
  - Verified `ep19b_txt_toc_classifier.py` in Python 3.11 `.venv` (`torch 2.15.0`, `onnx 1.23.2`, `onnxruntime 1.32.0`) → `Precision = 1.00, Recall = 1.00, F1 = 1.00` on held-out synthetic mix.
  - Upgraded `ep19b_txt_toc_classifier.py` with **Book-Level Style Consistency Smoothing** (`_line_style` + outlier threshold calibration when `>= 65%` of high-confidence headings are numbered).
  - Ran two real-world iterations on a 23,000-book (5.16 GB) multilingual TXT archive (MPS training + ONNX INT8 export + CPU inference):
    - v1 (48 train / 12 unseen val books): `157.1 KB` ONNX INT8, `4.03M chars/sec`, `P=0.805 / R=0.825 / F1=0.815`.
    - v2 (192 train / 48 unseen val books, 5.36M chars in `1.52s`, + book smoothing + single-title English stories): `157.2 KB` ONNX INT8, `P=0.843 / R=0.905 / F1=0.873` (`th=0.75`: `P=0.859 / R=0.888`); plus companion `133.6 KB` ONNX INT8 6-class category classifier (`87.5%` unseen val acc; combined `< 291 KB`).
    - v3 (same 192/48 split + learnable `pos_emb` + 4 hard-wrap/metadata features + 50% overlapping sliding windows): `161.4 KB` ONNX INT8, `2.92M chars/sec` (`1.84s`), **`P=0.920 / R=0.950 / F1=0.935`** (`th=0.80`), cutting both FP (`425 → 209`) and FN (`240 → 126`) in half! Also added `pos_emb` to `ep19b_txt_toc_classifier.py`.
  - Documented the full v1 → v2 → v3 benchmark table and concrete error-analysis lessons in Section 5 of Chapter `19b` (`cn.ts` & `en.ts`), keeping all changes local (not pushed/deployed).
  - Distilled session learnings into `AGENTS.md`: scroll safety, zero-background pedagogy, template-literal escaping & inline SVG rules, Python `3.10–3.12` venv requirement for PyTorch/ONNX, specialist ML engineering guidelines (4-tier ladder, entity-level splits, error analysis, `Conv1d` vs `pos_emb` on tiny vs real corpora, ONNX INT8), and explicit local-commit vs push/deploy hygiene.
  - Full zero-black-box tutorial expansion: upgraded `ep19b_txt_toc_classifier.py` to include explicit character 1-gram/2-gram hash tokenization (`tokenize_line_ngrams`) + `nn.Embedding(512, 16)` lookup with `std=0.05` init + mean pooling + layout features + local `Conv1d` + Bidirectional Transformer Encoder (`29,314` params, verified `F1 = 1.00`), and expanded Chapter `19b` (`cn.ts` & `en.ts`) with a module-by-module comparison table (LLM vs 161 KB from-scratch specialist vs 20–40 MB pretrained fine-tune) and a complete step-by-step 6-stage walkthrough including concrete worked tokenization/embedding examples, book-level post-processing, and copy-pasteable `torch.onnx.export` + `quantize_dynamic` + `onnxruntime` deployment code.
