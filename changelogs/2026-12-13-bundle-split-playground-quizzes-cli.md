# 2026-12-13 — Code-Splitting Bundle Optimization, Ch 19b Live Playground, Self-Check Quizzes, Tests & Offline CLI

## Background & Goals

Following the full 33-chapter rewrite, four high-impact engineering improvements were identified across site performance, interactivity, testing, and real-world usability:
1. The single entry bundle `dist/assets/index-*.js` had grown to `2.15 MB` (`368 KB` gzip) because raw markdown (`cn.ts`/`en.ts`), both locales' compiled HTML, and all Shiki-highlighted Python sources were bundled eagerly into one chunk.
2. Chapter `19b` (`case-txt-toc`) lacked an interactive in-browser playground comparable to `02 tokenizer`, `03 embedding`, and `18 pretrain`.
3. Six core chapters (`02`, `04`, `06`, `12`, `18`, `19b`) lacked collapsed `<details>` hand-worked self-check exercises, and `ep19b_txt_toc_classifier.py` lacked regression unit tests in `tests/`.
4. The v3 ONNX INT8 heading-segmentation & classification pipeline needed a clean, reusable, resumable offline CLI tool (`tools/txt_toc_cli.py`) without any hardcoded local paths.

## Decisions, Options Considered, and Tradeoffs

- **Per-locale code splitting & async sources**: Replaced the monolithic `virtual:arche-compiled` + eager `chaptersFor()` imports with locale-split virtual modules (`virtual:arche-manifest-{en,cn}`, `virtual:arche-compiled-{en,cn}`), lazy-loaded `virtual:arche-sources` via a reactive signal in `source.ts`, and split `ranui`/`ranuts` into `vendor-ran`. Entry JS dropped by **> 91%** (`2,154 KB → ~181 KB`, gzip `369 KB → ~56 KB`).
- **In-browser TXT segmentation playground (`demo: 'txt-toc'`)**: Implemented `mountTxtTocPlayground` in `web/src/features/playgrounds.ts` using pure `ranview` builders (`View`, `Div`, `ButtonBuilder`, `Label`, `InputBuilder`), 3 bilingual messy presets (unnumbered + poem/dialogue, numbered + letter sign-off, uppercase short story), a live "Book-level style smoothing" toggle, and contiguous `startIndex/contentStart/endIndex` JSON output.
- **Self-check exercises & regression tests**: Added 2-question `<details>` self-check exercises to 6 core chapters (CN & EN) and `tests/test_case_txt_toc.py` covering tokenization/embedding shape, zero-loss contiguous JSON segmentation, and held-out unseen book convergence.
- **Offline ONNX INT8 CLI (`tools/txt_toc_cli.py`)**: Supports `train --data-dir ... --out-dir ...` and resumable `scan --input ... --model ... [--cat-model ...] --out index.jsonl`, skipping already-indexed files automatically.

## File-Level Summary

- `web/vite.config.ts`, `web/src/vite-env.d.ts`, `web/src/content/types.ts`, `web/src/main.ts`, `web/src/features/source.ts`: Locale-split virtual manifest/compiled modules, lazy `virtual:arche-sources`, `vendor-ran` manual chunk, and `txt-toc` demo routing.
- `web/src/features/playgrounds.ts`: Added `mountTxtTocPlayground` interactive TXT splitter playground.
- `web/src/content/cn.ts` & `web/src/content/en.ts`: Enabled `demo: 'txt-toc'` on `case-txt-toc` and added `<details>` self-check quizzes to `tokenizer`, `rmsnorm`, `gqa`, `kv-cache`, `pretrain`, and `case-txt-toc`.
- `tests/test_case_txt_toc.py`: Added 3 regression tests for `ep19b_txt_toc_classifier.py`.
- `tools/txt_toc_cli.py`: Added self-contained offline ONNX INT8 training + resumable JSONL batch-scanning CLI.
- `changelogs/2026-12-13-bundle-split-playground-quizzes-cli.md` & `changelogs/README.md`: Added this changelog entry and index row.

## Pitfalls Encountered & Resolutions

- **English locale key is `'root'`, not `'en'`**: In `web/src/i18n/locales.ts`, the root English locale uses `id: 'root'`; caught immediately by inspecting Vite's emitted chunk sizes (`_virtual_arche-compiled-en` was `0.04 kB`) and fixed to `compiled.root`.
- **Python 3.11 `@dataclass` + `importlib.util.module_from_spec`**: Registered `sys.modules[spec.name] = mod` before `exec_module(mod)` in `tests/test_case_txt_toc.py` so `from __future__ import annotations` resolves cleanly.

## Verification Commands & Outcomes

- `.venv/bin/python` running all 3 tests in `tests/test_case_txt_toc.py` → `ALL 3 tests PASSED`
- `.venv/bin/python tools/txt_toc_cli.py scan --limit 10` on real books → `Scanned 10 new files, 2,730,473 chars in 0.96s` (`2.84M chars/sec` pure CPU); second run → `skipped 10 already done in 0.00s`
- `cd web && npm run lint:content && npm run build` → `33 chapters (strict-template)`, `verify-dist ok: 68 html pages, 66 markdown endpoints`, entry JS reduced from `2,154.89 kB` (`368.75 kB` gzip) to `~181 kB` (`~56 kB` gzip).

## Remaining Follow-ups / Leftovers

- Eliminated the brief flash of the bare `.ssg-article` fallback HTML on initial page load:
  - Added locale-specific `<link rel="modulepreload">` tags in `web/vite.config.ts` (`vendor-ran` + active locale `manifest` + `compiled` chunks) to eliminate the sequential JS waterfall.
  - Added a `.js-booting .ssg-article { opacity: 0 }` boot guard in `web/src/ssg/compile.ts` (cleared immediately on mount in `main.ts`, with a 1.5s safety fallback) so crawlers and no-JS browsers keep 100% full semantic HTML while real users see zero layout flash.
