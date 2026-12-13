# Changelogs

Process notes for `chaxus/arche` (source of [arche.chaxus.com](https://arche.chaxus.com)).

| Date | Entry | Summary |
| --- | --- | --- |
| 2026-12-13 | [bundle-split-playground-quizzes-cli](2026-12-13-bundle-split-playground-quizzes-cli.md) | Cut entry JS bundle by 91% via locale/source code-splitting, add Ch 19b live TXT segmentation playground, add `<details>` quizzes to 6 core chapters + `tests/test_case_txt_toc.py`, and ship resumable offline ONNX INT8 CLI `tools/txt_toc_cli.py` |
| 2026-12-13 | [overhaul-all-remaining-chapters](2026-12-13-overhaul-all-remaining-chapters.md) | Overhaul all 24 remaining chapters (`03`–`23`) in CN & EN with zero-background intuition, hand-worked numeric traces, theme-aware inline SVG diagrams (27/27 chapters), and troubleshooting |
| 2026-12-13 | [rewrite-ch02-tokenizer](2026-12-13-rewrite-ch02-tokenizer.md) | Overhaul Chapter `02` (`tokenizer`) in CN & EN with char/word/BPE comparison, hand-worked `"aaabdaaabac"` BPE merge trace, UTF-8 3-byte CJK intuition, `"strawberry"` quirk, and theme-aware inline SVG diagram |
| 2026-12-13 | [case-txt-toc-classifier](2026-12-13-case-txt-toc-classifier.md) | Add bilingual Chapter `19b` (`case-txt-toc`) and runnable `ep19b_txt_toc_classifier.py` demonstrating when to train a specialist model and how to segment rule-less TXT files into `startIndex/endIndex` JSON articles using a tiny multi-line Transformer encoder |
| 2026-12-12 | [docs-why-llama32-1b](2026-12-12-docs-why-llama32-1b.md) | Enrich "Why Llama 3.2 ~1B" rationale across `README.md`, `start-welcome` (`00a`), and `overview`, and expand `start-llm-idea` (`00b`) with Tool Calling/MCP, small specialist models, and the 6-family industry AI model map (`en` + `zh-CN`) |
| 2026-12-12 | [ui-ran-stack-and-ssg](2026-12-12-ui-ran-stack-and-ssg.md) | Redesign reading layout (adaptive reading/split/focus modes + TOC), upgrade `ranui@1.0.1` / `@alixex/ranview@0.2.6` / `ranuts@0.5.8`, migrate all views to `ranview` + `ranui` + `ranuts` + `locale/*.json`, and replace regex `prerender.mjs` with Vite SSG + `ranui/markdown-static` + `verify-dist.mjs` |
