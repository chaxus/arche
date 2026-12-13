# AGENTS.md

**Language:** Comments, documentation, commit messages, and PR descriptions should be in English. User-facing and content i18n (`web/src/locale/{en,zh-CN}.json` and `web/src/content/beginner/{en,cn}/`) stay bilingual (`en` + `zh-CN`) by design.

`arche` is a first-principles LLM course & PyTorch library (`arche/`, `chapters/`, `tests/`) paired with a bilingual static learning site (`web/`, deployed to Cloudflare Pages at [arche.chaxus.com](https://arche.chaxus.com)).

## Changelogs (required — exhaustive)

**Every meaningful development change must add a detailed changelog.** Do not treat a task as done without it. One-line summaries are not enough.

When a change lands, add a `changelogs/YYYY-MM-DD-<slug>.md` entry and a row in `changelogs/README.md` with full sections:
- Background & goals
- Decisions, options considered, and tradeoffs
- File-level summary of what changed
- Pitfalls encountered and how they were resolved
- Verification commands and observed outcomes
- Remaining follow-ups / leftovers

Write enough context that someone outside the chat can reconstruct the path. Never include secrets, API tokens, or local machine absolute paths in changelogs.

## Web Site Architecture (`web/`)

- **DOM & State:** Use `ranui/builder` (`@alixex/ranview`) declarative builders + fine-grained signals (`signal`, `computed`, `createEffect`, `createRoot`). Avoid `innerHTML` / `outerHTML` / `insertAdjacentHTML` string concatenation in application code (only use `.unsafeHtml()` for build-time compiled static HTML).
- **UI & Design System:** Use `ranui` components (`ranui/style`, `ranui/button`, `ranui/card`, `ranui/disclosure-row`, `ranui/modal`, `ranui/progress`, `ranui/select`, `ranui/theme-switch`) and `--ran-*` design tokens.
- **Utilities:** Prefer `ranuts/utils` (`createStore`, `clamp`, `throttle`, `watchMediaQuery`, etc.) over hand-rolled browser helpers.
- **i18n:** Store all UI copy in `web/src/locale/{en,zh-CN}.json` and access via `t(key, params)` from `web/src/locale/index.ts` (backed by `ranui/i18n` `createI18n` with compile-time key checking).
- **SSG Build:** Compile all Markdown + Shiki dual-theme code blocks + Temml MathML at build time via `ranui/markdown-static` (`web/src/ssg/compile.ts` + `web/vite.config.ts`). Do not bundle runtime `<r-markdown>` or `<r-math>` in the browser. Always run `npm run build` (which runs `tsc --noEmit`, `vite build`, and `scripts/verify-dist.mjs`) and `npm run lint:content`.
- **Scroll Safety:** Never call `element.scrollIntoView()` inside nested code viewers or side panels (it hijacks main document scroll); scroll only the inner container via `container.scrollTo(...)`.

## Content Authoring & Diagrams (`web/src/content/`)

- **Zero-Background Pedagogy:** Introduce every math or ML concept in four steps: `real-world intuition → tiny hand-worked numbers → visual diagram → runnable code`. Avoid textbook-first abstractions and rhetorical exaggerations.
- **Template Literal Escaping & Strict Parity:** In `cn.ts`, `en.ts`, `part0.ts`, and `part0-cn.ts`, always escape inline backticks as `` \` `` inside `markdown: \`...\``. Keep EN and CN chapter IDs, ordering, and required H2 headings (`## Idea` / `## Next` and `## 要点` / `## 下一章`) strictly aligned (`npm run lint:content`).
- **Inline `<svg>` Rules:** Keep **zero blank lines** inside `<figure><svg>...</svg></figure>` so CommonMark HTML block parsing stays intact during build-time compilation. Use only defined theme tokens (`--arche-paper-deep`, `--arche-teal`, `--ran-color-text`, `--ran-color-text-secondary`, `--ran-color-border`, `--ran-color-bg-subtle`; never undefined variables such as `--ran-color-bg-layout`).

## Python Environment & Practical ML Scripts (`chapters/`)

- **Python Version:** Create `.venv` with Python `3.10–3.12` (e.g., `python3.11`) when installing `torch`, `onnx`, and `onnxruntime`; newer system interpreters (such as `3.15`) may lack prebuilt PyTorch wheels.
- **Self-Contained Scripts:** Every script under `chapters/` must run offline in seconds with built-in sample data and **zero hardcoded local paths** (accept optional CLI flags such as `--file` for user data).
- **Specialist Model Engineering Lessons:**
  - Follow the **4-tier decision ladder** before training: deterministic rules → cloud LLM + prompt → tree models (LightGBM) for tabular data → fine-tuned tiny specialist models (when hitting ≥ 2 of: fuzzy context semantics, high volume/low cost, clear measurable I/O, offline/private deployment).
  - Always **split train/val by document or book** (never mix lines from the same book across splits), weight rare positive classes in `CrossEntropyLoss`, and iterate via **Error Analysis** (inspect real FP/FN rows before scaling model size).
  - For tiny synthetic demos, prefer translation-invariant local position layers (e.g., `nn.Conv1d(kernel_size=3, padding=1)`) over absolute `pos_emb` to avoid memorizing line indices; on real multi-book corpora, combine `pos_emb` + hard-wrap/layout features + 50% overlapping sliding windows + book-level style consistency smoothing, then export to ONNX + INT8 dynamic quantization for fast zero-PyTorch CPU inference.

## Git & Deployment Hygiene

- Run `npm run lint:content`, `npm run build`, and relevant Python scripts before committing.
- **Do not `git push` or trigger deployment unless explicitly requested** — pushing to `main` deploys `arche.chaxus.com` automatically.
