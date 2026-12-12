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
