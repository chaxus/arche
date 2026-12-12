# 2026-12-12 — Reading UX Redesign, Ran Stack Migration & Vite SSG (`ranui/markdown-static`)

## Background & Goals

1. **Cramped reading UX:** Reading-only chapters (such as Part 0) reserved nearly half the main content area for an empty placeholder (`rail-empty`), squeezing prose and tables into ~440px inside an unnecessary `<r-card>` box wrapper. There was no in-page Table of Contents, no top reading progress indicator, and no way to switch interactive chapters into full-width reading mode.
2. **String-concatenation UI & fragmented i18n:** `web/src/main.ts`, `source.ts`, `playgrounds.ts`, and `walkthrough.ts` built DOM via `innerHTML` template strings with manual `escapeHtml`, and localized strings were scattered across TypeScript objects (`i18n/ui.ts`, `playgrounds.ts`, `visualizers.ts`).
3. **Outdated Ran stack:** Installed versions (`ranui@0.5.5`, `@alixex/ranview@0.2.4`, `ranuts@0.5.4`) were behind latest npm releases (`1.0.1`, `0.2.6`, `0.5.8`).
4. **Heavy client bundle & fragile prerender:** Runtime `<r-markdown>` and `<r-math>` bundled hundreds of Shiki language chunks, `marked`, `mermaid`, `cytoscape`, `katex`, `temml`, and `wasm` into client assets (~926 modules, ~5.6s build), while `scripts/prerender.mjs` relied on regex parsing of TS content files and regex extraction of tags from `dist/index.html`.

## Decisions & Tradeoffs

- **Adaptive 3-mode reading layout:**
  - *Reading-only chapters:* 760px center prose column + 200px sticky right-side "On this page" TOC (`h2`/`h3` scroll-spy). No empty instrument box.
  - *Interactive chapters:* Wider 1440px container (`1.08fr` prose / `0.92fr` sticky instrument rail) + a persisted **Focus / Split view** toggle (`arche.layout.focus`) that collapses the rail below the article and reveals the TOC.
  - *Narrow screens (`<= 1180px`):* Stack split view into a single spacious column and hide the right TOC so prose never squeezes.
- **Zero `innerHTML` in app code:** Adopted `ranui/builder` (`@alixex/ranview`) declarative builders + signals, `ranui` components (`r-progress`, `r-disclosure-row`, `r-modal`, `r-button`, `r-select`, `r-theme-switch`, `r-card`), and `ranuts/utils` (`createStore`, `clamp`, `throttle`, `watchMediaQuery`).
- **Standard JSON i18n:** Centralized all UI, playground, and visualizer copy in `web/src/locale/{en,zh-CN}.json`, backed by `ranui/i18n` (`createI18n` + `{param}` interpolation + compile-time key checking).
- **Build-time SSG via `ranui/markdown-static` + Vite plugin:**
  - Considered keeping a post-build Node script vs integrating directly into `vite.config.ts`. Chose a unified Vite plugin (`web/src/ssg/compile.ts` + `web/vite.config.ts`) that:
    - Exposes compiled HTML, MathML, and TOC to the client via `virtual:arche-compiled` (0 bytes of markdown/shiki/temml/mermaid runtime JS).
    - Emits all 66 static HTML pages directly from Vite's resolved bundle assets (no HTML regex scraping).
    - Serves and emits `sitemap.xml`, `llms.txt`, `llms-full.txt`, `meta.json`, and 64 per-chapter `.md` endpoints identically in `dev` and `build`.
  - Added `web/scripts/verify-dist.mjs` as a post-build guard (canonical, hreflang, OG, JSON-LD, site files, and local-path leak check).

## File-Level Changes

- **Dependencies:**
  - `web/package.json` & `web/package-lock.json`: Upgraded to `ranui@^1.0.1`, `@alixex/ranview@^0.2.6`, `ranuts@^0.5.8`; wired `scripts/verify-dist.mjs` into `npm run build` and `npm run verify`.
- **SSG & Verification:**
  - Added `web/src/ssg/compile.ts`: Build-time `createStaticMarkdown` + `renderMathToHtml` compiler, SEO/GEO `<head>`, zero-flash inline theme script, privacy-respecting deferred GA4 (`GPC`/`DNT`/`webdriver`/host guard), and `sitemap.xml` / `llms.txt` / `llms-full.txt` / `meta.json` / `*.md` generators.
  - Updated `web/vite.config.ts` & `web/src/vite-env.d.ts`: Added `arche:compiled-content` virtual module plugin and `arche:ssg` plugin.
  - Added `web/scripts/verify-dist.mjs`; removed obsolete `web/scripts/prerender.mjs`.
- **Frontend Views & Styles:**
  - Rewrote `web/src/main.ts`: Pure `ranview` + `ranui` + `ranuts` + `virtual:arche-compiled`; removed runtime `ranui/markdown` and `ranui/math` imports; added sticky header progress bar, TOC scroll-spy, Focus/Split toggle, Prev/Next cards, `r-modal` `⌘K` search, and `Alt+←/→` chapter navigation.
  - Refactored `web/src/features/source.ts`, `web/src/features/playgrounds.ts`, `web/src/features/walkthrough.ts`, `web/src/features/visualizers.ts`: Removed all `innerHTML` / `escapeHtml` and hardcoded EN/CN copy tables.
  - Updated `web/src/styles.css`: Aligned with `--ran-*` tokens, dual-theme Shiki (`--shiki-light`/`--shiki-dark`), native MathML typography, `scrollbar-gutter: stable`, `html:lang(zh)` `text-autospace`/`text-spacing-trim`, and `prefers-reduced-transparency` fallback.
- **i18n & Project Conventions:**
  - Added `web/src/locale/en.json`, `web/src/locale/zh-CN.json`, `web/src/locale/index.ts`; removed obsolete `web/src/i18n/ui.ts`.
  - Added `AGENTS.md`, `changelogs/README.md`, and this changelog entry.

## Pitfalls & Resolutions

1. **`ranview` `.aria()` type signature:** `.aria('current', () => ...)` expects `string | Getter<string>`, not `string | null`. Switched to `.boolAttr('aria-current', cond, 'page')`, which cleanly adds/removes the attribute.
2. **Vite `index.html` overwrite warning:** Emitting `index.html` via `this.emitFile` after deleting `bundle['index.html']` triggered a Rollup warning. Updating `bundle[relPath].source` in place when an asset already exists eliminated the warning cleanly.
3. **`LocaleId` export:** `web/src/i18n/locales.ts` exports `LocaleDef` (not `LocaleId`); derived `type LocaleId = LocaleDef['id']` in `web/src/ssg/compile.ts`.

## Verification

- `grep -rn "innerHTML\|outerHTML\|insertAdjacentHTML" web/src/` → 0 matches.
- `cd web && npm run build`:
  - `tsc -p tsconfig.json --noEmit` → 0 errors.
  - `vite build` → 434 modules transformed (down from 926), built in ~1.2s (down from ~5.6s).
  - `node scripts/verify-dist.mjs` → `verify-dist ok: 66 html pages, 64 markdown endpoints, sitemap + llms + meta.json verified`.
- `cd web && npm run lint:content` → `ok: 32 chapters (strict-template)`.

## Follow-ups

- Consider splitting `virtual:arche-compiled` per locale (`virtual:arche-compiled/root` and `virtual:arche-compiled/cn`) or per chapter chunk if course content grows significantly, to further shrink the single JS entry chunk (~222 kB gzipped).
- Consider adding self-hosted CJK/Latin webfont preloading (like `atlas`) if migrating off Google Fonts.
