import 'ranui/style';
import 'ranui/button';
import 'ranui/card';
import 'ranui/disclosure-row';
import 'ranui/modal';
import 'ranui/progress';
import 'ranui/select';
import 'ranui/theme-switch';
import {
  ButtonBuilder,
  Div,
  Header,
  InputBuilder,
  Main,
  Nav,
  Section,
  Span,
  View,
  computed,
  createEffect,
  createRef,
  createRoot,
  signal,
} from 'ranui/builder';
import { clamp, createStore, throttle, watchMediaQuery } from 'ranuts/utils';
import { chaptersInPartOrder, type ChapterMeta, type PartId } from './content/types';
type Chapter = ChapterMeta;
import {
  mountEmbeddingPlayground,
  mountPretrainPlayground,
  mountTokenizerPlayground,
  mountTxtTocPlayground,
} from './features/playgrounds';
import { mountVisualizer, type VisualizerKind } from './features/visualizers';
import { mountSource, type MountedSource } from './features/source';
import { LOCALES, type LocaleDef } from './i18n/locales';
import { initI18n, partLabel, t } from './locale';
import {
  HOME_ID,
  ORIGIN,
  SITE,
  pagePath,
  pageUrl,
  routeFromPathname,
} from './site';

const store = createStore<unknown>('arche.');

function readDoneIds(): Set<string> {
  const raw = store.get('chapter.done', []);
  return new Set(Array.isArray(raw) ? raw.map(String) : []);
}

function writeDoneIds(ids: Set<string>): void {
  store.set('chapter.done', [...ids]);
}

function readFocusPref(): boolean {
  const raw = store.get('layout.focus', false);
  return raw === true || raw === '1' || raw === 1;
}

function writeFocusPref(on: boolean): void {
  store.set('layout.focus', on);
}

const rootEl = document.querySelector('#app');
if (!rootEl) {
  throw new Error('#app missing');
}
const app = rootEl;

const localeOnly = routeFromPathname(location.pathname, new Set());
const locale = localeOnly.locale;
initI18n(locale);

const [manifestMod, compiledMod] = await Promise.all(
  locale.id === 'cn'
    ? [import('virtual:arche-manifest-cn'), import('virtual:arche-compiled-cn')]
    : [import('virtual:arche-manifest-en'), import('virtual:arche-compiled-en')],
);
const compiledLocale = compiledMod.default;
const chapters: ChapterMeta[] = chaptersInPartOrder(manifestMod.default);

function resolveBoot(): { locale: LocaleDef; chapterId: string } {
  const params = new URLSearchParams(location.search);
  const legacy = params.get('c');
  const ids = new Set(chapters.map((chapter) => chapter.id));
  const route = routeFromPathname(location.pathname, ids);

  if (legacy && legacy !== HOME_ID && ids.has(legacy)) {
    history.replaceState(null, '', pagePath(legacy, route.locale));
    return { locale: route.locale, chapterId: legacy };
  }
  if (legacy) {
    history.replaceState(null, '', pagePath(route.chapterId, route.locale));
  }
  return { locale: route.locale, chapterId: route.chapterId };
}

const boot = resolveBoot();

function chapterUrl(id: string, target: LocaleDef = locale): string {
  return pagePath(id, target);
}

function modKeyHint(): string {
  const uaData = (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData;
  const platform = uaData?.platform ?? navigator.userAgent;
  return /mac|iphone|ipad/i.test(platform) ? '⌘K' : 'Ctrl K';
}

function neighborIds(chapterId: string): { prev?: Chapter; next?: Chapter } {
  const idx = chapters.findIndex((item) => item.id === chapterId);
  if (idx < 0) return {};
  return {
    prev: idx > 0 ? chapters[idx - 1] : undefined,
    next: idx < chapters.length - 1 ? chapters[idx + 1] : undefined,
  };
}

function queryProseHeadings(mdHost: HTMLElement): HTMLElement[] {
  return Array.from(mdHost.querySelectorAll('h2, h3')).filter(
    (node): node is HTMLElement => node instanceof HTMLElement,
  );
}

function syncHead(chapter: Chapter | null, currentId: string): void {
  const title = chapter ? `${chapter.title} — arche` : t('home.metaTitle');
  const description = chapter
    ? chapter.summary
    : locale.id === 'cn'
      ? SITE.descriptionCn
      : SITE.descriptionEn;
  document.title = title;

  const setMeta = (selector: string, attr: string, value: string) => {
    const el = document.querySelector(selector);
    if (el) el.setAttribute(attr, value);
  };
  setMeta('meta[name="description"]', 'content', description);
  setMeta('meta[property="og:title"]', 'content', title);
  setMeta('meta[property="og:description"]', 'content', description);
  setMeta('meta[property="og:url"]', 'content', pageUrl(currentId, locale));
  setMeta('link[rel="canonical"]', 'href', pageUrl(currentId, locale));

  for (const other of LOCALES) {
    const link = document.querySelector(`link[rel="alternate"][hreflang="${other.lang}"]`);
    if (link) link.setAttribute('href', pageUrl(currentId, other));
  }
  const xDefault = document.querySelector('link[rel="alternate"][hreflang="x-default"]');
  if (xDefault) {
    const rootLoc = LOCALES.find((item) => item.dir === '') ?? locale;
    xDefault.setAttribute('href', pageUrl(currentId, rootLoc));
  }
}

function buildStackFigure(): HTMLElement {
  const rows: { y: number; h: number; text: string; ty: number; accent?: boolean; strong?: boolean }[] = [
    { y: 48, h: 28, text: 'embed · vocab × d', ty: 66, accent: true },
    { y: 88, h: 36, text: 'block × N · RMSNorm · GQA · SwiGLU', ty: 110 },
    { y: 136, h: 28, text: 'RoPE · relative angles on Q/K', ty: 154 },
    { y: 176, h: 28, text: 'LM head · next-token logits', ty: 194, strong: true },
  ];
  return View('svg')
    .class('home-stack')
    .attrs({ viewBox: '0 0 360 260', role: 'img', 'aria-hidden': 'true' })
    .children(
      View('defs').children(
        View('linearGradient')
          .attrs({ id: 'stackFill', x1: '0', y1: '0', x2: '1', y2: '1' })
          .children(
            View('stop').attrs({ offset: '0%', 'stop-color': 'var(--arche-teal-soft)' }),
            View('stop').attrs({ offset: '100%', 'stop-color': 'var(--arche-paper-deep)' }),
          ),
      ),
      View('rect').attrs({
        x: '28',
        y: '28',
        width: '304',
        height: '204',
        rx: '18',
        fill: 'url(#stackFill)',
        stroke: 'var(--arche-ink)',
        'stroke-opacity': '0.12',
      }),
      View('g')
        .attrs({
          'font-family': 'IBM Plex Sans, sans-serif',
          'font-size': '11',
          fill: 'var(--arche-ink)',
        })
        .children(
          ...rows.flatMap((r) => [
            View('rect').attrs({
              x: '52',
              y: String(r.y),
              width: '256',
              height: String(r.h),
              rx: '7',
              fill: r.strong
                ? 'color-mix(in srgb, var(--arche-teal) 16%, var(--arche-paper))'
                : 'var(--arche-paper)',
              stroke: r.accent || r.strong ? 'var(--arche-teal)' : 'var(--arche-ink)',
              'stroke-opacity': r.strong ? '0.55' : r.accent ? '0.45' : '0.18',
            }),
            View('text').attrs({ x: '66', y: String(r.ty) }).text(r.text),
          ]),
        ),
      View('path').attrs({
        d: 'M18 78h18M18 130h18M18 182h18',
        stroke: 'var(--arche-teal)',
        'stroke-width': '2',
        'stroke-linecap': 'round',
      }),
    )
    .build();
}

function fallbackChatTemplate(messages: { role: string; content: string }[]): string {
  const parts = messages.map((msg) => `${msg.role}: ${msg.content}`);
  parts.push('assistant:');
  return parts.join('\n');
}

function runChatDemo(out: HTMLElement): void {
  out.textContent = fallbackChatTemplate([
    { role: 'system', content: 'You teach modern dense LLMs.' },
    { role: 'user', content: 'Why RoPE instead of absolute PE?' },
  ]);
}

function runBatchDemo(out: HTMLElement): void {
  type Job = { id: string; tokens: number[]; maxNew: number; generated: number };
  const jobs: Job[] = [
    { id: 'a', tokens: [1, 2, 3], maxNew: 2, generated: 0 },
    { id: 'b', tokens: [7, 8], maxNew: 4, generated: 0 },
    { id: 'c', tokens: [9], maxNew: 1, generated: 0 },
  ];
  const lines: string[] = [];
  let step = 0;
  while (jobs.some((job) => job.generated < job.maxNew)) {
    step += 1;
    const active = jobs.filter((job) => job.generated < job.maxNew);
    for (const job of active) {
      job.tokens.push(job.tokens[job.tokens.length - 1] ?? 0);
      job.generated += 1;
    }
    lines.push(
      `step ${step}: active=${active.map((j) => j.id).join(',')} → ${jobs
        .map((j) => `${j.id}:[${j.tokens.join(',')}]`)
        .join(' ')}`,
    );
  }
  out.textContent = lines.join('\n');
}

function runTrainDemo(out: HTMLElement): void {
  let loss = 4.2;
  const rows = ['pretrain'];
  for (let i = 1; i <= 4; i += 1) {
    loss *= 0.82;
    rows.push(`  step ${i}: loss=${loss.toFixed(3)}`);
  }
  rows.push('SFT loss=1.84');
  rows.push('DPO loss=0.693');
  out.textContent = rows.join('\n');
}

function mountDemo(chapter: Chapter, host: HTMLElement): void {
  if (!chapter.demo) return;
  const loc = locale.id === 'cn' ? 'cn' : 'en';
  if (chapter.demo === 'tokenizer') {
    mountTokenizerPlayground(host, loc);
    return;
  }
  if (chapter.demo === 'embedding') {
    mountEmbeddingPlayground(host, loc);
    return;
  }
  if (chapter.demo === 'pretrain') {
    mountPretrainPlayground(host, loc);
    return;
  }
  if (chapter.demo === 'txt-toc') {
    mountTxtTocPlayground(host, loc);
    return;
  }
  const vizKinds: VisualizerKind[] = ['rope', 'gqa', 'kv'];
  if (vizKinds.includes(chapter.demo as VisualizerKind)) {
    const inner = Div().class('viz-card-body').build();
    const card = View('r-card')
      .attrs({ heading: t('demo.vizHeading'), description: `ep${chapter.ep}` })
      .children(inner)
      .build();
    host.hidden = false;
    host.replaceChildren(card);
    mountVisualizer(inner, chapter.demo as VisualizerKind, locale.id);
    return;
  }

  host.hidden = false;
  const hints: Record<string, string> = {
    chat: t('demo.chatHint'),
    batch: t('demo.batchHint'),
    train: t('demo.trainHint'),
  };
  const labels: Record<string, string> = {
    chat: t('demo.chatRun'),
    batch: t('demo.batchRun'),
    train: t('demo.trainRun'),
  };
  const outRef = createRef<HTMLPreElement>();
  const card = View('r-card')
    .attrs({ heading: t('demo.heading'), description: `ep${chapter.ep}` })
    .children(
      View('p').class('demo-hint').text(hints[chapter.demo] ?? ''),
      View('r-button')
        .attr('type', 'primary')
        .text(labels[chapter.demo] ?? '')
        .on('click', () => {
          const out = outRef.current;
          if (!out) return;
          if (chapter.demo === 'chat') runChatDemo(out);
          if (chapter.demo === 'batch') runBatchDemo(out);
          if (chapter.demo === 'train') runTrainDemo(out);
        }),
      View('pre').class('demo-out').aria('live', 'polite').ref(outRef),
    )
    .build();
  host.replaceChildren(card);
}

// --- App reactive root ---

document.documentElement.lang = locale.lang;

createRoot(() => {
  const initialIsHome =
    boot.chapterId === HOME_ID || !chapters.some((c) => c.id === boot.chapterId);

  const [activeId, setActiveId] = signal<string>(initialIsHome ? HOME_ID : boot.chapterId);
  const [doneIds, setDoneIds] = signal<Set<string>>(readDoneIds());
  const [focusMode, setFocusMode] = signal<boolean>(readFocusPref());
  const [readProgress, setReadProgress] = signal<number>(0);

  // Command palette (Cmd+K) signals
  const [cmdkOpen, setCmdkOpen] = signal<boolean>(false);
  const [cmdkQuery, setCmdkQuery] = signal<string>('');
  const [cmdkActive, setCmdkActive] = signal<number>(0);

  const showingHome = computed(() => activeId() === HOME_ID);
  const doneCount = computed(() => {
    const done = doneIds();
    return chapters.filter((c) => done.has(c.id)).length;
  });
  const donePct = computed(() =>
    chapters.length === 0 ? 0 : Math.round((doneCount() / chapters.length) * 100),
  );
  const cmdkResults = computed(() => {
    const q = cmdkQuery().trim().toLowerCase();
    if (!q) return chapters;
    return chapters.filter((ch) => {
      const hay = `${ch.ep} ${ch.title} ${ch.summary} ${ch.id}`.toLowerCase();
      return hay.includes(q) || ch.ep.includes(q);
    });
  });

  const navDrawerRef = createRef<HTMLDetailsElement>();
  const navRef = createRef<HTMLElement>();
  const articleRef = createRef<HTMLElement>();
  const cmdkModalRef = createRef<HTMLElement>();
  const cmdkInputRef = createRef<HTMLInputElement>();
  const cmdkListRef = createRef<HTMLDivElement>();

  let isDesktop = window.matchMedia('(min-width: 801px)').matches;
  const syncNavDrawer = () => {
    if (navDrawerRef.current) navDrawerRef.current.open = isDesktop;
  };
  const closeNavDrawerOnMobile = () => {
    if (navDrawerRef.current && !isDesktop) navDrawerRef.current.open = false;
  };

  let articleCleanup: (() => void) | null = null;
  const cleanupArticle = () => {
    articleCleanup?.();
    articleCleanup = null;
    setReadProgress(0);
  };

  const navigateHome = (push = true) => {
    cleanupArticle();
    setActiveId(HOME_ID);
    if (push) history.pushState(null, '', chapterUrl(HOME_ID));
    else history.replaceState(null, '', chapterUrl(HOME_ID));
    closeNavDrawerOnMobile();
    renderHomeView();
    syncHead(null, HOME_ID);
    window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' });
  };

  const navigateChapter = (id: string, push = true) => {
    if (id === HOME_ID) {
      navigateHome(push);
      return;
    }
    const chapter = chapters.find((item) => item.id === id) ?? chapters[0];
    if (!chapter) return;
    cleanupArticle();
    setActiveId(chapter.id);
    if (push) history.pushState(null, '', chapterUrl(chapter.id));
    else history.replaceState(null, '', chapterUrl(chapter.id));
    closeNavDrawerOnMobile();
    renderArticleView(chapter);
    syncHead(chapter, chapter.id);
    window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' });
  };

  const markChapterDone = (id: string) => {
    const next = new Set(doneIds());
    next.add(id);
    writeDoneIds(next);
    setDoneIds(next);
  };

  const openCmdk = () => {
    setCmdkQuery('');
    setCmdkActive(0);
    setCmdkOpen(true);
    window.requestAnimationFrame(() => {
      if (cmdkInputRef.current) {
        cmdkInputRef.current.value = '';
        cmdkInputRef.current.focus();
      }
    });
  };

  const closeCmdk = () => {
    setCmdkOpen(false);
  };

  // --- Shell (built once with ranview + ranui) ---
  const themeAttrs = {
    label: t('theme.label'),
    'label-system': t('theme.system'),
    'label-light': t('theme.light'),
    'label-dark': t('theme.dark'),
  };

  const localeSelect = View('r-select')
    .id('locale-select')
    .class('locale-select')
    .attrs({ value: locale.id, trigger: 'click', 'aria-label': t('nav.langMenu') })
    .children(
      LOCALES.map((item) =>
        View('r-option').attrs({ value: item.id, lang: item.lang }).text(item.label),
      ),
    )
    .on('change', (event) => {
      const detail = (event as CustomEvent<{ value?: string }>).detail;
      const targetEl = event.currentTarget as HTMLElement & { value?: string };
      const nextId = detail?.value ?? targetEl.value;
      const next = LOCALES.find((item) => item.id === nextId);
      if (!next || next.id === locale.id) return;
      const dest = showingHome() ? HOME_ID : activeId();
      location.assign(chapterUrl(dest, next));
    });

  const topbar = Header()
    .class('topbar-wrap')
    .children(
      Div()
        .class('topbar')
        .children(
          Div()
            .class('brand')
            .children(
              View('a')
                .id('brand-home')
                .attr('href', chapterUrl(HOME_ID))
                .text('arche')
                .on('click', (e) => {
                  e.preventDefault();
                  navigateHome();
                }),
              Span().class('brand-sep').ariaHidden(true).text('/'),
              View('p').class('brand-tagline').text(t('brand.tagline')),
            ),
          Div()
            .class('topbar-actions')
            .children(
              ButtonBuilder()
                .attr('type', 'button')
                .class('search-trigger')
                .id('search-open')
                .label(t('nav.searchOpen'))
                .children(
                  Span().class('search-trigger-label').text(t('nav.searchOpen')),
                  View('kbd').text(modKeyHint()),
                )
                .on('click', openCmdk),
              localeSelect,
              View('r-theme-switch').attrs(themeAttrs),
              View('r-button')
                .attr('type', 'primary')
                .id('repo-link')
                .text(t('nav.github'))
                .on('click', () => {
                  window.open(SITE.github, '_blank', 'noopener,noreferrer');
                }),
            ),
        ),
      Div()
        .class('read-progress')
        .ariaHidden(true)
        .children(
          Div()
            .class('read-progress-bar')
            .style('width', () => `${readProgress().toFixed(1)}%`),
        ),
    );

  // Build static sidebar structure with reactive state bindings
  const buildSidebarChildren = () => {
    const nodes: (ReturnType<typeof Div> | ReturnType<typeof View>)[] = [];

    nodes.push(
      Div()
        .class('progress')
        .children(
          Div()
            .class('progress-label')
            .children(
              Span().text(t('nav.progress')),
              Span().text(() => `${doneCount()}/${chapters.length}`),
            ),
          View('r-progress')
            .class('sidebar-progress')
            .attr('total', '100')
            .attr('percent', () => String(donePct())),
        ),
    );

    nodes.push(
      View('a')
        .attr('href', chapterUrl(HOME_ID))
        .class('nav-link')
        .boolAttr('aria-current', showingHome, 'page')
        .text(t('nav.home'))
        .on('click', (e) => {
          e.preventDefault();
          navigateHome();
        }),
    );

    let lastPart: PartId | null = null;
    for (const chapter of chapters) {
      if (chapter.partId !== lastPart) {
        lastPart = chapter.partId;
        nodes.push(Div().class('nav-part').text(partLabel(chapter.partId)));
      }
      nodes.push(
        View('a')
          .attr('href', chapterUrl(chapter.id))
          .class('nav-link')
          .boolAttr('aria-current', () => !showingHome() && activeId() === chapter.id, 'page')
          .children(
            Span()
              .class(() => (doneIds().has(chapter.id) ? 'nav-done' : 'nav-done is-hidden'))
              .ariaHidden(true)
              .text('✓'),
            Span().class('nav-ep').text(chapter.ep),
            chapter.title,
          )
          .on('click', (e) => {
            e.preventDefault();
            navigateChapter(chapter.id);
          }),
      );
    }
    return nodes;
  };

  const shell = Div()
    .class('shell')
    .children(
      Div()
        .class('layout')
        .children(
          View('details')
            .class('nav-drawer')
            .id('nav-drawer')
            .ref(navDrawerRef)
            .children(
              View('summary').class('nav-drawer-summary').text(t('nav.chapters')),
              Nav()
                .class('nav')
                .id('nav')
                .label(t('nav.chapters'))
                .ref(navRef)
                .children(...buildSidebarChildren()),
            ),
          Main().class('article').id('article').ref(articleRef),
        ),
    );

  // Search modal powered by ranui <r-modal>
  const cmdkModal = View('r-modal')
    .class('cmdk-modal')
    .boolAttr('hide-header', true)
    .boolAttr('open', cmdkOpen)
    .ref(cmdkModalRef)
    .on('close', () => setCmdkOpen(false))
    .children(
      Div()
        .class('cmdk-panel')
        .children(
          InputBuilder()
            .class('cmdk-input')
            .id('cmdk-input')
            .attrs({
              type: 'search',
              autocomplete: 'off',
              spellcheck: 'false',
              placeholder: t('nav.searchPlaceholder'),
              'aria-controls': 'cmdk-list',
              'aria-autocomplete': 'list',
            })
            .ref(cmdkInputRef)
            .on('input', (event) => {
              setCmdkQuery((event.currentTarget as HTMLInputElement).value);
              setCmdkActive(0);
            }),
          Div().class('cmdk-list').id('cmdk-list').role('listbox').ref(cmdkListRef),
          View('p').class('cmdk-hint').text(t('nav.searchHint')),
        ),
    );

  app.replaceChildren(topbar.build(), shell.build(), cmdkModal.build());
  document.documentElement.classList.remove('js-booting');
  syncNavDrawer();

  // Keep active sidebar link scrolled into view on chapter change
  createEffect(() => {
    void activeId();
    const nav = navRef.current;
    if (!nav || !isDesktop) return;
    const activeEl = nav.querySelector('[aria-current="page"]') as HTMLElement | null;
    if (activeEl) {
      window.requestAnimationFrame(() => activeEl.scrollIntoView({ block: 'nearest' }));
    }
  });

  // Reactive Command Palette list rendering via ranview
  createEffect(() => {
    const list = cmdkListRef.current;
    const input = cmdkInputRef.current;
    if (!list) return;
    const results = cmdkResults();
    const activeIdx = results.length === 0 ? 0 : clamp(cmdkActive(), 0, results.length - 1);

    if (results.length === 0) {
      list.replaceChildren(View('p').class('cmdk-empty').text(t('nav.searchEmpty')).build());
      input?.removeAttribute('aria-activedescendant');
      return;
    }

    const items = results.map((ch, idx) => {
      const optionId = `cmdk-option-${idx}`;
      const isActive = idx === activeIdx;
      return ButtonBuilder()
        .attr('type', 'button')
        .id(optionId)
        .role('option')
        .tabIndex(-1)
        .aria('selected', String(isActive))
        .class(isActive ? 'cmdk-item is-active' : 'cmdk-item')
        .children(
          Span().class('cmdk-ep').text(ch.ep),
          Span().children(
            Span().class('cmdk-title').text(ch.title),
            Span().class('cmdk-summary').text(ch.summary),
          ),
        )
        .on('click', () => {
          closeCmdk();
          navigateChapter(ch.id);
        })
        .on('mousemove', () => {
          if (cmdkActive() !== idx) setCmdkActive(idx);
        })
        .build();
    });

    list.replaceChildren(...items);
    const activeOptionId = `cmdk-option-${activeIdx}`;
    input?.setAttribute('aria-activedescendant', activeOptionId);
    items[activeIdx]?.scrollIntoView({ block: 'nearest' });
  });

  // --- Home View (ranview) ---
  function renderHomeView(): void {
    const article = articleRef.current;
    if (!article) return;
    const done = doneIds();
    const target = chapters.find((ch) => !done.has(ch.id)) ?? chapters[0]!;
    const hasProgress = doneCount() > 0;
    const continueText = hasProgress
      ? t('home.continue', { title: target.title })
      : t('home.continueStart');

    const groups: { partId: PartId; items: Chapter[] }[] = [];
    for (const ch of chapters) {
      const last = groups[groups.length - 1];
      if (!last || last.partId !== ch.partId) {
        groups.push({ partId: ch.partId, items: [ch] });
      } else {
        last.items.push(ch);
      }
    }

    const heroSection = Section()
      .class('home-hero')
      .children(
        Div()
          .class('home-hero-copy')
          .children(
            View('p').class('home-brand').text(t('home.brand')),
            View('h1').text(t('home.title')),
            View('p').class('lede').text(t('home.lede')),
            Div()
              .class('home-continue')
              .children(
                View('r-button')
                  .attr('type', 'primary')
                  .id('continue-btn')
                  .text(continueText)
                  .on('click', () => navigateChapter(target.id)),
                Span()
                  .class('home-progress-meta')
                  .text(() => `${doneCount()}/${chapters.length} · ${t('home.pathLabel')}`),
              ),
          ),
        Div().class('home-figure').children(buildStackFigure()),
      );

    const pathSection = Section()
      .class('home-path')
      .children(
        View('h2').class('home-parts-title').text(t('home.partsHeading')),
        Div()
          .class('home-parts')
          .children(
            groups.map(({ partId, items }) => {
              const read = items.filter((c) => done.has(c.id)).length;
              const mins = items.reduce((sum, c) => sum + c.estimatedMinutes, 0);
              const first = items[0]!;
              return Div()
                .class('home-part')
                .children(
                  Div()
                    .class('home-part-head')
                    .children(
                      View('strong').text(partLabel(partId)),
                      Span().text(t('home.partMeta', { read, total: items.length, mins })),
                    ),
                  View('a')
                    .class('home-part-go')
                    .attr('href', chapterUrl(first.id))
                    .text(first.title)
                    .on('click', (e) => {
                      e.preventDefault();
                      navigateChapter(first.id);
                    }),
                );
            }),
          ),
      );

    article.replaceChildren(heroSection.build(), pathSection.build());
  }

  // --- Article View (ranview + ranui + build-time compiled HTML/MathML) ---
  function renderArticleView(chapter: Chapter): void {
    const article = articleRef.current;
    if (!article) return;

    const { prev, next } = neighborIds(chapter.id);
    const compiledCh = compiledLocale[chapter.id] ?? {
      bodyHtml: '',
      fixHtml: '',
      toc: [],
      mathHtml: '',
    };

    const mdHostRef = createRef<HTMLDivElement>();
    const srcHostRef = createRef<HTMLDivElement>();
    const demoHostRef = createRef<HTMLDivElement>();
    const mathHostRef = createRef<HTMLDivElement>();
    const tocRailRef = createRef<HTMLElement>();
    const tocListRef = createRef<HTMLElement>();
    const markBtnRef = createRef<HTMLElement>();

    const [hasInstrument, setHasInstrument] = signal(false);
    const isChapterDone = computed(() => doneIds().has(chapter.id));
    const showToc = computed(() => (!hasInstrument() || focusMode()) && compiledCh.toc.length >= 2);
    const layoutClass = computed(() => {
      if (!hasInstrument()) return 'lesson-layout is-reading';
      return focusMode() ? 'lesson-layout is-focus' : 'lesson-layout is-split';
    });

    const buildNavCard = (target: Chapter | undefined, dir: 'prev' | 'next') => {
      if (!target) return Span().class('chapter-card-spacer');
      return View('a')
        .class(`chapter-card is-${dir}`)
        .id(`${dir}-chapter`)
        .attr('href', chapterUrl(target.id))
        .children(
          Span()
            .class('chapter-card-label')
            .text(dir === 'prev' ? `← ${t('nav.prev')}` : `${t('nav.next')} →`),
          Span()
            .class('chapter-card-title')
            .children(Span().class('chapter-card-ep').text(target.ep), target.title),
        )
        .on('click', (e) => {
          e.preventDefault();
          navigateChapter(target.id);
        });
    };

    let disposeView = () => {};
    let mountedSource: MountedSource | null = null;
    let onScrollThrottled: (() => void) | null = null;

    createRoot((dispose) => {
      disposeView = dispose;

      const footerChildren: (string | ReturnType<typeof View>)[] = [];
      if (chapter.script) {
        footerChildren.push(
          `${t('article.companionPython')}: `,
          View('code').text(`python ${chapter.script}`),
          ' · ',
        );
      }
      footerChildren.push(
        `${t('article.siteLabel')}: `,
        View('a')
          .attr('href', pageUrl(chapter.id, locale))
          .text(`${ORIGIN.replace('https://', '')}${pagePath(chapter.id, locale)}`),
      );

      const layout = Div()
        .id('lesson-layout')
        .class(layoutClass)
        .children(
          Div()
            .class('lesson-main')
            .children(
              Header()
                .class('article-head')
                .children(
                  Div()
                    .class('article-head-copy')
                    .children(
                      View('p')
                        .class('part-eyebrow')
                        .children(
                          Span().text(partLabel(chapter.partId)),
                          Span().class('eyebrow-dot').ariaHidden(true).text('·'),
                          Span().class('eyebrow-ep').text(`ep${chapter.ep}`),
                          Span().class('eyebrow-dot').ariaHidden(true).text('·'),
                          Span().text(t('article.minutes', { n: chapter.estimatedMinutes })),
                        ),
                      View('h1').text(chapter.title),
                      View('p').class('lede').text(chapter.summary),
                    ),
                  Div()
                    .class('article-actions')
                    .children(
                      ButtonBuilder()
                        .attr('type', 'button')
                        .class('layout-toggle')
                        .id('focus-toggle')
                        .boolAttr('hidden', () => !hasInstrument())
                        .aria('pressed', () => String(focusMode()))
                        .text(() => (focusMode() ? t('article.splitMode') : t('article.focusMode')))
                        .on('click', () => {
                          const nextVal = !focusMode();
                          writeFocusPref(nextVal);
                          setFocusMode(nextVal);
                        }),
                      View('r-button')
                        .id('mark-done')
                        .attr('type', () => (isChapterDone() ? 'text' : 'primary'))
                        .text(() => (isChapterDone() ? t('article.markedDone') : t('article.markDone')))
                        .ref(markBtnRef)
                        .on('click', () => {
                          markChapterDone(chapter.id);
                          const btn = markBtnRef.current;
                          btn?.classList.add('mark-done-pulse');
                          window.setTimeout(() => btn?.classList.remove('mark-done-pulse'), 450);
                        }),
                    ),
                ),
              Div()
                .class('lesson-copy')
                .children(
                  Div()
                    .class('lesson-prose')
                    .id('md-host')
                    .unsafeHtml(compiledCh.bodyHtml)
                    .ref(mdHostRef),
                  compiledCh.fixHtml
                    ? View('r-disclosure-row')
                        .class('fix-disclosure')
                        .attr('heading', t('article.fixHeading'))
                        .boolAttr('expandable', true)
                        .children(
                          Div().class('panel lesson-prose').id('fix-host').unsafeHtml(compiledCh.fixHtml),
                        )
                    : null,
                ),
              Nav()
                .class('chapter-nav')
                .label(t('nav.chapters'))
                .children(buildNavCard(prev, 'prev'), buildNavCard(next, 'next')),
              View('p').class('footer-note').children(...footerChildren),
            ),
          View('aside')
            .class('instrument-rail')
            .id('instrument-rail')
            .label(t('source.heading'))
            .boolAttr('hidden', () => !hasInstrument())
            .children(
              Div().class('src-wrap').id('src-host').boolAttr('hidden', true).ref(srcHostRef),
              Div().class('demo-wrap').id('demo-host').boolAttr('hidden', true).ref(demoHostRef),
              Div()
                .class('math-wrap')
                .id('math-host')
                .boolAttr('hidden', !compiledCh.mathHtml)
                .unsafeHtml(compiledCh.mathHtml)
                .ref(mathHostRef),
            ),
          View('aside')
            .class('toc-rail')
            .id('toc-rail')
            .label(t('nav.toc'))
            .boolAttr('hidden', () => !showToc())
            .ref(tocRailRef)
            .children(
              View('p').class('toc-title').text(t('nav.toc')),
              Nav().class('toc-list').id('toc-list').ref(tocListRef),
            ),
        )
        .build();

      article.replaceChildren(layout);

      // Mount interactive islands (Source + Playground/Visualizer)
      const srcHost = srcHostRef.current;
      if (srcHost) {
        mountedSource = mountSource(srcHost, chapter.id, chapter.script, locale.id, {
          heading: t('source.heading'),
          libraryTab: t('source.libraryTab'),
          labTab: t('source.labTab'),
          empty: t('source.empty'),
          github: t('source.github'),
          copy: t('source.copy'),
          copied: t('source.copied'),
        });
      }

      const demoHost = demoHostRef.current;
      if (demoHost) mountDemo(chapter, demoHost);

      const instrumentPresent =
        Boolean(srcHost && !srcHost.hidden) ||
        Boolean(demoHost && !demoHost.hidden) ||
        Boolean(compiledCh.mathHtml);
      setHasInstrument(instrumentPresent);

      // Build TOC synchronously from build-time extracted headings (zero MutationObserver)
      const tocLinks: { heading: HTMLElement; link: HTMLAnchorElement }[] = [];
      if (mdHostRef.current && tocListRef.current && compiledCh.toc.length >= 2) {
        for (const entry of compiledCh.toc) {
          const heading = mdHostRef.current.querySelector(`#${CSS.escape(entry.id)}`) as HTMLElement | null;
          if (!heading) continue;
          const link = View('a')
            .attr('href', `#${entry.id}`)
            .class(entry.level >= 3 ? 'toc-link is-sub' : 'toc-link')
            .text(entry.text)
            .on('click', (event) => {
              event.preventDefault();
              const top = heading.getBoundingClientRect().top + window.scrollY - 76;
              window.scrollTo({ top: Math.max(0, top), behavior: 'smooth' });
            })
            .build() as HTMLAnchorElement;
          tocLinks.push({ heading, link });
        }
        tocListRef.current.replaceChildren(...tocLinks.map((item) => item.link));
      }

      // Scroll progress + TOC scroll-spy + Source callout sync (throttled via ranuts)
      let lastCalloutIdx = -1;
      const syncScroll = () => {
        const doc = document.documentElement;
        const maxScroll = Math.max(doc.scrollHeight - window.innerHeight, 1);
        setReadProgress(clamp((window.scrollY / maxScroll) * 100, 0, 100));

        if (tocLinks.length > 0 && showToc()) {
          const probe = 104;
          let activeIdx = 0;
          for (let i = 0; i < tocLinks.length; i += 1) {
            if (tocLinks[i]!.heading.getBoundingClientRect().top <= probe) activeIdx = i;
          }
          tocLinks.forEach((item, i) => {
            item.link.classList.toggle('is-active', i === activeIdx);
          });
        }

        if (mountedSource && mountedSource.calloutLines.length > 0 && mdHostRef.current) {
          const lines = mountedSource.calloutLines;
          const hs = queryProseHeadings(mdHostRef.current);
          let nextIdx: number;
          if (hs.length > 0) {
            const probe = Math.min(window.innerHeight * 0.28, 220);
            let idx = 0;
            for (let i = 0; i < hs.length; i += 1) {
              if (hs[i]!.getBoundingClientRect().top <= probe) idx = i;
            }
            nextIdx = hs.length <= 1 ? 0 : Math.round((idx / (hs.length - 1)) * (lines.length - 1));
          } else {
            const rect = mdHostRef.current.getBoundingClientRect();
            const view = Math.min(window.innerHeight * 0.35, 280);
            const span = Math.max(rect.height - view, 1);
            const progress = clamp((view - rect.top) / span, 0, 1);
            nextIdx = Math.floor(progress * lines.length);
          }
          const clampedIdx = clamp(nextIdx, 0, lines.length - 1);
          if (clampedIdx !== lastCalloutIdx) {
            lastCalloutIdx = clampedIdx;
            mountedSource.setActiveCallout(lines[clampedIdx] ?? null);
          }
        }
      };

      onScrollThrottled = throttle(syncScroll, 48);
      syncScroll();
      window.addEventListener('scroll', onScrollThrottled, { passive: true });
    });

    articleCleanup = () => {
      if (onScrollThrottled) window.removeEventListener('scroll', onScrollThrottled);
      mountedSource?.setActiveCallout(null);
      mountedSource?.dispose();
      disposeView();
    };
  }

  // --- Global listeners ---
  window.addEventListener('popstate', () => {
    const ids = new Set(chapters.map((c) => c.id));
    const route = routeFromPathname(location.pathname, ids);
    if (route.locale.id !== locale.id) {
      location.assign(location.pathname);
      return;
    }
    if (route.chapterId === HOME_ID) navigateHome(false);
    else navigateChapter(route.chapterId, false);
  });

  window.addEventListener('keydown', (event) => {
    const metaK = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k';
    if (metaK) {
      event.preventDefault();
      if (cmdkOpen()) closeCmdk();
      else openCmdk();
      return;
    }

    if (cmdkOpen()) {
      const results = cmdkResults();
      if (event.key === 'ArrowDown') {
        event.preventDefault();
        if (results.length > 0) setCmdkActive((cmdkActive() + 1) % results.length);
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        if (results.length > 0) setCmdkActive((cmdkActive() - 1 + results.length) % results.length);
      } else if (event.key === 'Enter') {
        event.preventDefault();
        const target = results[clamp(cmdkActive(), 0, Math.max(0, results.length - 1))];
        if (target) {
          closeCmdk();
          navigateChapter(target.id);
        }
      }
      return;
    }

    if (event.altKey && !event.metaKey && !event.ctrlKey && !showingHome()) {
      const target = event.target as HTMLElement | null;
      const editing =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable;
      if (!editing) {
        const { prev, next } = neighborIds(activeId());
        if (event.key === 'ArrowLeft' && prev) {
          event.preventDefault();
          navigateChapter(prev.id);
        } else if (event.key === 'ArrowRight' && next) {
          event.preventDefault();
          navigateChapter(next.id);
        }
      }
    }
  });

  watchMediaQuery('(min-width: 801px)', (matches) => {
    isDesktop = matches;
    if (matches) syncNavDrawer();
  });

  // Boot initial route
  if (initialIsHome) {
    navigateHome(false);
  } else {
    navigateChapter(boot.chapterId, false);
  }
});
