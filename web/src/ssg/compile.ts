import {
  createStaticMarkdown,
  renderMathToHtml,
  type StaticMarkdownRenderer,
  type StaticTocEntry,
} from 'ranui/markdown-static';
import { escapeHtml } from 'ranui/builder';
import { chaptersFor, type Chapter } from '../content/index';
import { chaptersInPartOrder } from '../content/types';
import { LOCALES, type LocaleDef } from '../i18n/locales';

type LocaleId = LocaleDef['id'];
import { HOME_ID, ORIGIN, SITE, pagePath, pageUrl } from '../site';
import enMessages from '../locale/en.json';
import zhMessages from '../locale/zh-CN.json';

export type CompiledChapter = {
  bodyHtml: string;
  fixHtml: string;
  toc: StaticTocEntry[];
  mathHtml: string;
};

export type CompiledMap = Record<LocaleId, Record<string, CompiledChapter>>;

export type SsgPage = {
  relPath: string;
  pathname: string;
  renderHtml: (assetTags: string[]) => string;
};

export type CompiledSite = {
  compiled: CompiledMap;
  sources: Record<string, string[]>;
  pages: SsgPage[];
  siteFiles: Record<string, string>;
};

function highlightPythonLines(md: StaticMarkdownRenderer, code: string): string[] {
  const trimmed = code.replace(/\n$/, '');
  const html = md.render(`\`\`\`python\n${trimmed}\n\`\`\``).html;
  const codeMatch = html.match(/<code[^>]*>([\s\S]*?)<\/code>/);
  if (!codeMatch) return trimmed.split('\n').map((l) => escapeHtml(l || ' '));
  const lines: string[] = [];
  const lineRe = /<span class="line">([\s\S]*?)<\/span>(?=\n|$)/g;
  let m: RegExpExecArray | null;
  while ((m = lineRe.exec(codeMatch[1]!))) {
    lines.push(m[1] || ' ');
  }
  return lines.length > 0 ? lines : trimmed.split('\n').map((l) => escapeHtml(l || ' '));
}

const GA_MEASUREMENT_ID = 'G-0MPS5WH1C0';
const STATIC_LANGS = ['python', 'shell', 'bash', 'powershell', 'json', 'ts', 'js', 'markdown'] as const;

function splitLessonMarkdown(md: string): { body: string; fix: string } {
  const heading = md.match(/^##\s+(Fix|翻车)\s*$/m);
  if (!heading || heading.index == null) {
    const inline = md.match(/\n\*\*(?:Fix|翻车)[：:]\*\*\s*([^\n]+)/);
    if (inline && inline.index != null) {
      return {
        body:
          `${md.slice(0, inline.index)}${md.slice(inline.index + inline[0].length)}`.trimEnd() + '\n',
        fix: (inline[1] ?? '').trim(),
      };
    }
    return { body: md, fix: '' };
  }
  const after = md.slice(heading.index + heading[0].length);
  const next = after.match(/\n##\s+/);
  if (next && next.index != null) {
    return {
      body: `${md.slice(0, heading.index)}${after.slice(next.index + 1)}`.trimEnd() + '\n',
      fix: after.slice(0, next.index).trim(),
    };
  }
  return {
    body: md.slice(0, heading.index).trimEnd() + '\n',
    fix: after.trim(),
  };
}

function ogLocaleFor(locale: LocaleDef): string {
  return locale.id === 'cn' ? 'zh_CN' : 'en_US';
}

function messagesFor(locale: LocaleDef): typeof enMessages {
  return locale.id === 'cn' ? zhMessages : enMessages;
}

function markdownEndpointPath(chapterId: string, locale: LocaleDef): string {
  return locale.dir ? `/${locale.dir}/${chapterId}.md` : `/${chapterId}.md`;
}

function inlineThemeScript(): string {
  return `<script>try{var t=localStorage.getItem('ran-theme');if(t==='light'||t==='dark'){document.documentElement.setAttribute('data-ran-theme',t);document.documentElement.setAttribute('theme',t);}}catch{}</script>`;
}

function deferredGaScript(): string {
  return `<script>if(!navigator.webdriver&&/(^|\\.)chaxus\\.com$/.test(location.hostname)&&!(navigator.globalPrivacyControl||navigator.doNotTrack==='1'||window.doNotTrack==='1')){window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}gtag('js',new Date());gtag('config','${GA_MEASUREMENT_ID}',{anonymize_ip:true,allow_google_signals:false,allow_ad_personalization_signals:false});window.addEventListener('load',function(){var load=function(){var s=document.createElement('script');s.async=true;s.src='https://www.googletagmanager.com/gtag/js?id=${GA_MEASUREMENT_ID}';document.head.appendChild(s);};if('requestIdleCallback' in window){requestIdleCallback(load,{timeout:3000});}else{setTimeout(load,1200);}});}</script>`;
}

function buildHeadTags(opts: {
  locale: LocaleDef;
  chapterId: string;
  title: string;
  description: string;
  assetTags: string[];
}): string {
  const { locale, chapterId, title, description, assetTags } = opts;
  const url = pageUrl(chapterId, locale);
  const tags: string[] = [
    `<meta charset="UTF-8" />`,
    `<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />`,
    `<title>${escapeHtml(title)}</title>`,
    `<meta name="description" content="${escapeHtml(description)}" />`,
    `<meta name="author" content="chaxus" />`,
    `<meta name="theme-color" media="(prefers-color-scheme: light)" content="#f4f2ec" />`,
    `<meta name="theme-color" media="(prefers-color-scheme: dark)" content="#121614" />`,
    `<link rel="canonical" href="${url}" />`,
  ];

  for (const other of LOCALES) {
    tags.push(`<link rel="alternate" hreflang="${other.lang}" href="${pageUrl(chapterId, other)}" />`);
  }
  tags.push(`<link rel="alternate" hreflang="x-default" href="${pageUrl(chapterId, LOCALES[0]!)}" />`);
  if (chapterId !== HOME_ID) {
    tags.push(
      `<link rel="alternate" type="text/markdown" title="${escapeHtml(title)}" href="${ORIGIN}${markdownEndpointPath(chapterId, locale)}" />`,
    );
  }
  tags.push(
    `<link rel="alternate" type="text/plain" title="llms.txt" href="${ORIGIN}/llms.txt" />`,
    `<link rel="alternate" type="text/plain" title="llms-full.txt" href="${ORIGIN}/llms-full.txt" />`,
    `<link rel="alternate" type="application/json" title="arche metadata" href="${ORIGIN}/meta.json" />`,
    `<meta property="og:type" content="${chapterId === HOME_ID ? 'website' : 'article'}" />`,
    `<meta property="og:site_name" content="${SITE.name}" />`,
    `<meta property="og:title" content="${escapeHtml(title)}" />`,
    `<meta property="og:description" content="${escapeHtml(description)}" />`,
    `<meta property="og:url" content="${url}" />`,
    `<meta property="og:locale" content="${ogLocaleFor(locale)}" />`,
    `<meta name="twitter:card" content="summary" />`,
    `<meta name="twitter:title" content="${escapeHtml(title)}" />`,
    `<meta name="twitter:description" content="${escapeHtml(description)}" />`,
  );

  const jsonLd =
    chapterId === HOME_ID
      ? {
          '@context': 'https://schema.org',
          '@type': 'WebSite',
          name: SITE.name,
          url: ORIGIN,
          description,
          author: { '@type': 'Person', name: 'chaxus', url: 'https://chaxus.com/' },
          inLanguage: LOCALES.map((l) => l.lang),
        }
      : {
          '@context': 'https://schema.org',
          '@type': 'LearningResource',
          name: title,
          description,
          url,
          isPartOf: { '@type': 'WebSite', name: SITE.name, url: ORIGIN },
          inLanguage: locale.lang,
          learningResourceType: 'chapter',
        };
  tags.push(`<script type="application/ld+json">${JSON.stringify(jsonLd)}</script>`);
  tags.push(
    `<link rel="preconnect" href="https://fonts.googleapis.com" />`,
    `<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />`,
    `<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=IBM+Plex+Sans:wght@400;600;700&display=swap" rel="stylesheet" />`,
    `<style>.js-booting .ssg-article{opacity:0}</style>`,
    `<script>document.documentElement.classList.add('js-booting');window.setTimeout(function(){document.documentElement.classList.remove('js-booting')},1500);</script>`,
    inlineThemeScript(),
    ...assetTags,
    deferredGaScript(),
  );
  return tags.join('\n    ');
}

function buildDocumentHtml(opts: {
  locale: LocaleDef;
  chapterId: string;
  title: string;
  heading: string;
  description: string;
  bodyHtml: string;
  assetTags: string[];
}): string {
  const head = buildHeadTags(opts);
  return `<!doctype html>
<html lang="${opts.locale.lang}">
  <head>
    ${head}
  </head>
  <body>
    <div id="app">
      <article class="ssg-article lesson-prose" data-chapter="${escapeHtml(opts.chapterId)}">
        <p class="ssg-brand"><a href="${pagePath(HOME_ID, opts.locale)}">arche</a></p>
        <h1>${escapeHtml(opts.heading)}</h1>
        <p class="ssg-lede">${escapeHtml(opts.description)}</p>
        ${opts.bodyHtml}
      </article>
    </div>
  </body>
</html>
`;
}

function renderSitemap(urls: string[]): string {
  const today = new Date().toISOString().slice(0, 10);
  const body = urls
    .map((url) => `  <url><loc>${url}</loc><lastmod>${today}</lastmod></url>`)
    .join('\n');
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${body}\n</urlset>\n`;
}

function renderLlmsTxt(localeChapters: Map<LocaleId, Chapter[]>): string {
  const lines: string[] = [
    '# arche',
    '',
    `> ${SITE.descriptionEn}`,
    `> ${SITE.descriptionCn}`,
    '',
    `- Site: ${ORIGIN}/`,
    `- Chinese: ${ORIGIN}/cn/`,
    `- Full text: ${ORIGIN}/llms-full.txt`,
    `- Source: ${SITE.github}`,
    '',
  ];
  for (const locale of LOCALES) {
    lines.push(`## ${locale.label} (${locale.lang})`);
    lines.push('');
    for (const ch of localeChapters.get(locale.id) ?? []) {
      const ep = ch.ep ? `ep${ch.ep} — ` : '';
      lines.push(`- [${ep}${ch.title}](${pageUrl(ch.id, locale)}): ${ch.summary}`);
    }
    lines.push('');
  }
  return `${lines.join('\n').trim()}\n`;
}

function renderLlmsFull(localeChapters: Map<LocaleId, Chapter[]>): string {
  const sections: string[] = [
    '# arche — Full Course Reference',
    '',
    `> ${SITE.descriptionEn}`,
    `> ${SITE.descriptionCn}`,
    `Source: ${SITE.github}`,
    '',
  ];
  for (const locale of LOCALES) {
    sections.push(`# ${locale.label} (${locale.lang})`, '');
    for (const ch of localeChapters.get(locale.id) ?? []) {
      sections.push(`## ${ch.title}`);
      sections.push(`URL: ${pageUrl(ch.id, locale)}`);
      sections.push(`Summary: ${ch.summary}`);
      sections.push('');
      sections.push(ch.markdown.trim());
      sections.push('');
    }
  }
  return `${sections.join('\n').trim()}\n`;
}

function renderMetaJson(localeChapters: Map<LocaleId, Chapter[]>): string {
  const payload = {
    name: SITE.name,
    url: ORIGIN,
    repository: SITE.github,
    description: {
      en: SITE.descriptionEn,
      'zh-CN': SITE.descriptionCn,
    },
    llmsTxt: `${ORIGIN}/llms.txt`,
    llmsFullTxt: `${ORIGIN}/llms-full.txt`,
    sitemap: `${ORIGIN}/sitemap.xml`,
    locales: LOCALES.map((locale) => ({
      id: locale.id,
      lang: locale.lang,
      label: locale.label,
      home: pageUrl(HOME_ID, locale),
      chapters: (localeChapters.get(locale.id) ?? []).map((ch) => ({
        id: ch.id,
        ep: ch.ep,
        title: ch.title,
        summary: ch.summary,
        url: pageUrl(ch.id, locale),
        markdownUrl: `${ORIGIN}${markdownEndpointPath(ch.id, locale)}`,
      })),
    })),
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}

let cachedPromise: Promise<CompiledSite> | null = null;

export function compileSite(rawSources: Record<string, string> = {}): Promise<CompiledSite> {
  if (cachedPromise) return cachedPromise;
  cachedPromise = (async () => {
    const md = await createStaticMarkdown({
      langs: STATIC_LANGS,
      langAliases: { sh: 'shell', zsh: 'shell', py: 'python', text: null, txt: null },
      tocLevels: [2, 3],
      headingAnchor: true,
      renderMath: true,
    });

    const compiled: CompiledMap = { root: {}, cn: {} };
    const localeChapters = new Map<LocaleId, Chapter[]>();
    const pages: SsgPage[] = [];
    const sitemapUrls: string[] = [];
    const siteFiles: Record<string, string> = {};

    for (const locale of LOCALES) {
      const list = chaptersInPartOrder(chaptersFor(locale));
      localeChapters.set(locale.id, list);
      const msgs = messagesFor(locale);
      const homePath = pagePath(HOME_ID, locale);
      const homeRel = locale.dir ? `${locale.dir}/index.html` : 'index.html';
      sitemapUrls.push(pageUrl(HOME_ID, locale));

      const homeTocHtml = `<ol class="ssg-toc">${list
        .map(
          (ch) =>
            `<li><a href="${pagePath(ch.id, locale)}">${escapeHtml(ch.title)}</a> — ${escapeHtml(ch.summary)}</li>`,
        )
        .join('')}</ol>`;

      pages.push({
        relPath: homeRel,
        pathname: homePath,
        renderHtml: (assetTags) =>
          buildDocumentHtml({
            locale,
            chapterId: HOME_ID,
            title: msgs['home.metaTitle'],
            heading: msgs['home.title'],
            description: locale.id === 'cn' ? SITE.descriptionCn : SITE.descriptionEn,
            bodyHtml: homeTocHtml,
            assetTags,
          }),
      });

      for (const ch of list) {
        const { body, fix } = splitLessonMarkdown(ch.markdown);
        const renderedBody = md.render(body);
        const renderedFix = fix ? md.render(fix).html : '';
        const mathHtml = ch.latex ? renderMathToHtml(ch.latex, true) : '';

        compiled[locale.id][ch.id] = {
          bodyHtml: renderedBody.html,
          fixHtml: renderedFix,
          toc: renderedBody.toc,
          mathHtml,
        };

        const pathname = pagePath(ch.id, locale);
        const relPath = locale.dir ? `${locale.dir}/${ch.id}/index.html` : `${ch.id}/index.html`;
        sitemapUrls.push(pageUrl(ch.id, locale));

        const mdRel = markdownEndpointPath(ch.id, locale).replace(/^\//, '');
        siteFiles[mdRel] = `# ${ch.title}\n\n> ${ch.summary}\n\n${ch.markdown.trim()}\n`;

        const ssgBody = [
          renderedBody.html,
          mathHtml ? `<div class="math-wrap">${mathHtml}</div>` : '',
          renderedFix ? `<section><h2>${escapeHtml(msgs['article.fixHeading'])}</h2>${renderedFix}</section>` : '',
        ]
          .filter(Boolean)
          .join('\n');

        pages.push({
          relPath,
          pathname,
          renderHtml: (assetTags) =>
            buildDocumentHtml({
              locale,
              chapterId: ch.id,
              title: `${ch.title} — arche`,
              heading: ch.title,
              description: ch.summary,
              bodyHtml: ssgBody,
              assetTags,
            }),
        });
      }
    }

    siteFiles['sitemap.xml'] = renderSitemap(sitemapUrls);
    siteFiles['llms.txt'] = renderLlmsTxt(localeChapters);
    siteFiles['llms-full.txt'] = renderLlmsFull(localeChapters);
    siteFiles['meta.json'] = renderMetaJson(localeChapters);

    // Pre-highlight all arche/ and chapters/ Python files once with Shiki dual-theme.
    const sources: Record<string, string[]> = {};
    for (const [rel, raw] of Object.entries(rawSources)) {
      sources[rel] = highlightPythonLines(md, raw);
    }

    return { compiled, sources, pages, siteFiles };
  })();
  return cachedPromise;
}
