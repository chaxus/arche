import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import { compileSite } from './src/ssg/compile';

const rootDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(rootDir, '..');

function loadRepoPythonSources(): Record<string, string> {
  const out: Record<string, string> = {};
  const walk = (dir: string) => {
    if (!fs.existsSync(dir)) return;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.name.endsWith('.py')) {
        const rel = path.relative(repoRoot, full).replace(/\\/g, '/');
        out[rel] = fs.readFileSync(full, 'utf8');
      }
    }
  };
  walk(path.join(repoRoot, 'arche'));
  walk(path.join(repoRoot, 'chapters'));
  return out;
}

const getCompiledSite = () => compileSite(loadRepoPythonSources());

const VIRTUAL_COMPILED_EN = 'virtual:arche-compiled-en';
const VIRTUAL_COMPILED_CN = 'virtual:arche-compiled-cn';
const VIRTUAL_MANIFEST_EN = 'virtual:arche-manifest-en';
const VIRTUAL_MANIFEST_CN = 'virtual:arche-manifest-cn';
const VIRTUAL_SOURCES_ID = 'virtual:arche-sources';

const VIRTUAL_IDS = new Set([
  VIRTUAL_COMPILED_EN,
  VIRTUAL_COMPILED_CN,
  VIRTUAL_MANIFEST_EN,
  VIRTUAL_MANIFEST_CN,
  VIRTUAL_SOURCES_ID,
]);

const CONTENT_TYPES: Record<string, string> = {
  xml: 'application/xml',
  txt: 'text/plain',
  md: 'text/markdown',
  json: 'application/json',
};

/** Expose build-time Shiki + Temml compiled chapters (split by locale) and highlighted Python sources. */
function compiledContentPlugin(): Plugin {
  return {
    name: 'arche:compiled-content',
    resolveId(id) {
      if (VIRTUAL_IDS.has(id)) return `\0${id}`;
      return null;
    },
    async load(id) {
      if (id === `\0${VIRTUAL_COMPILED_EN}`) {
        const { compiled } = await getCompiledSite();
        return `export default ${JSON.stringify(compiled.root)};`;
      }
      if (id === `\0${VIRTUAL_COMPILED_CN}`) {
        const { compiled } = await getCompiledSite();
        return `export default ${JSON.stringify(compiled.cn)};`;
      }
      if (id === `\0${VIRTUAL_MANIFEST_EN}` || id === `\0${VIRTUAL_MANIFEST_CN}`) {
        const { CHAPTERS_EN } = await import('./src/content/en');
        const { CHAPTERS_CN } = await import('./src/content/cn');
        const list = id === `\0${VIRTUAL_MANIFEST_CN}` ? CHAPTERS_CN : CHAPTERS_EN;
        const slim = list.map(({ markdown: _md, ...meta }) => meta);
        return `export default ${JSON.stringify(slim)};`;
      }
      if (id === `\0${VIRTUAL_SOURCES_ID}`) {
        const { sources } = await getCompiledSite();
        return `export default ${JSON.stringify(sources)};`;
      }
      return null;
    },
  };
}

/** Dev: serve virtual site files + SPA fallback for chapter routes. Build: emit all 66 SSG pages + site files. */
function archeSsgPlugin(): Plugin {
  return {
    name: 'arche:ssg',
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const bare = (req.url ?? '').split('?')[0] ?? '';
        const rel = bare.replace(/^\//, '');
        if (rel) {
          const { siteFiles } = await getCompiledSite();
          const content = siteFiles[rel];
          if (content !== undefined) {
            const ext = rel.split('.').pop() ?? 'txt';
            res.setHeader('Content-Type', `${CONTENT_TYPES[ext] ?? 'text/plain'}; charset=utf-8`);
            res.end(content);
            return;
          }
        }
        if (
          !bare.startsWith('/@') &&
          !bare.startsWith('/src') &&
          !bare.startsWith('/node_modules') &&
          !bare.startsWith('/assets') &&
          !path.extname(bare)
        ) {
          req.url = '/index.html';
        }
        next();
      });
    },
    async generateBundle(_options, bundle) {
      const { pages, siteFiles } = await getCompiledSite();

      // Collect Vite's resolved hashed assets directly from the bundle (no HTML regex scraping).
      const baseAssetTags: string[] = [];
      let vendorChunk = '';
      let manifestEn = '';
      let manifestCn = '';
      let compiledEn = '';
      let compiledCn = '';

      for (const item of Object.values(bundle)) {
        if (item.type === 'asset' && item.fileName.endsWith('.css')) {
          baseAssetTags.push(`<link rel="stylesheet" crossorigin href="/${item.fileName}" />`);
        }
      }
      for (const item of Object.values(bundle)) {
        if (item.type === 'chunk') {
          if (item.isEntry) {
            baseAssetTags.push(`<script type="module" crossorigin src="/${item.fileName}"></script>`);
          } else if (item.fileName.includes('vendor-ran')) {
            vendorChunk = item.fileName;
          } else if (item.fileName.includes('arche-manifest-en')) {
            manifestEn = item.fileName;
          } else if (item.fileName.includes('arche-manifest-cn')) {
            manifestCn = item.fileName;
          } else if (item.fileName.includes('arche-compiled-en')) {
            compiledEn = item.fileName;
          } else if (item.fileName.includes('arche-compiled-cn')) {
            compiledCn = item.fileName;
          }
        }
      }

      // Emit all pre-rendered static HTML pages with locale-specific modulepreload hints.
      for (const page of pages) {
        const isCn = page.relPath.startsWith('cn/');
        const preloads = [vendorChunk, isCn ? manifestCn : manifestEn, isCn ? compiledCn : compiledEn]
          .filter(Boolean)
          .map((f) => `<link rel="modulepreload" crossorigin href="/${f}" />`);
        const html = page.renderHtml([...preloads, ...baseAssetTags]);
        const existing = bundle[page.relPath];
        if (existing && existing.type === 'asset') {
          existing.source = html;
        } else {
          this.emitFile({
            type: 'asset',
            fileName: page.relPath,
            source: html,
          });
        }
      }

      // Emit sitemap.xml, llms.txt, llms-full.txt, meta.json, and per-chapter .md endpoints.
      for (const [fileName, source] of Object.entries(siteFiles)) {
        this.emitFile({
          type: 'asset',
          fileName,
          source,
        });
      }
    },
  };
}

export default defineConfig({
  root: '.',
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/ranui') || id.includes('node_modules/@alixex/ranview') || id.includes('node_modules/ranuts')) {
            return 'vendor-ran';
          }
          return undefined;
        },
      },
    },
  },
  server: {
    port: 5173,
    fs: {
      allow: [rootDir, repoRoot],
    },
  },
  plugins: [compiledContentPlugin(), archeSsgPlugin()],
});
