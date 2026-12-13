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

const VIRTUAL_COMPILED_ID = 'virtual:arche-compiled';
const RESOLVED_VIRTUAL_COMPILED_ID = `\0${VIRTUAL_COMPILED_ID}`;
const VIRTUAL_SOURCES_ID = 'virtual:arche-sources';
const RESOLVED_VIRTUAL_SOURCES_ID = `\0${VIRTUAL_SOURCES_ID}`;

const CONTENT_TYPES: Record<string, string> = {
  xml: 'application/xml',
  txt: 'text/plain',
  md: 'text/markdown',
  json: 'application/json',
};

/** Expose build-time Shiki + Temml compiled chapters and highlighted Python sources to the browser. */
function compiledContentPlugin(): Plugin {
  return {
    name: 'arche:compiled-content',
    resolveId(id) {
      if (id === VIRTUAL_COMPILED_ID) return RESOLVED_VIRTUAL_COMPILED_ID;
      if (id === VIRTUAL_SOURCES_ID) return RESOLVED_VIRTUAL_SOURCES_ID;
      return null;
    },
    async load(id) {
      if (id === RESOLVED_VIRTUAL_COMPILED_ID) {
        const { compiled } = await getCompiledSite();
        return `export default ${JSON.stringify(compiled)};`;
      }
      if (id === RESOLVED_VIRTUAL_SOURCES_ID) {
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
      const assetTags: string[] = [];
      for (const item of Object.values(bundle)) {
        if (item.type === 'asset' && item.fileName.endsWith('.css')) {
          assetTags.push(`<link rel="stylesheet" crossorigin href="/${item.fileName}" />`);
        }
      }
      for (const item of Object.values(bundle)) {
        if (item.type === 'chunk' && item.isEntry) {
          assetTags.push(`<script type="module" crossorigin src="/${item.fileName}"></script>`);
        }
      }

      // Emit all 66 pre-rendered static HTML pages (update Vite's index.html in place to avoid overwrite warning).
      for (const page of pages) {
        const html = page.renderHtml(assetTags);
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
  },
  server: {
    port: 5173,
    fs: {
      allow: [rootDir, repoRoot],
    },
  },
  plugins: [compiledContentPlugin(), archeSsgPlugin()],
});
