#!/usr/bin/env node
/**
 * Post-build SSG verification for web/dist/.
 * Checks: expected HTML pages, canonical/hreflang/OG/JSON-LD, GEO/site files,
 * per-chapter markdown endpoints, and leaked local machine paths.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.resolve(__dirname, '..', 'dist');

const errors = [];
const fail = (msg) => errors.push(msg);

if (!fs.existsSync(distDir)) {
  console.error('verify-dist: dist/ does not exist. Run `npm run build` first.');
  process.exit(1);
}

const REQUIRED_ROOT_FILES = ['index.html', 'cn/index.html', 'sitemap.xml', 'llms.txt', 'llms-full.txt', 'meta.json'];
for (const rel of REQUIRED_ROOT_FILES) {
  const full = path.join(distDir, rel);
  if (!fs.existsSync(full) || fs.statSync(full).size === 0) {
    fail(`missing or empty required file: ${rel}`);
  }
}

function walk(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full, out);
    else out.push(full);
  }
  return out;
}

const allFiles = walk(distDir);
const htmlFiles = allFiles.filter((f) => f.endsWith('.html'));
const mdFiles = allFiles.filter((f) => f.endsWith('.md'));

if (htmlFiles.length < 60) {
  fail(`expected >= 60 prerendered HTML pages, found ${htmlFiles.length}`);
}
if (mdFiles.length < 60) {
  fail(`expected >= 60 per-chapter .md endpoints, found ${mdFiles.length}`);
}

const LOCAL_PATH_RE = /\/(?:Users|home)\/[A-Za-z0-9._-]+\//;

for (const file of htmlFiles) {
  const rel = path.relative(distDir, file);
  const html = fs.readFileSync(file, 'utf8');
  if (!html.includes('<link rel="canonical"')) fail(`${rel}: missing canonical link`);
  if (!html.includes('hreflang="x-default"')) fail(`${rel}: missing hreflang x-default`);
  if (!html.includes('property="og:title"')) fail(`${rel}: missing og:title`);
  if (!html.includes('application/ld+json')) fail(`${rel}: missing JSON-LD`);
  if (!html.includes('type="module"')) fail(`${rel}: missing Vite module script`);
  if (!html.includes('rel="stylesheet"')) fail(`${rel}: missing Vite stylesheet`);
  if (LOCAL_PATH_RE.test(html)) fail(`${rel}: leaked local filesystem path`);
}

for (const rel of ['meta.json', 'sitemap.xml', 'llms.txt', 'llms-full.txt']) {
  const full = path.join(distDir, rel);
  if (!fs.existsSync(full)) continue;
  const text = fs.readFileSync(full, 'utf8');
  if (LOCAL_PATH_RE.test(text)) fail(`${rel}: leaked local filesystem path`);
  if (rel === 'meta.json') {
    try {
      const parsed = JSON.parse(text);
      if (!Array.isArray(parsed.locales) || parsed.locales.length < 2) {
        fail('meta.json: expected at least 2 locales');
      }
    } catch (err) {
      fail(`meta.json: invalid JSON (${err.message})`);
    }
  }
}

if (errors.length > 0) {
  console.error(`verify-dist failed (${errors.length}):`);
  for (const e of errors) console.error(`  - ${e}`);
  process.exit(1);
}

console.log(
  `verify-dist ok: ${htmlFiles.length} html pages, ${mdFiles.length} markdown endpoints, sitemap + llms + meta.json verified`,
);
