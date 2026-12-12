/** Interactive concept visualizers for RoPE, GQA, and KV cache. */

import { t } from '../locale';

export type VisualizerKind = 'rope' | 'gqa' | 'kv';

type Copy = {
  hint: string;
  posLabel: string;
  keyLabel: string;
  queryLabel: string;
  kvLabel: string;
  stepLabel: string;
  caption: (state: Record<string, number>) => string;
  noCache?: string;
  withCache?: string;
  showNoCache?: string;
};

function copyFor(kind: VisualizerKind, _localeId: string): Copy {
  if (kind === 'rope') {
    return {
      hint: t('viz.rope.hint'),
      posLabel: t('viz.rope.posLabel'),
      keyLabel: t('viz.rope.keyLabel'),
      queryLabel: '',
      kvLabel: '',
      stepLabel: '',
      caption: (state) => t('viz.rope.caption', state),
    };
  }
  if (kind === 'gqa') {
    return {
      hint: t('viz.gqa.hint'),
      posLabel: '',
      keyLabel: '',
      queryLabel: t('viz.gqa.queryLabel'),
      kvLabel: t('viz.gqa.kvLabel'),
      stepLabel: '',
      caption: (state) => t('viz.gqa.caption', state),
    };
  }
  return {
    hint: t('viz.kv.hint'),
    posLabel: '',
    keyLabel: '',
    queryLabel: '',
    kvLabel: '',
    stepLabel: t('viz.kv.stepLabel'),
    caption: (state) => t('viz.kv.caption', state),
    noCache: t('viz.kv.noCache'),
    withCache: t('viz.kv.withCache'),
    showNoCache: t('viz.kv.showNoCache'),
  };
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function mountRope(root: HTMLElement, localeId: string): void {
  const copy = copyFor('rope', localeId);
  root.replaceChildren();
  const hint = el('p', 'viz-hint', copy.hint);
  const controls = el('div', 'viz-controls');

  const qRange = el('input') as HTMLInputElement;
  qRange.type = 'range';
  qRange.min = '0';
  qRange.max = '16';
  qRange.value = '3';
  qRange.className = 'viz-range';
  const qLabel = el('label', 'viz-label', copy.posLabel);
  qLabel.append(qRange);

  const kRange = el('input') as HTMLInputElement;
  kRange.type = 'range';
  kRange.min = '0';
  kRange.max = '16';
  kRange.value = '7';
  kRange.className = 'viz-range';
  const kLabel = el('label', 'viz-label', copy.keyLabel);
  kLabel.append(kRange);

  controls.append(qLabel, kLabel);

  const stage = el('div', 'viz-stage');
  const canvas = document.createElement('canvas');
  canvas.width = 320;
  canvas.height = 220;
  canvas.className = 'viz-canvas';
  stage.append(canvas);
  const caption = el('p', 'viz-caption');

  const draw = () => {
    const qPos = Number(qRange.value);
    const kPos = Number(kRange.value);
    const rel = Math.abs(qPos - kPos);
    const deg = (rel * 18) % 360;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    const styles = getComputedStyle(canvas);
    const ink = styles.color || '#111';
    const teal =
      getComputedStyle(document.documentElement).getPropertyValue('--arche-teal').trim() ||
      '#0f6e6a';
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2;
    const cy = h / 2 + 6;
    const r = 72;
    ctx.strokeStyle = ink;
    ctx.globalAlpha = 0.22;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 1;

    const qRad = ((qPos * 18) * Math.PI) / 180;
    const kRad = ((kPos * 18) * Math.PI) / 180;

    // K vector
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + r * Math.cos(kRad), cy - r * Math.sin(kRad));
    ctx.strokeStyle = ink;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.beginPath();
    ctx.arc(cx + r * Math.cos(kRad), cy - r * Math.sin(kRad), 4, 0, Math.PI * 2);
    ctx.fillStyle = ink;
    ctx.fill();

    // Q vector (teal)
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + r * Math.cos(qRad), cy - r * Math.sin(qRad));
    ctx.strokeStyle = teal;
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx + r * Math.cos(qRad), cy - r * Math.sin(qRad), 4.5, 0, Math.PI * 2);
    ctx.fillStyle = teal;
    ctx.fill();

    // Arc between them for relative angle
    const a0 = Math.min(qRad, kRad);
    const a1 = Math.max(qRad, kRad);
    ctx.beginPath();
    ctx.arc(cx, cy, r * 0.42, -a1, -a0);
    ctx.strokeStyle = teal;
    ctx.globalAlpha = 0.7;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1;

    ctx.fillStyle = ink;
    ctx.font = '12px IBM Plex Sans, sans-serif';
    ctx.fillText(`Q@${qPos}`, 12, 18);
    ctx.globalAlpha = 0.65;
    ctx.fillText(`K@${kPos}`, 12, 36);
    ctx.globalAlpha = 1;
    caption.textContent = copy.caption({ qPos, kPos, rel, deg });
  };

  qRange.addEventListener('input', draw);
  kRange.addEventListener('input', draw);
  root.append(hint, controls, stage, caption);
  draw();
}

function mountGqa(root: HTMLElement, localeId: string): void {
  const copy = copyFor('gqa', localeId);
  root.replaceChildren();
  const hint = el('p', 'viz-hint', copy.hint);
  const controls = el('div', 'viz-controls');

  const qRange = el('input') as HTMLInputElement;
  qRange.type = 'range';
  qRange.min = '4';
  qRange.max = '16';
  qRange.step = '4';
  qRange.value = '8';
  qRange.className = 'viz-range';
  const qLabel = el('label', 'viz-label', copy.queryLabel);
  qLabel.append(qRange);

  const kvRange = el('input') as HTMLInputElement;
  kvRange.type = 'range';
  kvRange.min = '1';
  kvRange.max = '4';
  kvRange.value = '2';
  kvRange.className = 'viz-range';
  const kvLabel = el('label', 'viz-label', copy.kvLabel);
  kvLabel.append(kvRange);

  controls.append(qLabel, kvLabel);
  const board = el('div', 'viz-gqa-board');
  const caption = el('p', 'viz-caption');

  const render = () => {
    let q = Number(qRange.value);
    let kv = Number(kvRange.value);
    if (q % kv !== 0) {
      while (kv > 1 && q % kv !== 0) kv -= 1;
      kvRange.value = String(kv);
    }
    const group = q / kv;
    board.replaceChildren();
    for (let k = 0; k < kv; k += 1) {
      const col = el('div', 'viz-gqa-col');
      const kvNode = el('div', 'viz-gqa-kv', `KV ${k}`);
      col.append(kvNode);
      const links = el('div', 'viz-gqa-links');
      for (let g = 0; g < group; g += 1) {
        const qi = k * group + g;
        const link = el('div', 'viz-gqa-link');
        link.append(el('span', 'viz-gqa-wire', ''), el('div', 'viz-gqa-q', `Q ${qi}`));
        links.append(link);
      }
      col.append(links);
      board.append(col);
    }
    caption.textContent = copy.caption({ q, kv, group });
  };

  qRange.addEventListener('input', render);
  kvRange.addEventListener('input', render);
  root.append(hint, controls, board, caption);
  render();
}

function mountKv(root: HTMLElement, localeId: string): void {
  const copy = copyFor('kv', localeId);
  root.replaceChildren();
  const hint = el('p', 'viz-hint', copy.hint);
  const promptLen = 5;
  const controls = el('div', 'viz-controls');
  const range = el('input') as HTMLInputElement;
  range.type = 'range';
  range.min = '0';
  range.max = '6';
  range.value = '2';
  range.className = 'viz-range';
  const label = el('label', 'viz-label', copy.stepLabel);
  label.append(range);

  const toggle = el('label', 'viz-label viz-toggle');
  const check = el('input') as HTMLInputElement;
  check.type = 'checkbox';
  check.checked = true;
  toggle.append(check, document.createTextNode(` ${copy.showNoCache ?? ''}`));
  controls.append(label, toggle);

  const withLabel = el('p', 'viz-row-label', copy.withCache ?? '');
  const row = el('div', 'viz-kv-row');
  const noLabel = el('p', 'viz-row-label is-muted', copy.noCache ?? '');
  const noRow = el('div', 'viz-kv-row is-nocache');
  const caption = el('p', 'viz-caption');

  const render = () => {
    const step = Number(range.value);
    const showNoCache = check.checked;
    row.replaceChildren();
    noRow.replaceChildren();
    for (let i = 0; i < promptLen; i += 1) {
      const cell = el('div', 'viz-kv-cell prefill', `P${i}`);
      cell.style.setProperty('--i', String(i));
      row.append(cell);
      if (showNoCache) noRow.append(el('div', 'viz-kv-cell prefill is-ghost', `P${i}`));
    }
    for (let i = 0; i < step; i += 1) {
      const cell = el('div', 'viz-kv-cell decode', `D${i}`);
      cell.style.setProperty('--i', String(promptLen + i));
      row.append(cell);
      if (showNoCache) noRow.append(el('div', 'viz-kv-cell decode is-ghost', `D${i}`));
    }
    noLabel.hidden = !showNoCache;
    noRow.hidden = !showNoCache;
    // Without cache: each decode step re-attends over the whole prompt + earlier tokens.
    const recompute = promptLen * Math.max(step, 1);
    caption.textContent = copy.caption({
      prompt: promptLen,
      step,
      cached: promptLen + step,
      recompute,
    });
  };

  range.addEventListener('input', render);
  check.addEventListener('change', render);
  root.append(hint, controls, withLabel, row, noLabel, noRow, caption);
  render();
}

export function mountVisualizer(
  host: HTMLElement,
  kind: VisualizerKind,
  localeId: string,
): void {
  host.hidden = false;
  const wrap = el('div', 'viz-wrap');
  if (kind === 'rope') mountRope(wrap, localeId);
  else if (kind === 'gqa') mountGqa(wrap, localeId);
  else mountKv(wrap, localeId);
  host.replaceChildren(wrap);
}
