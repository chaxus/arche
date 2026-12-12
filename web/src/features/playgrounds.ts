/** In-browser teaching playgrounds (not full PyTorch / Llama weights). */

import { Div, InputBuilder, Label, Span, View, createRef } from 'ranui/builder';
import { t } from '../locale';

export type PlaygroundLocale = 'en' | 'cn';

/** Teaching BPE on UTF-8 bytes (same idea as production). Merges are ASCII demos. */
const MERGE_STRINGS: [string, string][] = [
  ['t', 'h'],
  ['h', 'e'],
  ['i', 'n'],
  ['e', 'r'],
  ['a', 'n'],
  ['r', 'e'],
  ['o', 'n'],
  ['e', 'n'],
  ['a', 't'],
  ['e', 'd'],
  ['i', 's'],
  ['o', 'r'],
  ['i', 't'],
  ['a', 'l'],
  ['a', 'r'],
  ['s', 't'],
  ['e', 's'],
  ['n', 'g'],
  ['o', 'u'],
  ['i', 'o'],
  ['l', 'e'],
  ['v', 'e'],
  ['c', 'o'],
  ['m', 'e'],
  ['c', 'a'],
  ['th', 'e'],
  ['the', ' '],
  ['i', 'ng'],
  ['on', ' '],
  ['at', ' '],
];

const enc = new TextEncoder();
const dec = new TextDecoder();

type Piece = Uint8Array;

function bytesKey(p: Piece): string {
  return Array.from(p).join(',');
}

function strToBytes(s: string): Piece {
  return enc.encode(s);
}

function bytesToDisplay(p: Piece): string {
  try {
    return dec.decode(p);
  } catch {
    return Array.from(p)
      .map((b) => `\\x${b.toString(16).padStart(2, '0')}`)
      .join('');
  }
}

function concatBytes(a: Piece, b: Piece): Piece {
  const out = new Uint8Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}

function eqBytes(a: Piece, b: Piece): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) return false;
  return true;
}

function buildTeachVocab(): {
  pieceToId: Map<string, number>;
  idToPiece: Piece[];
  merges: [Piece, Piece][];
} {
  const idToPiece: Piece[] = [];
  const pieceToId = new Map<string, number>();
  const add = (p: Piece) => {
    const k = bytesKey(p);
    if (pieceToId.has(k)) return;
    pieceToId.set(k, idToPiece.length);
    idToPiece.push(p);
  };
  for (let b = 0; b < 256; b += 1) add(Uint8Array.of(b));
  const merges: [Piece, Piece][] = MERGE_STRINGS.map(([a, b]) => {
    const left = strToBytes(a);
    const right = strToBytes(b);
    add(concatBytes(left, right));
    return [left, right];
  });
  return { pieceToId, idToPiece, merges };
}

const TEACH = buildTeachVocab();

export function teachBpeEncode(text: string): { tokens: string[]; ids: number[] } {
  let parts: Piece[] = [...enc.encode(text)].map((b) => Uint8Array.of(b));
  for (const [a, b] of TEACH.merges) {
    const next: Piece[] = [];
    for (let i = 0; i < parts.length; i += 1) {
      if (i + 1 < parts.length && eqBytes(parts[i]!, a) && eqBytes(parts[i + 1]!, b)) {
        next.push(concatBytes(a, b));
        i += 1;
      } else {
        next.push(parts[i]!);
      }
    }
    parts = next;
  }
  const ids = parts.map((p) => TEACH.pieceToId.get(bytesKey(p)) ?? 0);
  const tokens = parts.map(bytesToDisplay);
  return { tokens, ids };
}

export function teachBpeDecode(ids: number[]): string {
  const bytes: number[] = [];
  for (const id of ids) {
    const piece = TEACH.idToPiece[id];
    if (!piece) continue;
    for (const b of piece) bytes.push(b);
  }
  return dec.decode(Uint8Array.from(bytes));
}

function showToken(tok: string): string {
  if (tok === ' ') return '␠';
  if (tok === '\n') return '\\n';
  return tok;
}

export function mountTokenizerPlayground(host: HTMLElement, _locale: PlaygroundLocale): void {
  host.hidden = false;
  const inputRef = createRef<HTMLTextAreaElement>();
  const fertRef = createRef<HTMLDivElement>();
  const chipsRef = createRef<HTMLDivElement>();
  const idsRef = createRef<HTMLPreElement>();
  const decRef = createRef<HTMLPreElement>();

  const paint = () => {
    const text = inputRef.current?.value ?? '';
    const { tokens, ids } = teachBpeEncode(text);
    const chars = [...text].length || 1;
    const fertility = ids.length / chars;

    chipsRef.current?.replaceChildren(
      ...tokens.map((tok) => Span().class('pg-chip').text(showToken(tok)).build()),
    );
    fertRef.current?.replaceChildren(
      Span().class('pg-pill pg-pill-token').text(t('pg.tok.fertility')).build(),
      View('strong').text(fertility.toFixed(2)).build(),
      Span()
        .class('pg-meta-sub')
        .text(t('pg.tok.ratio', { tokens: ids.length, chars }))
        .build(),
    );
    if (idsRef.current) idsRef.current.textContent = `[${ids.join(', ')}]  (${ids.length})`;
    if (decRef.current) decRef.current.textContent = JSON.stringify(teachBpeDecode(ids));
  };

  const card = View('r-card')
    .attrs({ heading: t('pg.heading'), description: 'tokenizer' })
    .children(
      View('p').class('demo-hint').text(t('pg.tok.hint')),
      View('textarea')
        .class('pg-input')
        .id('pg-tok-in')
        .attrs({ rows: '3', spellcheck: 'false' })
        .text(t('pg.tok.inputPh'))
        .ref(inputRef)
        .on('input', paint),
      Div()
        .class('pg-actions')
        .children(
          View('r-button')
            .attr('type', 'primary')
            .id('pg-tok-run')
            .text(t('pg.tok.encode'))
            .on('click', paint),
        ),
      View('p').class('pg-note').text(t('pg.tok.note')),
      Div().class('pg-meta').id('pg-tok-fert').ref(fertRef),
      Div()
        .class('pg-block')
        .children(
          View('strong').text(t('pg.tok.tokens')),
          Div().class('pg-chips').id('pg-tok-chips').ref(chipsRef),
        ),
      Div()
        .class('pg-block')
        .children(
          View('strong').text(t('pg.tok.ids')),
          View('pre').class('demo-out').id('pg-tok-ids').ref(idsRef),
        ),
      Div()
        .class('pg-block')
        .children(
          View('strong').text(t('pg.tok.decoded')),
          View('pre').class('demo-out').id('pg-tok-dec').ref(decRef),
        ),
    )
    .build();

  host.replaceChildren(card);
  paint();
}

/** Fixed tiny embedding table for teaching (vocab=12, dim=4). */
const TEACH_EMB_VOCAB = 12;
const TEACH_EMB_DIM = 4;
const TEACH_EMB: number[][] = (() => {
  let s = 42 >>> 0;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
  return Array.from({ length: TEACH_EMB_VOCAB }, () =>
    Array.from({ length: TEACH_EMB_DIM }, () => Number((rand() * 2 - 1).toFixed(2))),
  );
})();

function parseIds(raw: string, vocab: number): { ids: number[]; error?: string } {
  const parts = raw
    .split(/[,，\s]+/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length === 0) return { ids: [], error: 'empty' };
  const ids: number[] = [];
  for (const p of parts) {
    if (!/^\d+$/.test(p)) return { ids: [], error: p };
    const n = Number(p);
    if (n < 0 || n >= vocab) return { ids: [], error: String(n) };
    ids.push(n);
  }
  return { ids };
}

export function mountEmbeddingPlayground(host: HTMLElement, _locale: PlaygroundLocale): void {
  host.hidden = false;
  const inputRef = createRef<HTMLInputElement>();
  const tableRef = createRef<HTMLTableElement>();
  const shapeRef = createRef<HTMLPreElement>();
  const outRef = createRef<HTMLPreElement>();

  const paint = () => {
    const raw = inputRef.current?.value ?? '';
    const parsed = parseIds(raw, TEACH_EMB_VOCAB);
    const active = new Set(parsed.ids);

    const headerRow = View('tr')
      .children(
        View('th').text('id'),
        ...Array.from({ length: TEACH_EMB_DIM }, (_, d) => View('th').text(`d${d}`)),
      )
      .build();

    const bodyRows = TEACH_EMB.map((row, i) =>
      View('tr')
        .class(active.has(i) ? 'pg-emb-hit' : '')
        .data('row', String(i))
        .children(
          View('th').text(String(i)),
          ...row.map((v) => View('td').text(v.toFixed(2))),
        )
        .build(),
    );

    tableRef.current?.replaceChildren(headerRow, ...bodyRows);

    const shapeEl = shapeRef.current;
    const outEl = outRef.current;
    if (!shapeEl || !outEl) return;

    if (parsed.error === 'empty') {
      shapeEl.textContent = t('pg.emb.empty');
      outEl.textContent = '';
      return;
    }
    if (parsed.error) {
      shapeEl.textContent = t('pg.emb.badId', { id: parsed.error, max: TEACH_EMB_VOCAB - 1 });
      outEl.textContent = '';
      return;
    }

    const ids = parsed.ids;
    shapeEl.textContent = t('pg.emb.summary', {
      ids: ids.join(', '),
      count: ids.length,
      dim: TEACH_EMB_DIM,
    });
    outEl.textContent = ids
      .map((id, idx) =>
        t('pg.emb.rowOut', {
          id,
          index: idx + 1,
          row: TEACH_EMB[id]!.map((v) => v.toFixed(2)).join(', '),
        }),
      )
      .join('\n');

    const first = ids[0];
    if (first != null && tableRef.current) {
      const row = tableRef.current.querySelector(`tr[data-row="${first}"]`) as HTMLElement | null;
      row?.classList.remove('pg-emb-write');
      void row?.offsetWidth;
      row?.classList.add('pg-emb-write');
      row?.setAttribute('title', t('pg.emb.trainPulse'));
    }
  };

  const card = View('r-card')
    .attrs({ heading: t('pg.heading'), description: 'embedding' })
    .children(
      View('p').class('demo-hint').text(t('pg.emb.hint')),
      InputBuilder()
        .class('pg-input pg-input-inline')
        .id('pg-emb-in')
        .attrs({ type: 'text', spellcheck: 'false', value: t('pg.emb.inputPh') })
        .ref(inputRef)
        .on('keydown', (e) => {
          if ((e as KeyboardEvent).key === 'Enter') paint();
        }),
      Div()
        .class('pg-actions')
        .children(
          View('r-button')
            .attr('type', 'primary')
            .id('pg-emb-run')
            .text(t('pg.emb.lookup'))
            .on('click', paint),
        ),
      View('p').class('pg-note').text(t('pg.emb.note')),
      Div()
        .class('pg-block')
        .children(
          View('strong').text(t('pg.emb.table')),
          Div()
            .class('pg-emb-wrap')
            .children(View('table').class('pg-emb-table').id('pg-emb-table').ref(tableRef)),
        ),
      Div()
        .class('pg-block')
        .children(
          View('strong').text(t('pg.emb.shape')),
          View('pre').class('demo-out').id('pg-emb-shape').ref(shapeRef),
        ),
      Div()
        .class('pg-block')
        .children(
          View('strong').text(t('pg.emb.gathered')),
          View('pre').class('demo-out').id('pg-emb-out').ref(outRef),
        ),
    )
    .build();

  host.replaceChildren(card);
  paint();
}

/** Tiny embed + linear next-token toy with SGD. */
function runTinyPretrain(lr: number, steps: number, seed: number): number[] {
  const V = 32;
  const D = 8;
  const T = 8;
  let s = seed >>> 0;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
  const randn = () => (rand() + rand() + rand() + rand() - 2) * 0.5;

  const emb = Array.from({ length: V * D }, () => randn() * 0.1);
  const w = Array.from({ length: D * V }, () => randn() * 0.1);
  const ids = Array.from({ length: T + 1 }, () => Math.floor(rand() * V));

  const losses: number[] = [];
  for (let step = 0; step < steps; step += 1) {
    let loss = 0;
    const gEmb = new Float64Array(V * D);
    const gW = new Float64Array(D * V);

    for (let t = 0; t < T; t += 1) {
      const xId = ids[t]!;
      const yId = ids[t + 1]!;
      const h = emb.slice(xId * D, xId * D + D);
      const logits = new Float64Array(V);
      for (let v = 0; v < V; v += 1) {
        let sum = 0;
        for (let d = 0; d < D; d += 1) sum += h[d]! * w[d * V + v]!;
        logits[v] = sum;
      }
      let max = -Infinity;
      for (let v = 0; v < V; v += 1) max = Math.max(max, logits[v]!);
      let Z = 0;
      const prob = new Float64Array(V);
      for (let v = 0; v < V; v += 1) {
        prob[v] = Math.exp(logits[v]! - max);
        Z += prob[v]!;
      }
      for (let v = 0; v < V; v += 1) prob[v]! /= Z;
      loss += -Math.log(Math.max(prob[yId]!, 1e-12));

      for (let v = 0; v < V; v += 1) {
        const dLogit = prob[v]! - (v === yId ? 1 : 0);
        for (let d = 0; d < D; d += 1) {
          gW[d * V + v]! += h[d]! * dLogit;
          gEmb[xId * D + d]! += w[d * V + v]! * dLogit;
        }
      }
    }
    loss /= T;
    losses.push(loss);
    for (let i = 0; i < emb.length; i += 1) emb[i]! -= (lr * gEmb[i]!) / T;
    for (let i = 0; i < w.length; i += 1) w[i]! -= (lr * gW[i]!) / T;
  }
  return losses;
}

function buildSparkline(values: number[]): HTMLElement | null {
  if (values.length === 0) return null;
  const w = 280;
  const h = 64;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1e-6);
  const pts = values
    .map((v, i) => {
      const x = (i / Math.max(values.length - 1, 1)) * (w - 8) + 4;
      const y = h - 4 - ((v - min) / span) * (h - 8);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return View('svg')
    .class('pg-spark')
    .attrs({ viewBox: `0 0 ${w} ${h}`, width: '100%', height: String(h), role: 'img' })
    .children(
      View('polyline').class('pg-spark-line').attrs({
        fill: 'none',
        stroke: 'var(--arche-score)',
        'stroke-width': '2',
        points: pts,
      }),
    )
    .build();
}

const SHIFT_DEMO = ['the', 'cat', 'sat', 'on', 'mat'];

export function mountPretrainPlayground(host: HTMLElement, _locale: PlaygroundLocale): void {
  host.hidden = false;
  const lrRef = createRef<HTMLInputElement>();
  const stepsRef = createRef<HTMLInputElement>();
  const lrValRef = createRef<HTMLSpanElement>();
  const stepsValRef = createRef<HTMLSpanElement>();
  const sparkRef = createRef<HTMLDivElement>();
  const outRef = createRef<HTMLPreElement>();

  const run = () => {
    const lr = Number(lrRef.current?.value ?? 0.2);
    const steps = Number(stepsRef.current?.value ?? 30);
    const losses = runTinyPretrain(lr, steps, 42);
    const spark = sparkRef.current;
    if (spark) {
      const svg = buildSparkline(losses);
      if (svg) spark.replaceChildren(svg);
      else spark.replaceChildren();
      spark.classList.remove('pg-spark-anim');
      void spark.offsetWidth;
      spark.classList.add('pg-spark-anim');
    }
    if (outRef.current) {
      outRef.current.textContent = t('pg.pre.summary', {
        steps,
        lr: lr.toFixed(2),
        first: losses[0]!.toFixed(4),
        mid: losses[Math.floor(losses.length / 2)]!.toFixed(4),
        last: losses[losses.length - 1]!.toFixed(4),
      });
    }
  };

  const card = View('r-card')
    .attrs({ heading: t('pg.heading'), description: 'pretrain' })
    .children(
      View('p').class('demo-hint').text(t('pg.pre.hint')),
      Div()
        .class('pg-block')
        .children(
          View('strong').text(t('pg.pre.shiftTitle')),
          Div()
            .class('pg-shift')
            .id('pg-shift')
            .children(
              SHIFT_DEMO.slice(0, -1).map((tok, i) =>
                Span()
                  .class('pg-shift-pair')
                  .children(
                    View('code').text(tok),
                    Span().ariaHidden(true).text('→'),
                    View('code').class('pg-shift-target').text(SHIFT_DEMO[i + 1]!),
                  ),
              ),
            ),
        ),
      Div()
        .class('pg-controls')
        .children(
          Label()
            .class('pg-label')
            .children(
              t('pg.pre.lr'),
              InputBuilder()
                .id('pg-lr')
                .attrs({ type: 'range', min: '0.01', max: '1', step: '0.01', value: '0.2' })
                .ref(lrRef)
                .on('input', () => {
                  if (lrValRef.current && lrRef.current) {
                    lrValRef.current.textContent = Number(lrRef.current.value).toFixed(2);
                  }
                }),
              Span().id('pg-lr-val').text('0.20').ref(lrValRef),
            ),
          Label()
            .class('pg-label')
            .children(
              t('pg.pre.steps'),
              InputBuilder()
                .id('pg-steps')
                .attrs({ type: 'range', min: '5', max: '80', step: '1', value: '30' })
                .ref(stepsRef)
                .on('input', () => {
                  if (stepsValRef.current && stepsRef.current) {
                    stepsValRef.current.textContent = stepsRef.current.value;
                  }
                }),
              Span().id('pg-steps-val').text('30').ref(stepsValRef),
            ),
        ),
      Div()
        .class('pg-actions')
        .children(
          View('r-button')
            .attr('type', 'primary')
            .id('pg-train-run')
            .text(t('pg.pre.train'))
            .on('click', run),
        ),
      View('p').class('pg-note').text(t('pg.pre.note')),
      Div()
        .class('pg-block')
        .children(
          View('strong').text(t('pg.pre.lossTitle')),
          Div().id('pg-spark').ref(sparkRef),
        ),
      View('pre').class('demo-out').id('pg-train-out').aria('live', 'polite').ref(outRef),
    )
    .build();

  host.replaceChildren(card);
  run();
}
