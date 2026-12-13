/** In-browser teaching playgrounds (not full PyTorch / Llama weights). */

import { ButtonBuilder, Div, InputBuilder, Label, Span, View, createRef } from 'ranui/builder';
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

// ---------------------------------------------------------------------------
// 4) Chapter 19b — Live TXT Heading Segmentation Playground
// ---------------------------------------------------------------------------

const TXT_TOC_PRESETS = {
  cn: [
    {
      label: '无编号 + 诗歌/对话',
      text: `出发前\n\n行李箱早早立在门厅里，清单上的每一项都被红笔划掉。窗外的天色刚刚泛白，整条街道还处在半睡半醒的安静之中。\n“带伞了吗？”\n“带了。”\n\n海边小镇\n\n长途汽车绕过最后一道山弯，深蓝色的海面突然铺满整面挡风玻璃。\n白日依山尽\n黄河入海流\n欲穷千里目\n更上一层楼\n小店墙上挂着一幅泛黄的书法，老板娘正端着两碗热腾腾的阳春面走过来。\n\nTHE RETURN\n\nWeeks later, the train pulled back into the same quiet station where the journey had first begun.`,
    },
    {
      label: '武侠 + 信件落款',
      text: `第一回 古道腾驹惊白发 危峦击剑识青翎\n\n清乾隆十八年六月，陕西扶风延绥镇总兵官衙门里收到一封急信，拆开只见末尾落款写着：\n\n愚陆高止白\n\n第二回 金风野店书生笛 铁胆荒庄侠士心\n\n秋风渐起，野店外马蹄声急，一名青衫书生横笛而立。\n\n第三回 避祸英雄悲失路 寻仇好汉误交兵\n\n夜色如墨，山道上传来一阵急促的脚步声。`,
    },
    {
      label: '英文短篇',
      text: `\n\nTHE STAR\n\nIt was on the first day of the New Year that the announcement was made, almost simultaneously from three observatories.\n"Are you sure?"\n"Completely."\n\nA NEW DAWN\n\nBy the end of the month, crowds gathered on every rooftop to watch the sky turn copper before sunrise.`,
    },
  ],
  en: [
    {
      label: 'Rule-less + Poem',
      text: `PROLOGUE\n\nThe suitcase stood by the door since dawn, every item crossed off in red ink.\n"Did you pack an umbrella?"\n"Yes."\n\nTHE COASTAL TOWN\n\nAs the coach rounded the final bend, a sheet of deep blue ocean filled the windshield.\nRoses are red\nViolets are blue\nThe harbor is quiet\nThe tide is due\nA faded calligraphy scroll hung behind the counter.\n\nTHE RETURN\n\nWeeks later, the train pulled back into the same quiet station.`,
    },
    {
      label: 'Numbered + Sign-off',
      text: `Chapter 1 The Northern Road\n\nIn the autumn of that year, an urgent letter arrived at the garrison signed simply:\n\nYours faithfully, J. Reed\n\nChapter 2 The Iron Inn\n\nWind swept across the courtyard as two riders dismounted.\n\nChapter 3 Midnight Crossing\n\nRain hammered against the wooden bridge until dawn.`,
    },
    {
      label: 'Uppercase Short Story',
      text: `\n\nTHE STAR\n\nIt was on the first day of the New Year that the announcement was made, almost simultaneously from three observatories.\n"Are you sure?"\n"Completely."\n\nA NEW DAWN\n\nBy the end of the month, crowds gathered on every rooftop to watch the sky turn copper.`,
    },
  ],
} as const;

const BODY_PUNCT_RE = /[。！？；，、”’"'.,;:!?…—)]$/;
const NUM_HEADING_RE =
  /^(第[零一二三四五六七八九十百千万两\d]+[章节回卷部集篇]|卷[零一二三四五六七八九十\d上下中]|序[一二三\d]*$|chapter\s+[\divxlc]+\b|part\s+[\divxlc]+\b|prologue$|epilogue$)/i;

function segmentTxtLive(text: string, smoothing: boolean) {
  const lines = text.split('\n');
  const spans: { idx: number; text: string; start: number; end: number }[] = [];
  let pos = 0;
  for (let i = 0; i < lines.length; i += 1) {
    const raw = lines[i]!;
    const hasNl = i < lines.length - 1;
    const end = pos + raw.length + (hasNl ? 1 : 0);
    spans.push({ idx: i, text: raw.replace(/\r$/, ''), start: pos, end });
    pos = end;
  }

  const lens = spans.map((s) => s.text.trim().length);
  const scored: { idx: number; score: number; style: 'numbered' | 'caps' | 'unnumbered' }[] = [];

  for (let i = 0; i < spans.length; i += 1) {
    const s = spans[i]!.text.trim();
    const L = s.length;
    if (L === 0 || L > 45) continue;
    if (BODY_PUNCT_RE.test(s) || /^[“"「『']/.test(s)) continue;

    const prevBlank = i === 0 || lens[i - 1] === 0;
    const nextBlank = i === spans.length - 1 || lens[i + 1] === 0;
    // Detect consecutive short non-empty lines (e.g. a 4-line poem)
    let shortRun = 1;
    for (let k = i - 1; k >= 0 && lens[k]! > 0 && lens[k]! <= 16; k -= 1) shortRun += 1;
    for (let k = i + 1; k < spans.length && lens[k]! > 0 && lens[k]! <= 16; k += 1) shortRun += 1;
    if (shortRun >= 3 && !NUM_HEADING_RE.test(s)) continue;

    const isNum = NUM_HEADING_RE.test(s);
    const asciiLetters = s.replace(/[^A-Za-z]/g, '');
    const isCaps = asciiLetters.length >= 3 && asciiLetters === asciiLetters.toUpperCase();

    let score = 0.35;
    if (isNum) score += 0.55;
    if (isCaps) score += 0.4;
    if (prevBlank) score += 0.2;
    if (nextBlank) score += 0.2;
    if (L <= 20) score += 0.1;

    if (score >= 0.7) {
      scored.push({
        idx: i,
        score: Math.min(0.99, score),
        style: isNum ? 'numbered' : isCaps ? 'caps' : 'unnumbered',
      });
    }
  }

  let kept = scored;
  if (smoothing && scored.length >= 3) {
    const numCount = scored.filter((h) => h.style === 'numbered').length;
    if (numCount >= 2 && numCount / scored.length >= 0.6) {
      kept = scored.filter((h) => h.style === 'numbered');
    }
  }

  const articles: {
    index: number;
    title: string;
    startIndex: number;
    contentStart: number;
    endIndex: number;
    charCount: number;
  }[] = [];

  if (kept.length > 0 && spans[kept[0]!.idx]!.start > 0 && text.slice(0, spans[kept[0]!.idx]!.start).trim()) {
    const end0 = spans[kept[0]!.idx]!.start;
    articles.push({
      index: 0,
      title: 'Preamble',
      startIndex: 0,
      contentStart: 0,
      endIndex: end0,
      charCount: end0,
    });
  }

  for (let k = 0; k < kept.length; k += 1) {
    const sp = spans[kept[k]!.idx]!;
    const endIndex = k + 1 < kept.length ? spans[kept[k + 1]!.idx]!.start : text.length;
    articles.push({
      index: articles.length,
      title: sp.text.trim(),
      startIndex: sp.start,
      contentStart: sp.end,
      endIndex,
      charCount: Math.max(0, endIndex - sp.end),
    });
  }

  return {
    totalChars: text.length,
    articleCount: articles.length,
    bookSmoothing: smoothing,
    articles,
  };
}

export function mountTxtTocPlayground(host: HTMLElement, locale: PlaygroundLocale): void {
  host.hidden = false;
  const isCn = locale === 'cn';
  const presets = TXT_TOC_PRESETS[locale];
  const taRef = createRef<HTMLTextAreaElement>();
  const smoothRef = createRef<HTMLInputElement>();
  const outRef = createRef<HTMLPreElement>();

  const run = () => {
    const text = taRef.current?.value ?? '';
    const smooth = Boolean(smoothRef.current?.checked);
    const res = segmentTxtLive(text, smooth);
    if (outRef.current) {
      outRef.current.textContent = JSON.stringify(res, null, 2);
    }
  };

  const card = View('r-card')
    .attrs({
      heading: isCn ? '实时 TXT 切分实验台' : 'Live TXT Segmentation Playground',
      description: 'txt-toc',
    })
    .children(
      View('p')
        .class('demo-hint')
        .text(
          isCn
            ? '粘贴任意杂乱 TXT 或切换示例，观察诗歌/短对话过滤、整书风格平滑与精确 startIndex/endIndex JSON 输出。'
            : 'Paste any messy TXT or pick a preset to inspect poem/dialogue filtering, book-level smoothing, and contiguous startIndex/endIndex JSON.',
        ),
      Div()
        .class('pg-presets')
        .children(
          presets.map((p) =>
            ButtonBuilder()
              .attr('type', 'button')
              .class('pg-chip')
              .text(p.label)
              .on('click', () => {
                if (taRef.current) taRef.current.value = p.text;
                run();
              }),
          ),
        ),
      View('textarea')
        .class('pg-input')
        .attrs({
          rows: '7',
          spellcheck: 'false',
          style: 'width:100%;font-family:ui-monospace,monospace;font-size:12.5px;line-height:1.45;resize:vertical',
        })
        .ref(taRef)
        .text(presets[0]!.text)
        .on('input', run),
      Div()
        .class('pg-controls')
        .children(
          Label()
            .class('pg-label')
            .attrs({ style: 'display:inline-flex;align-items:center;gap:6px;cursor:pointer' })
            .children(
              InputBuilder()
                .attrs({ type: 'checkbox', checked: '' })
                .ref(smoothRef)
                .on('change', run),
              Span().text(isCn ? '开启整书风格一致性平滑（试切「武侠 + 信件落款」对比）' : 'Book-level style smoothing (try "Numbered + Sign-off")'),
            ),
        ),
      View('pre')
        .class('demo-out')
        .attrs({ style: 'max-height:260px;overflow:auto' })
        .ref(outRef),
    )
    .build();

  host.replaceChildren(card);
  run();
}
