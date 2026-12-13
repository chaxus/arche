/** Inline chapter source: real repo files + optional line callouts. */

import {
  ButtonBuilder,
  Div,
  Li,
  Span,
  View,
  computed,
  createEffect,
  createRef,
  createRoot,
  signal,
} from 'ranui/builder';

let highlightedCache: Record<string, string[]> | null = null;
const [highlightedSignal, setHighlightedSignal] = signal<Record<string, string[]> | null>(null);
let loadingSources = false;

function ensureHighlightedSources(): void {
  if (highlightedCache || loadingSources) return;
  loadingSources = true;
  void import('virtual:arche-sources')
    .then((mod) => {
      highlightedCache = mod.default;
      setHighlightedSignal(mod.default);
    })
    .catch(() => {
      loadingSources = false;
    });
}

export type SourceCallout = { line: number; en: string; cn: string };

export type ChapterSource = {
  /** Path relative to repo root, e.g. arche/norms.py */
  library?: string;
  /** Highlighted teaching lines inside the library file */
  callouts?: SourceCallout[];
};

/** Map chapter id → library file readers should see first. */
export const CHAPTER_SOURCES: Record<string, ChapterSource> = {
  overview: {
    library: 'arche/config.py',
    callouts: [
      { line: 12, en: 'All sizes live in one frozen config.', cn: '尺寸都收在一个不可变配置里。' },
      { line: 37, en: 'llama32_1b() is the teaching target.', cn: '教学目标尺寸是 llama32_1b()。' },
    ],
  },
  tokenizer: {
    library: 'arche/tokenizer.py',
    callouts: [
      { line: 7, en: 'Official Llama 3.2 tokenizer id.', cn: '官方 Llama 3.2 tokenizer。' },
      { line: 17, en: 'Thin HF wrapper — we do not reinvent BPE.', cn: '薄封装；不重写 BPE。' },
    ],
  },
  embedding: {
    library: 'arche/embedding.py',
    callouts: [
      { line: 18, en: 'One row per token id.', cn: '每个 token id 对应一行向量。' },
      { line: 26, en: 'Lookup only — RoPE adds position later.', cn: '只做查表；位置由 RoPE 稍后加。' },
    ],
  },
  rmsnorm: {
    library: 'arche/norms.py',
    callouts: [
      { line: 14, en: 'Learnable scale γ; no bias.', cn: '可学习缩放 γ；无 bias。' },
      { line: 21, en: 'RMS over the last dim — no mean subtract.', cn: '最后一维做 RMS，不减均值。' },
      { line: 22, en: 'rsqrt(variance + eps) is the core scale.', cn: '核心就是 rsqrt(variance + eps)。' },
    ],
  },
  rope: {
    library: 'arche/rope.py',
    callouts: [
      { line: 77, en: 'rotate_half: pair dimensions and swap/negate.', cn: 'rotate_half：成对维度交换并取负。' },
      {
        line: 93,
        en: 'Apply: x·cos + rotate_half(x)·sin.',
        cn: '应用：x·cos + rotate_half(x)·sin。',
      },
    ],
  },
  gqa: {
    library: 'arche/attention.py',
    callouts: [
      { line: 40, en: 'More Q heads than KV heads (GQA).', cn: 'Q 头多于 KV 头（GQA）。' },
      { line: 85, en: 'repeat_interleave expands KV for each Q group.', cn: '把 KV 扩到与 Q 头对齐。' },
      { line: 90, en: 'Causal SDPA for the prefill pass.', cn: '预填充用因果注意力。' },
    ],
  },
  swiglu: {
    library: 'arche/mlp.py',
    callouts: [
      { line: 15, en: 'Three bias-free linears: gate / up / down.', cn: '三个无 bias 线性层。' },
      { line: 20, en: 'SwiGLU: silu(gate) * up, then down.', cn: 'SwiGLU：silu(gate)*up，再 down。' },
    ],
  },
  block: {
    library: 'arche/block.py',
    callouts: [
      { line: 41, en: 'Pre-norm before attention.', cn: '注意力前先 RMSNorm。' },
      { line: 42, en: 'Residual add after attention.', cn: '注意力后残差相加。' },
      { line: 43, en: 'Same pattern for the MLP branch.', cn: 'MLP 分支同一套路。' },
    ],
  },
  stack: {
    library: 'arche/model.py',
    callouts: [
      { line: 20, en: 'Embed tokens once at the bottom.', cn: '底部做一次 token 嵌入。' },
      { line: 24, en: 'Optional tie: LM head shares embed weight.', cn: '可选：LM head 与 embed 共享权重。' },
      { line: 46, en: 'Stack every TransformerBlock with its cache.', cn: '逐层跑 block，并带上各自 cache。' },
    ],
  },
  weights: { library: 'arche/load_weights.py' },
  generate: {
    library: 'arche/generate.py',
    callouts: [
      { line: 18, en: 'temperature ≤ 0 → greedy argmax.', cn: 'temperature ≤ 0 走贪心。' },
      { line: 30, en: 'generate() is the decode loop entry.', cn: 'generate() 是解码入口。' },
    ],
  },
  'kv-cache': {
    library: 'arche/cache.py',
    callouts: [
      { line: 14, en: 'K/V stored along the sequence axis.', cn: '沿序列维缓存 K/V。' },
      { line: 21, en: 'Decode appends one step — no prefix recompute.', cn: '解码追加一步，不重算前缀。' },
    ],
  },
  'rope-scaling': {
    library: 'arche/rope.py',
    callouts: [
      { line: 10, en: 'Llama-3 wavelength smoothing for long context.', cn: '长上下文用 Llama-3 波长平滑。' },
      { line: 33, en: 'Low-frequency bands get scaled down.', cn: '低频带缩小频率。' },
    ],
  },
  moe: { library: 'arche/moe.py' },
  mla: { library: 'arche/mla.py' },
  'device-quant-chat': { library: 'arche/chat.py' },
  'continuous-batching': { library: 'arche/batching.py' },
  pretrain: { library: 'arche/train/pretrain.py' },
  'pretrain-data': { library: 'arche/train/pretrain.py' },
  'pretrain-optim': { library: 'arche/train/pretrain.py' },
  'pretrain-scale': { library: 'arche/train/pretrain.py' },
  'sft-dpo': { library: 'arche/train/sft.py' },
  'frontier-ckpt': { library: 'arche/checkpoint.py' },
  'hf-align': { library: 'arche/align_hf.py' },
  'sharded-frontier': { library: 'arche/shards.py' },
  'paged-cuda-graph': { library: 'arche/paged_kv.py' },
};

// Eager raw imports from the monorepo (vite root = web/).
const RAW_CHAPTERS = import.meta.glob('../../../chapters/**/*.py', {
  query: '?raw',
  import: 'default',
  eager: true,
}) as Record<string, string>;

const RAW_ARCHE = import.meta.glob('../../../arche/**/*.py', {
  query: '?raw',
  import: 'default',
  eager: true,
}) as Record<string, string>;

function resolveRaw(repoPath: string): string | null {
  const needle = repoPath.replace(/\\/g, '/');
  const pools = needle.startsWith('chapters/') ? RAW_CHAPTERS : RAW_ARCHE;
  for (const [key, text] of Object.entries(pools)) {
    const normalized = key.replace(/\\/g, '/');
    if (normalized.endsWith(`/${needle}`) || normalized.endsWith(needle)) {
      return text;
    }
  }
  return null;
}

export type SourceLabels = {
  heading: string;
  libraryTab: string;
  labTab: string;
  empty: string;
  github: string;
  copy: string;
  copied: string;
};

export type MountedSource = {
  calloutLines: number[];
  setActiveCallout: (line: number | null) => void;
  dispose: () => void;
};

export function mountSource(
  host: HTMLElement,
  chapterId: string,
  labScript: string,
  localeId: string,
  labels: SourceLabels,
): MountedSource | null {
  const meta = CHAPTER_SOURCES[chapterId];
  const libraryPath = meta?.library;
  const labPath = labScript || '';
  const libraryText = libraryPath ? resolveRaw(libraryPath) : null;
  const labText = labPath ? resolveRaw(labPath) : null;

  if (!libraryText && !labText) {
    host.hidden = true;
    host.replaceChildren();
    return null;
  }

  host.hidden = false;
  const defaultTab: 'library' | 'lab' = libraryText ? 'library' : 'lab';
  const callouts = meta?.callouts ?? [];

  let disposeRoot = () => {};
  const bodyRef = createRef<HTMLDivElement>();

  createRoot((dispose) => {
    disposeRoot = dispose;
    const [activeTab, setActiveTab] = signal<'library' | 'lab'>(defaultTab);
    const [copied, setCopied] = signal(false);

    const activePath = computed(() => (activeTab() === 'library' ? libraryPath ?? '' : labPath));
    const activeText = computed(() =>
      activeTab() === 'library' ? (libraryText ?? '') : (labText ?? ''),
    );

    const copyCode = async () => {
      try {
        await navigator.clipboard.writeText(activeText());
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1400);
      } catch {
        setCopied(false);
      }
    };

    const tabButton = (tab: 'library' | 'lab', label: string) =>
      ButtonBuilder()
        .attr('type', 'button')
        .role('tab')
        .aria('selected', () => String(activeTab() === tab))
        .class(() => (activeTab() === tab ? 'src-tab is-active' : 'src-tab'))
        .text(label)
        .on('click', () => {
          setCopied(false);
          setActiveTab(tab);
        });

    const card = View('r-card')
      .attr('heading', labels.heading)
      .children(
        Div()
          .class('src-chrome')
          .children(
            Div()
              .class('src-chrome-bar')
              .children(
                Div()
                  .class('src-tabs')
                  .role('tablist')
                  .children(
                    libraryText ? tabButton('library', labels.libraryTab) : null,
                    labText ? tabButton('lab', labels.labTab) : null,
                  ),
                Span().class('src-chrome-path').text(activePath),
                ButtonBuilder()
                  .attr('type', 'button')
                  .class('src-copy')
                  .text(() => (copied() ? labels.copied : labels.copy))
                  .on('click', () => void copyCode()),
              ),
            Div().class('src-body').ref(bodyRef),
          ),
        View('p')
          .class('src-github')
          .children(
            View('a')
              .attr('href', () => `https://github.com/chaxus/arche/blob/main/${activePath()}`)
              .attrs({ target: '_blank', rel: 'noopener noreferrer' })
              .text(labels.github),
          ),
      )
      .build();

    host.replaceChildren(card);

    ensureHighlightedSources();

    createEffect(() => {
      const container = bodyRef.current;
      if (!container) return;
      const path = activePath();
      const text = activeText();
      const showCallouts = activeTab() === 'library' ? callouts : [];
      const hl = highlightedSignal()?.[path] ?? null;
      container.replaceChildren(
        ...buildCodeView(text, hl, showCallouts, localeId, setActiveCallout),
      );
    });
  });

  function setActiveCallout(line: number | null) {
    const body = bodyRef.current;
    if (!body) return;
    body.querySelectorAll('.wt-line.is-callout').forEach((node) => {
      const el = node as HTMLElement;
      const n = Number(el.dataset.line);
      el.classList.toggle('is-active', line != null && n === line);
    });
    if (line == null) return;
    const target = body.querySelector(`.wt-line[data-line="${line}"]`) as HTMLElement | null;
    if (!target) return;
    const code = body.querySelector('.wt-code') as HTMLElement | null;
    if (!code) return;
    const codeRect = code.getBoundingClientRect();
    const lineRect = target.getBoundingClientRect();
    const fullyVisible =
      lineRect.top >= codeRect.top + 4 && lineRect.bottom <= codeRect.bottom - 4;
    if (!fullyVisible) {
      // Scroll ONLY the inner .wt-code container — never call scrollIntoView(),
      // which also scrolls ancestor containers (including window) and hijacks page reading.
      const nextTop =
        code.scrollTop +
        (lineRect.top - codeRect.top) -
        Math.max((code.clientHeight - lineRect.height) / 2, 0);
      code.scrollTo({
        top: Math.max(0, nextTop),
        behavior: 'smooth',
      });
    }
  }

  return {
    calloutLines: callouts.map((c) => c.line),
    setActiveCallout,
    dispose: disposeRoot,
  };
}

function buildCodeView(
  text: string,
  highlighted: string[] | null,
  callouts: SourceCallout[],
  localeId: string,
  onJump: (line: number) => void,
): HTMLElement[] {
  const lines = text.replace(/\n$/, '').split('\n');
  const calloutSet = new Set(callouts.map((c) => c.line));

  const codeEl = Div()
    .class('wt-code')
    .role('region')
    .children(
      lines.map((line, idx) => {
        const n = idx + 1;
        const htmlLine = highlighted?.[idx];
        const codeNode =
          htmlLine != null ? View('code').unsafeHtml(htmlLine || ' ') : View('code').text(line || ' ');
        return Div()
          .class(calloutSet.has(n) ? 'wt-line is-callout' : 'wt-line')
          .data('line', String(n))
          .children(Span().class('wt-n').text(String(n)), codeNode);
      }),
    )
    .build();

  if (callouts.length === 0) return [codeEl];

  const notesEl = View('ol')
    .class('wt-notes')
    .children(
      callouts.map((c) =>
        Li()
          .class('wt-note-item')
          .children(
            ButtonBuilder()
              .attr('type', 'button')
              .class('wt-note-btn')
              .children(View('strong').text(`L${c.line}`), ` — ${localeId === 'cn' ? c.cn : c.en}`)
              .on('click', () => onJump(c.line)),
          ),
      ),
    )
    .build();

  return [codeEl, notesEl];
}
