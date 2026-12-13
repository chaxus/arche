export type ChapterDemo =
  | 'chat'
  | 'batch'
  | 'train'
  | 'rope'
  | 'gqa'
  | 'kv'
  | 'tokenizer'
  | 'embedding'
  | 'pretrain'
  | 'txt-toc';

export type PartId = 'start' | 'trunk' | 'infer' | 'train' | 'frontier';

export type ChapterMeta = {
  id: string;
  ep: string;
  title: string;
  summary: string;
  /** Companion chapter script path relative to repo root; empty for site-only lessons. */
  script: string;
  partId: PartId;
  estimatedMinutes: number;
  latex?: string;
  demo?: ChapterDemo;
};

export type Chapter = ChapterMeta & {
  markdown: string;
};

/** Reading order: tables + next-token train + dense trunk → align → serve → frontier. */
export const PART_ORDER: PartId[] = ['start', 'trunk', 'train', 'infer', 'frontier'];

/** Stable sort: PART_ORDER first, then original list order within a part. */
export function chaptersInPartOrder<T extends { partId: PartId }>(chapters: T[]): T[] {
  return chapters
    .map((chapter, index) => ({ chapter, index }))
    .sort((a, b) => {
      const partDelta =
        PART_ORDER.indexOf(a.chapter.partId) - PART_ORDER.indexOf(b.chapter.partId);
      return partDelta !== 0 ? partDelta : a.index - b.index;
    })
    .map(({ chapter }) => chapter);
}
