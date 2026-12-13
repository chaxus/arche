/// <reference types="vite/client" />

declare module 'ranui';
declare module 'ranui/theme' {
  export function initTheme(): void;
}
declare module 'virtual:arche-compiled-en' {
  import type { CompiledChapter } from './ssg/compile';
  const compiled: Record<string, CompiledChapter>;
  export default compiled;
}
declare module 'virtual:arche-compiled-cn' {
  import type { CompiledChapter } from './ssg/compile';
  const compiled: Record<string, CompiledChapter>;
  export default compiled;
}
declare module 'virtual:arche-manifest-en' {
  import type { ChapterMeta } from './content/types';
  const manifest: ChapterMeta[];
  export default manifest;
}
declare module 'virtual:arche-manifest-cn' {
  import type { ChapterMeta } from './content/types';
  const manifest: ChapterMeta[];
  export default manifest;
}
declare module 'virtual:arche-sources' {
  const sources: Record<string, string[]>;
  export default sources;
}
