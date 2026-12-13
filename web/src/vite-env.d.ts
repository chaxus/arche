/// <reference types="vite/client" />

declare module 'ranui';
declare module 'ranui/theme' {
  export function initTheme(): void;
}
declare module 'virtual:arche-compiled' {
  import type { CompiledMap } from './ssg/compile';
  const compiled: CompiledMap;
  export default compiled;
}
declare module 'virtual:arche-sources' {
  const sources: Record<string, string[]>;
  export default sources;
}
