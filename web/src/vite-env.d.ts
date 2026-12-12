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
