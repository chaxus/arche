import { createI18n, type I18nCore, type TranslateParams } from 'ranui/i18n';
import type { PartId } from '../content/types';
import type { LocaleDef } from '../i18n/locales';
import en from './en.json';
import zhCN from './zh-CN.json';

export type Messages = typeof en;
export type MessageKey = keyof Messages & string;

const PART_KEYS: Record<PartId, MessageKey> = {
  start: 'part.start',
  trunk: 'part.trunk',
  train: 'part.train',
  infer: 'part.infer',
  frontier: 'part.frontier',
};

let instance: I18nCore<Messages> | null = null;

export function initI18n(locale: LocaleDef): I18nCore<Messages> {
  instance = createI18n<Messages>({
    locale: locale.lang,
    fallbackLocale: 'en',
    messages: {
      en,
      'zh-CN': zhCN,
    },
  });
  return instance;
}

export function t(key: MessageKey, params?: TranslateParams): string {
  if (!instance) {
    instance = createI18n<Messages>({
      locale: 'en',
      fallbackLocale: 'en',
      messages: { en, 'zh-CN': zhCN },
    });
  }
  return instance.t(key, params);
}

export function partLabel(partId: PartId): string {
  return t(PART_KEYS[partId]);
}
