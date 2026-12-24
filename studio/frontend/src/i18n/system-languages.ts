// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Stored while a desktop spell check language is picked: WebView2's `--lang` also replaces
 * `navigator.languages` and Intl's default locale, so Auto settings read the OS languages saved here. */
export const SYSTEM_LANGUAGES_STORAGE_KEY = "unsloth_system_languages";

export function savedSystemLanguages(): string[] | null {
  try {
    const value: unknown = JSON.parse(
      globalThis.localStorage?.getItem(SYSTEM_LANGUAGES_STORAGE_KEY) ?? "null",
    );
    return Array.isArray(value) &&
      value.length > 0 &&
      value.every((tag) => typeof tag === "string")
      ? value
      : null;
  } catch {
    return null;
  }
}

export function setSystemLanguages(tags: readonly string[] | null): void {
  try {
    if (tags?.length) {
      globalThis.localStorage?.setItem(
        SYSTEM_LANGUAGES_STORAGE_KEY,
        JSON.stringify(tags),
      );
    } else {
      globalThis.localStorage?.removeItem(SYSTEM_LANGUAGES_STORAGE_KEY);
    }
  } catch {
    // Without storage the navigator keeps the spell check language.
  }
}

export function installSystemLanguages(target = globalThis.navigator): void {
  const saved = savedSystemLanguages();
  if (!saved || !target) return;
  Object.defineProperty(target, "languages", {
    configurable: true,
    get: () => Object.freeze([...saved]),
  });
  Object.defineProperty(target, "language", {
    configurable: true,
    get: () => saved[0],
  });
}

installSystemLanguages();
