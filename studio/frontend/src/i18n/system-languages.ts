// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Saved because a picked spell check language (`--lang`) replaces `navigator.languages` on Windows. */
export const SYSTEM_LANGUAGES_STORAGE_KEY = "unsloth_system_languages";

/** Null unless a picked spell check language replaced the navigator's languages. */
export function savedSystemLanguages(): readonly string[] | null {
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
    // Without storage the navigator's languages are used.
  }
}

/** What Auto settings follow: the saved system languages, else `navigator.languages`. */
export function systemLanguages(): readonly string[] {
  const navigatorRef = globalThis.navigator;
  return (
    savedSystemLanguages() ??
    (navigatorRef?.languages?.length
      ? navigatorRef.languages
      : navigatorRef?.language
        ? [navigatorRef.language]
        : [])
  );
}

export function systemLanguage(): string | undefined {
  return savedSystemLanguages()?.[0] ?? globalThis.navigator?.language ?? undefined;
}
