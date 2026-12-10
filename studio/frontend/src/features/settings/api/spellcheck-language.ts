// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface SpellCheckLanguageStatus {
  /** A language tag such as "en-US"; null follows the system language. */
  language: string | null;
  /** False on macOS (picked per field from the context menu) and in a bundled AppImage. */
  configurable: boolean;
  /** Windows applies a change on the next launch; Linux applies it at once. */
  restartRequired: boolean;
  /** Windows only: the display languages a picked language hides from `navigator.languages`. */
  systemLanguages?: string[];
}

/** What the Auto display language reads instead of `navigator.languages`, or null for nothing. */
export function autoLocaleLanguages(
  status: SpellCheckLanguageStatus,
): string[] | null {
  return status.language && status.systemLanguages?.length
    ? status.systemLanguages
    : null;
}

/** Dictionaries people commonly have; a stored tag outside this list is still shown. */
export const SPELLCHECK_LANGUAGES = [
  "en-US",
  "en-GB",
  "en-AU",
  "en-CA",
  "de-DE",
  "fr-FR",
  "es-ES",
  "es-MX",
  "it-IT",
  "pt-BR",
  "pt-PT",
  "nl-NL",
  "pl-PL",
  "cs-CZ",
  "sv-SE",
  "da-DK",
  "nb-NO",
  "fi-FI",
  "hu-HU",
  "ro-RO",
  "el-GR",
  "tr-TR",
  "ru-RU",
  "uk-UA",
  "id-ID",
  "vi-VN",
] as const;

/** The language's name in the display language, e.g. "English (United States)". */
export function spellCheckLanguageLabel(
  tag: string,
  displayLocale: string,
): string {
  try {
    const names = new Intl.DisplayNames([displayLocale, "en"], {
      type: "language",
    });
    return names.of(tag) ?? tag;
  } catch {
    return tag;
  }
}

/** The list for the picker: known tags plus a stored one it lacks, sorted by name. */
export function spellCheckLanguageOptions(
  displayLocale: string,
  stored: string | null,
): { value: string; label: string }[] {
  const tags: string[] = [...SPELLCHECK_LANGUAGES];
  if (stored && !tags.includes(stored)) tags.push(stored);
  const collator = new Intl.Collator(displayLocale);
  return tags
    .map((value) => ({
      value,
      label: spellCheckLanguageLabel(value, displayLocale),
    }))
    .sort((a, b) => collator.compare(a.label, b.label));
}

export async function loadSpellCheckLanguage(): Promise<SpellCheckLanguageStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<SpellCheckLanguageStatus>("get_spellcheck_language");
}

/** null goes back to the system language. */
export async function updateSpellCheckLanguage(
  language: string | null,
): Promise<SpellCheckLanguageStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<SpellCheckLanguageStatus>("set_spellcheck_language", {
    language,
  });
}
