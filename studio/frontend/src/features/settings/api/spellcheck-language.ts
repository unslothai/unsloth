// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface SpellCheckLanguageStatus {
  /** A language tag such as "en-US"; null follows the system language. */
  language: string | null;
  configurable: boolean;
  restartRequired: boolean;
  systemLanguages?: string[];
}

export function autoLocaleLanguages(
  status: SpellCheckLanguageStatus,
): string[] | null {
  // Until the restart Windows still runs with the launch-time language.
  return (status.language || status.restartRequired) &&
    status.systemLanguages?.length
    ? status.systemLanguages
    : null;
}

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

export async function updateSpellCheckLanguage(
  language: string | null,
): Promise<SpellCheckLanguageStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<SpellCheckLanguageStatus>("set_spellcheck_language", {
    language,
  });
}
