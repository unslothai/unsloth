// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { setSystemLanguages } from "../../../i18n/system-languages.ts";

export interface SpellCheckLanguageStatus {
  /** null follows the system language. */
  language: string | null;
  configurable: boolean;
  restartRequired: boolean;
  systemLanguages?: string[];
}

/** Until the restart the web view still runs with the launch-time language. */
export function rememberSystemLanguages(
  status: SpellCheckLanguageStatus,
): SpellCheckLanguageStatus {
  const replaced = Boolean(status.language || status.restartRequired);
  setSystemLanguages(replaced ? (status.systemLanguages ?? null) : null);
  return status;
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

/** Named in the display language and sorted by name; a stored tag outside the list stays pickable. */
export function spellCheckLanguageOptions(
  displayLocale: string,
  stored: string | null,
): { value: string; label: string }[] {
  const names = new Intl.DisplayNames([displayLocale, "en"], {
    type: "language",
  });
  const collator = new Intl.Collator(displayLocale);
  const tags: string[] = [...SPELLCHECK_LANGUAGES];
  if (stored && !tags.includes(stored)) tags.push(stored);
  return tags
    .map((value) => ({ value, label: names.of(value) ?? value }))
    .sort((a, b) => collator.compare(a.label, b.label));
}

export async function loadSpellCheckLanguage(): Promise<SpellCheckLanguageStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return rememberSystemLanguages(
    await invoke<SpellCheckLanguageStatus>("get_spellcheck_language"),
  );
}

export async function updateSpellCheckLanguage(
  language: string | null,
): Promise<SpellCheckLanguageStatus> {
  const { invoke } = await import("@tauri-apps/api/core");
  return rememberSystemLanguages(
    await invoke<SpellCheckLanguageStatus>("set_spellcheck_language", {
      language,
    }),
  );
}
