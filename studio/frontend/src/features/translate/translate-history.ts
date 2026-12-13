// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  createHaystackCache,
  haystackHasTerms,
  searchTerms,
} from "../../lib/search-match.ts";
import { TRANSLATE_LANGUAGES } from "./languages.ts";

export type TranslateHistoryEntry = {
  id: string;
  at: number;
  source: string;
  output: string;
  target: string;
  /** Language code the user set; null when the model detected it. */
  from: string | null;
  model: string | null;
  settings?: string;
  clipped?: boolean;
};

export const TRANSLATE_HISTORY_MAX_ENTRIES = 100;
export const TRANSLATE_HISTORY_TOTAL_CHARS = 1_000_000;
export const TRANSLATE_HISTORY_FILE_NAME = "UnslothTranslateFullHistory.txt";

export function capHistory(
  history: readonly TranslateHistoryEntry[],
): TranslateHistoryEntry[] {
  let chars = 0;
  let keep = 0;
  for (const entry of history.slice(0, TRANSLATE_HISTORY_MAX_ENTRIES)) {
    chars +=
      entry.source.length + entry.output.length + (entry.settings?.length ?? 0);
    if (chars > TRANSLATE_HISTORY_TOTAL_CHARS && keep > 0) break;
    keep += 1;
  }
  return history.slice(0, keep);
}

export function parseHistory(value: unknown): TranslateHistoryEntry[] {
  if (!Array.isArray(value)) return [];
  const entries: TranslateHistoryEntry[] = [];
  for (const item of value) {
    if (!item || typeof item !== "object") continue;
    const entry = item as Partial<TranslateHistoryEntry>;
    if (
      typeof entry.id !== "string" ||
      typeof entry.at !== "number" ||
      typeof entry.source !== "string" ||
      typeof entry.output !== "string" ||
      typeof entry.target !== "string"
    ) {
      continue;
    }
    entries.push({
      id: entry.id,
      at: entry.at,
      source: entry.source,
      output: entry.output,
      target: entry.target,
      from: typeof entry.from === "string" ? entry.from : null,
      model: typeof entry.model === "string" ? entry.model : null,
      ...(typeof entry.settings === "string"
        ? { settings: entry.settings }
        : {}),
      ...(typeof entry.clipped === "boolean" ? { clipped: entry.clipped } : {}),
    });
  }
  return capHistory(entries);
}

export function addHistoryEntryUncapped(
  history: readonly TranslateHistoryEntry[],
  entry: Omit<TranslateHistoryEntry, "id" | "at">,
  now: number = Date.now(),
): TranslateHistoryEntry[] {
  if (entry.output.trim() === "") return [...history];
  const rest = history.filter(
    (item) =>
      item.source !== entry.source ||
      item.target !== entry.target ||
      item.from !== entry.from ||
      item.model !== entry.model ||
      item.settings !== entry.settings,
  );
  return [
    {
      ...entry,
      id: `${now.toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
      at: now,
    },
    ...rest,
  ];
}

export function addHistoryEntry(
  history: readonly TranslateHistoryEntry[],
  entry: Omit<TranslateHistoryEntry, "id" | "at">,
  now: number = Date.now(),
): TranslateHistoryEntry[] {
  if (entry.output.trim() === "") return [...history];
  return capHistory(addHistoryEntryUncapped(history, entry, now));
}

const historyHaystack = createHaystackCache<TranslateHistoryEntry>((entry) => [
  entry.source,
  entry.output,
]);

export function searchHistory(
  history: readonly TranslateHistoryEntry[],
  query: string,
): TranslateHistoryEntry[] {
  const terms = searchTerms(query);
  if (terms.length === 0) return [...history];
  return history.filter((entry) =>
    haystackHasTerms(historyHaystack(entry), terms),
  );
}

const englishName = (code: string | null): string =>
  code === null
    ? "Detected language"
    : (TRANSLATE_LANGUAGES.find((language) => language.code === code)?.name ??
      code);

const CHAT_RECENT_ENTRIES = 5;
/** Five entries at the former 20,000-character entry cap: older entries stop being added past it. */
const CHAT_RECENT_CHARS = 100_000;

/** The newest entries that fit the chat budget; the newest is always included. */
export function recentForChat(
  history: readonly TranslateHistoryEntry[],
): TranslateHistoryEntry[] {
  let chars = 0;
  let keep = 0;
  for (const entry of history.slice(0, CHAT_RECENT_ENTRIES)) {
    chars += entry.source.length + entry.output.length;
    if (chars > CHAT_RECENT_CHARS && keep > 0) break;
    keep += 1;
  }
  return history.slice(0, keep);
}

export function buildChatHandoff(
  entries: readonly Pick<
    TranslateHistoryEntry,
    "at" | "source" | "output" | "target" | "from"
  >[],
): string {
  const blocks = [...entries]
    .sort((a, b) => a.at - b.at)
    .map(
      (entry) =>
        `Original (${englishName(entry.from)}):\n${entry.source}\n\nTranslation (${englishName(entry.target)}):\n${entry.output}`,
    );
  if (blocks.length === 0) return "";
  return `Here ${blocks.length === 1 ? "is a translation" : "are my recent translations"}:\n\n${blocks.join("\n\n---\n\n")}`;
}

export function exportHistory(
  history: readonly TranslateHistoryEntry[],
): string {
  if (history.length === 0) return "";
  return `${[...history]
    .sort((a, b) => a.at - b.at)
    .map((entry) =>
      [
        `[${new Date(entry.at).toISOString()}] ${englishName(entry.from)} -> ${englishName(entry.target)}${entry.model ? ` (${entry.model})` : ""}`,
        entry.source,
        "",
        entry.output,
      ].join("\n"),
    )
    .join("\n\n---\n\n")}\n`;
}
