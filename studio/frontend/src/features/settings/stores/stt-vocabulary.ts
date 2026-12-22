// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const STT_VOCABULARY_HEADER = "X-Unsloth-Vocabulary";
// Encoded length, since proxies cap the whole header block at about 8 KB.
const MAX_ENCODED_VOCABULARY = 3000;

/** The dictation dictionary as words to listen for. A header, so they stay out of URLs and logs. */
export function sttVocabularyHeader(
  entries: readonly string[] | undefined,
): Record<string, string> {
  let encoded = "";
  for (const entry of entries ?? []) {
    const term = entry.trim();
    if (!term) continue;
    const next = encoded
      ? `${encoded}${encodeURIComponent(`, ${term}`)}`
      : encodeURIComponent(term);
    if (next.length > MAX_ENCODED_VOCABULARY) break;
    encoded = next;
  }
  return encoded ? { [STT_VOCABULARY_HEADER]: encoded } : {};
}
