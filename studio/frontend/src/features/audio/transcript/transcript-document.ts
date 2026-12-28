// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUDIO_ENDING, type TranscriptExport } from "../transcript-export.ts";
import {
  formatTimestamp,
  hasSpeakers,
  speakerLabel,
} from "../transcript-model.ts";
import { spokenOf, turnsOf } from "./spoken-words.ts";

export interface TranscriptPage {
  title: string;
  about: string;
  blocks: { name: string | null; time: string | null; text: string }[];
}

const titleOf = (name: string) =>
  name.replace(AUDIO_ENDING, "").trim() || "Transcript";

export const isRightToLeft = (text: string) =>
  /^[^\p{L}]*[\p{Script=Arabic}\p{Script=Hebrew}\p{Script=Syriac}\p{Script=Thaana}]/u.test(
    text,
  );

export function languageName(code: string | null | undefined): string {
  if (!code) return "";
  // Some models say "chinese" or "Chinese", not "zh".
  if (!/^[a-z]{2,3}(?:-|$)/i.test(code))
    return code.charAt(0).toUpperCase() + code.slice(1);
  try {
    return new Intl.DisplayNames(["en"], { type: "language" }).of(code) ?? code;
  } catch {
    return code;
  }
}

/** By code or by name, as models differ. */
export const isEnglish = (language: string | null | undefined): boolean =>
  /^en(glish)?\b/i.test(language ?? "");

export { titleOf as transcriptTitle };

export function transcriptPage({
  title,
  text,
  details,
  names,
}: TranscriptExport): TranscriptPage {
  const spoken = spokenOf(text, details);
  const timed = details.segments.length > 0;
  const named = hasSpeakers(details);
  let said: string | undefined;
  const blocks = turnsOf(spoken, !timed).map(({ speaker, from, to }) => {
    const again = speaker === said;
    said = speaker;
    return {
      name:
        named && speaker && !again
          ? speakerLabel(speaker, details.speakers, names)
          : null,
      time: timed ? formatTimestamp(spoken.words[from].start) : null,
      text: spoken.words
        .slice(from, to)
        .map((word, index) =>
          index > 0 && word.space ? ` ${word.text}` : word.text,
        )
        .join(""),
    };
  });
  return {
    title: titleOf(title),
    about: [
      details.duration ? formatTimestamp(Math.round(details.duration)) : "",
      languageName(details.language),
    ]
      .filter(Boolean)
      .join(" · "),
    blocks,
  };
}
