// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Joiners and combining marks outside the class: inside it they read as joined to their neighbours.
const SPEECH_STRIP_RE =
  /[\p{Extended_Pictographic}\u{1F1E6}-\u{1F1FF}]|[\u{FE00}-\u{FE0F}]|\u{20E3}|\u{200D}/gu;

export function stripForSpeech(text: string): string {
  return text
    .replace(SPEECH_STRIP_RE, "")
    .replace(/−(?=\d)/g, "-")
    .replace(/[^\S\n]*[—–―‒−][^\S\n]*/g, " ")
    .replace(/[^\S\n]*…[^\S\n]*/g, " ")
    .replace(/\.{2,}/g, " ")
    .replace(/[‐‑]/g, "-")
    .replace(/[*_`~^|#<>\\{}[\]]/g, " ")
    .replace(/[‘’‚‛]/g, "'")
    .replace(/[“”„‟]/g, '"')
    // Horizontal only: newlines are sentence boundaries for splitIntoSentences.
    .replace(/[^\S\n]+/g, " ")
    .replace(/\n{2,}/g, "\n")
    .trim();
}

const SPEECH_ABBREVIATIONS = new Set([
  "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "etc", "eg",
  "ie", "approx", "dept", "est", "fig", "no", "vol", "inc", "ltd", "co",
  "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
  "nov", "dec",
]);

const SENTENCE_FINAL_ABBREVIATIONS = new Set(["etc", "inc", "ltd", "co", "jr", "sr"]);

const speakable = (s: string) => /[\p{L}\p{N}]/u.test(s);

export function splitIntoSentences(text: string): string[] {
  const norm = text
    .replace(/[^\S\n]+/g, " ")
    .replace(/\n{2,}/g, "\n")
    .trim();
  const raw = norm.match(/\S[^\n]*?(?:[.!?]+["'”’»)\]]*(?=\s|$)|(?=\n|$))/g);
  if (!raw) return [text];
  const out: string[] = [];
  let lead = "";
  for (let part of raw) {
    if (lead) {
      part = `${lead} ${part}`;
      lead = "";
    }
    const prev = out[out.length - 1];
    if (!speakable(part)) {
      if (prev === undefined) lead = part;
      else out[out.length - 1] = `${prev} ${part}`;
      continue;
    }
    if (prev !== undefined) {
      const tail = prev.replace(/["'”’»)\]]+$/, "");
      const word = /([A-Za-z]+)\.$/.exec(tail)?.[1]?.toLowerCase();
      const nameInitial =
        /(?:^|(?:^|\s)(?:[A-Z][a-z]+|[A-Z]\.)\s)[A-Z]\.$/.test(tail) && /^[A-Z][a-z]/.test(part);
      const initial = /(^|\s)[A-Za-z]\.$/.test(tail) && /^[A-Za-z]\./.test(part);
      // "etc."-like words join only before lowercase or a digit.
      const abbrev =
        word !== undefined &&
        SPEECH_ABBREVIATIONS.has(word) &&
        (!SENTENCE_FINAL_ABBREVIATIONS.has(word) || /^[a-z\d]/.test(part));
      const initialism = /(?:^|\s)(?:[A-Za-z]\.){2,}$/.test(tail) && /^[a-z]/.test(part);
      if (nameInitial || initial || abbrev || initialism) {
        out[out.length - 1] = `${prev} ${part}`;
        continue;
      }
    }
    out.push(part);
  }
  if (lead) out.push(lead);
  return out;
}

/** Settled sentences of a streaming reply; the last part stays partial ("Dr." vs "Dr. Smith") until endStream. */
export function splitStreaming(text: string): { complete: string[]; partial: string } {
  const parts = splitIntoSentences(text);
  const tail = parts[parts.length - 1] ?? "";
  const settled = Math.max(0, parts.length - (tail.length >= 2 ? 1 : 2));
  return { complete: parts.slice(0, settled), partial: parts.slice(settled).join(" ") };
}
