// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { stripAudioPlayerTags } from "../../chat/utils/audio-player-tag.ts";

const HTML_TAGS = new Set([
  "a", "abbr", "b", "blockquote", "br", "caption", "center", "cite", "code", "dd", "del", "details", "div", "dl", "dt",
  "em", "figcaption", "figure", "font", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "img", "ins", "kbd", "li", "mark",
  "ol", "p", "pre", "q", "s", "samp", "section", "small", "span", "strike", "strong", "sub", "summary", "sup", "table",
  "tbody", "td", "tfoot", "th", "thead", "tr", "u", "ul", "var", "wbr",
]);

const STUDIO_TAGS = new Set(["audio-player"]);

/** Display only: drop a card's wrapper-tag lines, which make Markdown swallow the block as raw HTML. */
export function tidyCharacterDisplay(text: string): string {
  if (!text.includes("<")) return text;
  let fence: string | null = null;
  return text
    .split("\n")
    .map((line) => {
      const marker = /^ {0,3}(`{3,}|~{3,})/.exec(line)?.[1];
      if (marker) {
        if (fence === null) fence = marker;
        else if (marker[0] === fence[0] && marker.length >= fence.length) fence = null;
        return line;
      }
      if (fence !== null || /^( {4}|\t)/.test(line)) return line;
      // (?![\w-]) avoids quadratic backtracking on unclosed tags.
      const tag = /^ {0,3}<\/?([a-z][\w-]*)(?![\w-])[^<>]*>[ \t]*$/i.exec(line)?.[1];
      return tag && !HTML_TAGS.has(tag.toLowerCase()) && !STUDIO_TAGS.has(tag.toLowerCase()) ? "" : line;
    })
    .join("\n");
}

const SENTENCE_END = new Set([
  ".", "!", "?", "*", '"', ")", "}", "`", "]", "$", "。", "！", "？", "”", "）", "】", "’", "」", "_", "…", "~",
]);

const HARD_END = new Set([".", "!", "?", "。", "！", "？", "…", "~"]);

export function trimIncompleteSentence(text: string): string {
  const trimmed = text.trimEnd();
  for (let index = trimmed.length - 1; index >= 0; index -= 1) {
    const mark = trimmed[index];
    if (!SENTENCE_END.has(mark)) continue;
    const next = trimmed[index + 1];
    // A mark inside a word or number is not an end; CJK (from U+3000) runs on without spaces.
    if (next !== undefined && !/\s/.test(next) && mark.charCodeAt(0) < 0x3000) continue;
    if (!HARD_END.has(mark) && (index === 0 || /\s/.test(trimmed[index - 1]))) continue;
    return trimmed.slice(0, index + 1);
  }
  return text;
}

export interface ReplyCleanup {
  trimIncomplete?: boolean;
  collapseBlankLines?: boolean;
}

export function cleanReplyText(text: string, cleanup: ReplyCleanup): string {
  let out = text;
  if (cleanup.collapseBlankLines) out = out.replace(/\n[ \t]*(\n[ \t]*){2,}/g, "\n\n");
  if (cleanup.trimIncomplete && stripAudioPlayerTags(out).trim()) out = trimIncompleteSentence(out);
  return out;
}

export function clipWords(text: string, max: number): string {
  const graphemes =
    typeof Intl.Segmenter === "function"
      ? Array.from(new Intl.Segmenter(undefined, { granularity: "grapheme" }).segment(text), (part) => part.segment)
      : Array.from(text);
  if (graphemes.length <= max) return text;
  const head = graphemes.slice(0, max);
  const space = /\s/.test(graphemes[max]) ? max : head.lastIndexOf(" ");
  return `${head.slice(0, space > max / 2 ? space : max).join("").trimEnd()}…`;
}
