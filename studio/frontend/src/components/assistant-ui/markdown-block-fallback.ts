// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { fenceLanguage } from "../../features/chat/artifacts/html-fences.ts";

export type MarkdownBlockFallback = {
  text: string;
  language: string | null;
  info: string;
  fenced: boolean;
};

type OpeningFence = {
  marker: string;
  info: string;
  body: string;
  indent: number;
};

/** A regex backtracked quadratically on unterminated openers. */
function openingFence(content: string): OpeningFence | null {
  let i = 0;
  while (i < 3 && content[i] === " ") i += 1;
  const char = content[i];
  if (char !== "`" && char !== "~") return null;
  let run = 0;
  while (content[i + run] === char) run += 1;
  if (run < 3) return null;
  const lineEnd = content.indexOf("\n", i + run);
  // CommonMark: an unclosed fence is a fence.
  const rest = lineEnd === -1 ? content.length : lineEnd;
  const info = content.slice(i + run, rest).replace(/\r$/, "");
  if (char === "`" && info.includes("`")) return null;
  const body = lineEnd === -1 ? "" : content.slice(lineEnd + 1);
  return { marker: char.repeat(run), info, body, indent: i };
}

const TAB_STOP = 4;

function stripIndent(body: string, indent: number): string {
  if (indent === 0 || body === "") return body;
  const lines = body.split("\n");
  for (let n = 0; n < lines.length; n += 1) {
    const line = lines[n];
    let column = 0;
    let at = 0;
    let carry = "";
    while (column < indent && at < line.length) {
      const ch = line[at];
      if (ch === " ") {
        column += 1;
        at += 1;
        continue;
      }
      if (ch !== "\t") break;
      column += TAB_STOP - (column % TAB_STOP);
      at += 1;
      if (column > indent) {
        carry = " ".repeat(column - indent);
        break;
      }
    }
    lines[n] = carry + line.slice(at);
  }
  return lines.join("\n");
}

function closesFenceAt(
  text: string,
  from: number,
  to: number,
  marker: string,
): boolean {
  let i = from;
  while (i < from + 3 && text[i] === " ") i += 1;
  let run = 0;
  while (i + run < to && text[i + run] === marker[0]) run += 1;
  if (run < marker.length) return false;
  const last = text[to - 1] === "\r" ? to - 1 : to;
  for (let j = i + run; j < last; j += 1) {
    const c = text[j];
    if (c !== " " && c !== "\t") return false;
  }
  return true;
}

export function markdownBlockFallback(content: string): MarkdownBlockFallback {
  const open = openingFence(content);
  if (!open) {
    return { text: content, language: null, info: "", fenced: false };
  }
  const body = fenceBody(open.body, open.marker);
  if (body === null) {
    return { text: content, language: null, info: "", fenced: false };
  }
  const language = fenceLanguage(open.info) || null;
  return {
    text: stripIndent(body, open.indent),
    language,
    info: open.info,
    fenced: true,
  };
}

function fenceBody(body: string, marker: string): string | null {
  const withoutTrailingBreak = body.replace(/\r?\n$/, "");
  // Three, not the marker: a huge opening run is a slow needle.
  const probe = marker.slice(0, 3);
  let from = 0;
  for (;;) {
    const hit = withoutTrailingBreak.indexOf(probe, from);
    if (hit === -1) return body;
    const start = withoutTrailingBreak.lastIndexOf("\n", hit) + 1;
    const nl = withoutTrailingBreak.indexOf("\n", hit);
    const end = nl === -1 ? withoutTrailingBreak.length : nl;
    if (closesFenceAt(withoutTrailingBreak, start, end, marker)) {
      if (nl !== -1) return null;
      if (start === 0) return "";
      const cut =
        withoutTrailingBreak[start - 2] === "\r" ? start - 2 : start - 1;
      return withoutTrailingBreak.slice(0, cut);
    }
    if (nl === -1) return body;
    from = nl + 1;
  }
}
