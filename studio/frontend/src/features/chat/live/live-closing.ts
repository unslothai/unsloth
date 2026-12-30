// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { fenceLanguage, svgEnd } from "../artifacts/html-fences.ts";
import { mayHoldLive } from "./live-word.ts";

const FENCE_LINE = "^([ \\t]*(?:(?:[-*+]|\\d{1,9}[.)])[ \\t]+)*)(`{3,}|~{3,}(?!~))([^`\\r\\n]*)$";
const FILE_NAME_RE = /^\s*[^\s<`][^\r\n<`]*?\.html?(?=[ \t]*(?:`{3,}|~{3,}|\r?\n|$))/i;
// In a comment, a script or an attribute, </html> isn't the end of the page.
const PAGE_PART_RE =
  /<!--[\s\S]*?(?:-->|$)|<(script|style|textarea|title|pre|code)\b[^<>]*>([\s\S]*?)(?:<\/\1\s*>|$)|<[a-z][^\s/<>"']*(?=[\s/>"'])(?:"[^"]*"|'[^']*'|[^"'<>])*>|<\/(?:html|svg)\s*>/gi;
const RUN_BEHIND_RE = /^[ \t]*(?:`{3,}|~{3,})[ \t]*/;
const RUN_BEHIND_CODE_RE = /(?:<\/[a-z][\w:.-]*\s*>|\/>|-->|[};)])(?=[ \t]*(`{3,}|~{3,})[ \t]*$)/gim;
const TWO_RUNS_RE = /^[ \t]*(?:`{3,}|~{3,})[^\r\n]*(?:`{3}|~{3})/;
const CODE_BELOW_RE = /<\/[a-z]|[;{}][ \t]*$/im;
const WORDS_BELOW_RE = /^\s*(?![\s<]|[`~]{1,2}$|(?:`{3,}|~{3,})[ \t]*(?:[\r\n]|$))\S/;
const TAG_BELOW_RE = /^[ \t]*(?:`{3,}|~{3,})|`[^`\n]*(?:`|$)|<\/?[a-z][\w-]*(?:\s[^<>]*)?\/?>/gim;
const WORD_TAG_RE = /^<\/?(?:b|br|code|em|i|kbd|mark|small|strong|sub|sup|u)\s*\/?>$/i;
const PARAGRAPH_RE = /^[ \t]*\r?\n[ \t]*\r?\n/;

type Ending = { at: number; skip: number };

function insideExample(prefix: string): boolean {
  // The prefix ends in a newline. Only an unfinished tag body or comment can consume it.
  for (const part of prefix.matchAll(PAGE_PART_RE)) {
    if (part.index + part[0].length === prefix.length) return true;
  }
  return false;
}

function goesOn(rest: string): boolean {
  for (const [found] of rest.matchAll(TAG_BELOW_RE)) {
    if (found.startsWith("<") && !WORD_TAG_RE.test(found)) return true;
    if (/^\s*(?:`{3}|~)/.test(found)) return false;
  }
  return false;
}

function endingAt(body: string, at: number, mayGoOn = false): Ending | null {
  const rest = body.slice(at);
  if (TWO_RUNS_RE.test(rest)) return null;
  const run = RUN_BEHIND_RE.exec(rest)?.[0];
  if (run) return { at, skip: run.length };
  if (!WORDS_BELOW_RE.test(rest)) return null;
  return mayGoOn && (!PARAGRAPH_RE.test(rest) || goesOn(rest)) ? null : { at, skip: 0 };
}

function endingOf(info: string, body: string, opening: string): Ending | null {
  const lang = fenceLanguage(info).toLowerCase();
  if (lang === "svg" || lang === "html" || lang === "xml") {
    const drawn = svgEnd(body);
    const picture = drawn === null ? null : endingAt(body, drawn, lang === "html");
    if (picture) return picture;
    const name = lang === "html" ? FILE_NAME_RE.exec(body) : null;
    if (name) return endingAt(body, name[0].length);
    for (const part of drawn === null || lang === "html" ? body.matchAll(PAGE_PART_RE) : []) {
      const [found, name, inside] = part;
      const script = name?.toLowerCase() === "script" && inside.trim() && /<\/script\s*>$/i.test(found);
      if (!script && !found.startsWith("</")) continue;
      const ending = endingAt(body, part.index + found.length, !/^<\/html/i.test(found));
      if (ending) return ending;
    }
  }
  for (const last of body.matchAll(RUN_BEHIND_CODE_RE)) {
    const ending = last[1].startsWith(opening) ? endingAt(body, last.index + last[0].length) : null;
    if (!ending) continue;
    const start = ending.at + ending.skip;
    const [below] = body.slice(start, start + 2_000).split(/^[ \t]*(?:`{3}|~{3})/m, 1);
    if (!CODE_BELOW_RE.test(below)) return ending;
  }
  return null;
}

/**
 * Small models forget the closing line of a live block or write it right behind the last tag. The
 * rest of the reply would then belong to the block, and nobody would see it. So the block ends where
 * its drawing or page ends. Every reader of a live reply starts from this text.
 */
export function closeLiveBlocks(text: string): string {
  if (!mayHoldLive(text)) return text;
  const fence = new RegExp(FENCE_LINE, "gm");
  const nextFence = (from: number) => {
    fence.lastIndex = from;
    return fence.exec(text);
  };
  let out = "";
  let copied = 0;
  for (let open = nextFence(0); open; ) {
    const [line, indent, run, info] = open;
    const from = open.index + line.length;
    const isLive = !indent.trim() && mayHoldLive(line);
    const html = isLive && fenceLanguage(info).toLowerCase() === "html";
    let stop = nextFence(from);
    let closed = false;
    let example = false;
    while (stop) {
      closed = !stop[1].trim() && !stop[3].trim() && stop[2].startsWith(run) && stop[1].length <= indent.length + 3;
      if (closed) break;
      if (isLive && !example && stop[2].startsWith(run) && mayHoldLive(stop[0])) {
        example = html && insideExample(text.slice(from, stop.index));
        if (!example) break;
      }
      stop = nextFence(stop.index + stop[0].length);
    }
    const recover = isLive && !example && !(closed && html);
    const body = recover ? text.slice(from, stop?.index) : "";
    let ending = recover ? endingOf(info, body, run) : null;
    if (isLive && stop && !closed) ending ??= { at: body.trimEnd().length, skip: 0 };
    if (!ending) {
      open = stop && closed ? nextFence(stop.index + stop[0].length) : stop;
      continue;
    }
    const end = from + ending.at;
    out += `${text.slice(copied, end)}\n${indent}${run}`;
    copied = end + ending.skip;
    if (/^[ \t]*[^ \t\r\n]/.test(text.slice(copied))) out += "\n";
    open = nextFence(copied);
    if (!open || open[1].trim() || open[3].trim()) continue;
    // A closing line that came too late, below the words, would open a block of its own. One that
    // opens a block has code right below it and a closing line further down.
    const after = open.index + open[0].length;
    const next = nextFence(after);
    const lineAbove = text.slice(text.lastIndexOf("\n", open.index - 2) + 1, open.index);
    const late =
      /^(?:\r?\n[ \t]*(?:\r?\n|$)|$)/.test(text.slice(after)) ||
      (ending.skip === 0 && lineAbove.trim() !== "" && (!next || next[3].trim() !== ""));
    if (!late) continue;
    out += text.slice(copied, open.index);
    copied = after;
    open = next;
  }
  return out + text.slice(copied);
}
