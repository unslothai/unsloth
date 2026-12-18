// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { RemendHandler, RemendOptions } from "remend";

const WORD_BEFORE_TAG_RE = /(?:\p{L}|\p{M}|\p{N}|_)$/u;
const TAG_START_RE = /<[a-zA-Z/]/g;
const ATX_HEADING_RE = / {0,3}#{1,6}[ \t]/y;
const QUOTE_RE = / {0,3}>/y;
// Generous on purpose: wrongly thinking a paragraph is quoted only skips a reset.
const QUOTED_LINE_RE = /[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+)*>/y;
// A `$$` with only container markers before it on its line is a display fence, which may span paragraphs.
const FENCE_PREFIX_RE = /^(?:[ \t>]|(?:[-*+]|\d{1,9}[.)])[ \t])*$/;
const TABLE_DELIMITER_RE =
  / {0,3}(?:\|?(?:[ \t]*:?-+:?[ \t]*\|)+(?:[ \t]*:?-+:?[ \t]*)?|\|[ \t]*:?-+:?[ \t]*)\r?(?:\n|$)/y;
const PARAGRAPH_BREAK_RE =
  /[ \t]*\r?\n| {0,3}(?:>(?: {0,4}>)*[ \t]*\r?\n|(?:[-*+]|1[.)])[ \t]+[^ \t\r\n]|(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})\r?\n|#{1,6}[ \t]|```|~~~|\$\$[^$\r\n]*\r?\n)/y;

type MathState =
  | "none"
  | "inlineDollar"
  | "blockDollar"
  | "inlineLatex"
  | "blockLatex";

function codeLookup(text: string): Uint8Array {
  const lookup = new Uint8Array(text.length + 1);
  let inline = false;
  let fence = false;
  let i = 0;
  while (i < text.length) {
    if (text[i] === "\\" && text[i + 1] === "`") {
      const state = inline || fence ? 1 : 0;
      lookup[i + 1] = state;
      lookup[i + 2] = state;
      i += 2;
      continue;
    }
    if (text.startsWith("```", i)) {
      fence = !fence;
      const state = inline || fence ? 1 : 0;
      const end = Math.min(i + 3, text.length);
      for (let j = i + 1; j <= end; j++) {
        lookup[j] = state;
      }
      i = end;
      continue;
    }
    if (!fence && text[i] === "`") {
      inline = !inline;
    }
    lookup[i + 1] = inline || fence ? 1 : 0;
    i += 1;
  }
  return lookup;
}

function nextLatexState(state: MathState, char: string): MathState | null {
  if (char === "[" && state === "none") return "blockLatex";
  if (char === "]" && state === "blockLatex") return "none";
  if (char === "(" && state === "none") return "inlineLatex";
  if (char === ")" && state === "inlineLatex") return "none";
  return null;
}

function nextDollarState(state: MathState, block: boolean): MathState {
  if (block) return state === "blockDollar" ? "none" : "blockDollar";
  if (state === "blockDollar") return state;
  return state === "inlineDollar" ? "none" : "inlineDollar";
}

function matchesAt(re: RegExp, text: string, at: number): boolean {
  re.lastIndex = at;
  return re.test(text);
}

// Unambiguous CommonMark paragraph ends, so a stray `$` (`US$`, `$HOME`) can't flip later paragraphs.
function endsParagraph(text: string, lineStart: number, next: number): boolean {
  return (
    matchesAt(ATX_HEADING_RE, text, lineStart) ||
    matchesAt(PARAGRAPH_BREAK_RE, text, next)
  );
}

function isTableHeader(text: string, lineStart: number): boolean {
  const end = text.indexOf("\n", lineStart);
  return end !== -1 && matchesAt(TABLE_DELIMITER_RE, text, end + 1);
}

// Only `$$` counts while open (remend closes it); an unclosed `$` stays prose, like `echo $PATH <done`.
function mathAt(
  text: string,
  code: Uint8Array,
  positions: number[],
): boolean[] {
  const openAt: Array<number | null> = [];
  const closedSpans = new Set<number>();
  let state: MathState = "none";
  let spanId = 0;
  let next = 0;
  let lineStart = 0;
  let quoted = matchesAt(QUOTED_LINE_RE, text, 0);
  let fence = false;
  // Each GFM table row is its own inline context; cells are not split, so `$p(x|y)$` survives.
  let inTable = isTableHeader(text, 0);
  const endInlineMath = () => {
    if (
      state === "inlineDollar" ||
      state === "inlineLatex" ||
      (state === "blockDollar" && !fence)
    ) {
      state = "none";
    }
  };
  for (let i = 0; i <= text.length; i++) {
    while (next < positions.length && positions[next] <= i) {
      openAt.push(
        state === "none"
          ? null
          : state === "blockDollar"
            ? -1
            : spanId,
      );
      next += 1;
    }
    if (i >= text.length || code[i] || code[i + 1]) continue;
    const char = text[i];
    const after = text[i + 1];
    if (char === "\n") {
      // A `>` line opens a quote unless this paragraph is already quoted (then it continues it).
      const opensQuote = matchesAt(QUOTE_RE, text, i + 1);
      const headerNext = isTableHeader(text, i + 1);
      const ends =
        endsParagraph(text, lineStart, i + 1) || (opensQuote && !quoted);
      if (ends || inTable || headerNext) endInlineMath();
      if (ends) {
        quoted = matchesAt(QUOTED_LINE_RE, text, i + 1);
        inTable = false;
      }
      if (headerNext) inTable = true;
      lineStart = i + 1;
      continue;
    }
    if (char === "\\" && after === "$") {
      i += 1;
      continue;
    }
    let nextState: MathState | null = null;
    let width = 0;
    if (char === "\\") {
      nextState = nextLatexState(state, after);
      width = 1;
    }
    if (
      nextState === null &&
      char === "$" &&
      state !== "inlineLatex" &&
      state !== "blockLatex"
    ) {
      const block = after === "$";
      nextState = nextDollarState(state, block);
      width = block ? 1 : 0;
    }
    if (nextState === null) continue;
    if (nextState === "blockDollar" && state !== "blockDollar") {
      fence = FENCE_PREFIX_RE.test(text.slice(lineStart, i));
    }
    if (state === "none" && nextState !== "blockDollar") {
      spanId += 1;
    }
    if (state !== "none" && state !== "blockDollar" && nextState === "none") {
      closedSpans.add(spanId);
    }
    state = nextState;
    i += width;
  }
  return openAt.map((id) => id === -1 || (id !== null && closedSpans.has(id)));
}

function isEscaped(text: string, index: number): boolean {
  let start = index;
  while (text[start - 1] === "\\") start -= 1;
  return (index - start) % 2 === 1;
}

export function stripIncompleteHtmlTag(text: string): string {
  const scanStart = Math.max(text.lastIndexOf("\n"), text.lastIndexOf(">")) + 1;
  const lineStart = Math.max(scanStart, text.lastIndexOf("\r") + 1);
  TAG_START_RE.lastIndex = scanStart;
  const candidates: number[] = [];
  for (
    let match = TAG_START_RE.exec(text);
    match;
    match = TAG_START_RE.exec(text)
  ) {
    candidates.push(match.index);
  }
  const last = candidates.at(-1);
  if (last === undefined || last < lineStart) return text;
  const code = codeLookup(text);
  let inMath: boolean[] | undefined;
  for (let k = 0; k < candidates.length; k++) {
    const index = candidates[k];
    // A bare CR limits the cut without bypassing an earlier code candidate.
    if (code[index]) return text;
    if (
      index >= lineStart &&
      !isEscaped(text, index) &&
      (text[index + 1] === "/" ||
        !WORD_BEFORE_TAG_RE.test(text.slice(Math.max(0, index - 2), index)))
    ) {
      if (inMath === undefined) {
        const head = text.slice(0, index);
        if (!/[$\\]/.test(head)) return head.trimEnd();
        inMath = mathAt(text, code, candidates);
      }
      if (!inMath[k]) return text.slice(0, index).trimEnd();
    }
  }
  return text;
}

const MATH_SAFE_HTML_TAGS: RemendHandler = {
  name: "mathSafeHtmlTags",
  handle: stripIncompleteHtmlTag,
  priority: 10,
};

const DEFAULT_OPTIONS: RemendOptions = {
  htmlTags: false,
  handlers: [MATH_SAFE_HTML_TAGS],
};
const wrapped = new WeakMap<RemendOptions, RemendOptions>();

export function mathSafeRemendOptions(options?: RemendOptions): RemendOptions {
  if (!options) return DEFAULT_OPTIONS;
  if (options.htmlTags === false) return options;
  let safe = wrapped.get(options);
  if (!safe) {
    safe = {
      ...options,
      htmlTags: false,
      handlers: [...(options.handlers ?? []), MATH_SAFE_HTML_TAGS],
    };
    wrapped.set(options, safe);
  }
  return safe;
}
