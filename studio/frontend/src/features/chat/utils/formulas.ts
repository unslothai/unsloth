// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Nodes } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { mathFromMarkdown } from "mdast-util-math";
import { gfm } from "micromark-extension-gfm";
import { math } from "micromark-extension-math";
import { normalizeEscapedInlineMath } from "../../../lib/escaped-inline-math.ts";
import { preprocessLaTeX } from "../../../lib/latex.ts";
import { parseMarkdownIntoBlocks } from "../../../lib/parse-markdown-blocks.ts";
import { type TextEdit, spansBeforeEdits } from "../../../lib/text-edits.ts";

const MARKDOWN_OPTIONS = {
  extensions: [gfm(), math({ singleDollarTextMath: true })],
  mdastExtensions: [gfmFromMarkdown(), mathFromMarkdown()],
};
const OPEN_DOLLAR_RE = /(?:^|[^\\])(?:\\\\)*\$/;
const CLOSING_FENCE_RE = /\n[ \t>]*(\${2,})[ \t]*$/;
const BLANK_LINE_RE = /\n[ \t>]*\n/;
const CONTAINER_PREFIX_RE = /^(?:[ \t]*(?:>|(?:[-*+]|\d{1,9}[.)])(?=[ \t])))*[ \t]*/;

export type Formula = {
  readonly start: number;
  readonly end: number;
  /** As written, less the quote or list prefix its later lines repeat. */
  readonly source: string;
  /** Null when the chat's parser got only part of the source. */
  readonly tex: string | null;
  readonly display: boolean;
};

type Drawn = Omit<Formula, "source">;

const squash = (text: string) => text.replace(/[\s>]+/g, "");

/** The formulas the chat draws in `markdown`, whose line ends must be `\n`. */
export function findFormulas(markdown: string): Formula[] {
  const escapeEdits: TextEdit[] = [];
  const passes = [escapeEdits];
  const text = preprocessLaTeX(
    normalizeEscapedInlineMath(markdown, undefined, escapeEdits),
    false,
    passes,
  );
  const drawn: Drawn[] = [];
  collectFormulas(text, 0, drawn);

  const spans = passes.reduceRight<Array<[number, number]>>(
    (found, edits) => spansBeforeEdits(found, edits),
    drawn.map(({ start, end }) => [start, end]),
  );
  const formulas: Formula[] = [];
  for (const [index, [start, end]] of spans.entries()) {
    const { tex, display } = drawn[index];
    const previous = formulas.at(-1);
    const partial = previous !== undefined && start < previous.end;
    if (partial) formulas.pop();
    const from = partial ? previous.start : start;
    const line = markdown.slice(markdown.lastIndexOf("\n", from - 1) + 1, from);
    const column = CONTAINER_PREFIX_RE.exec(line)?.[0].length ?? 0;
    const source = markdown
      .slice(from, end)
      .replace(/\n([ \t>]*)/g, (_, lead: string) => `\n${lead.slice(column)}`);
    const body = /^\\[([]/.test(source) ? source.slice(2, -2) : tex;
    const whole = !partial && body !== null && tex !== null && squash(body) === squash(tex);
    formulas.push({ start: from, end, source, tex: whole ? body : null, display });
  }
  return formulas;
}

function collectFormulas(text: string, offset: number, out: Drawn[]): void {
  let blocks = parseMarkdownIntoBlocks(text);
  if (blocks.join("") !== text) blocks = [text];
  for (const block of blocks) {
    if (OPEN_DOLLAR_RE.test(block)) {
      collectFromNode(fromMarkdown(block, MARKDOWN_OPTIONS), block, offset, out);
    }
    offset += block.length;
  }
}

/** False when the rest of the block has been collected already. */
function collectFromNode(
  node: Nodes,
  block: string,
  offset: number,
  out: Drawn[],
): boolean {
  if (node.type !== "math" && node.type !== "inlineMath") {
    return !("children" in node) ||
      node.children.every((child) => collectFromNode(child, block, offset, out));
  }
  const start = node.position?.start.offset ?? 0;
  const end = node.position?.end.offset ?? 0;
  const add = (to: number, tex: string | null) =>
    out.push({ start: offset + start, end: offset + to, tex, display: node.type === "math" });
  if (node.type === "inlineMath") {
    add(end, node.value);
    return true;
  }
  const source = block.slice(start, end);
  const opening = /^\$+/.exec(source)?.[0].length ?? 0;
  const closing = CLOSING_FENCE_RE.exec(source)?.[1].length ?? 0;
  const blank = closing < opening ? source.search(BLANK_LINE_RE) : -1;
  if (blank === -1) {
    add(end, node.meta ? null : node.value);
    return true;
  }
  // A reply cut off inside `$$` must not take the paragraphs after it along.
  add(start + blank, null);
  collectFormulas(block.slice(start + blank), offset + start + blank, out);
  return false;
}
