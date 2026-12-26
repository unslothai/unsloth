// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Code, Nodes } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { mathFromMarkdown } from "mdast-util-math";
import { gfm } from "micromark-extension-gfm";
import { math } from "micromark-extension-math";
import { type LiveFence, liveFence } from "../artifacts/html-fences.ts";
import { mayHoldLive } from "./live-word.ts";

export type FoundLiveFence = LiveFence & { start: number; end: number; closed: boolean };

const FENCE_RUN_RE = /^(?:`{3,}|~{3,})/;

/** The live check for a parsed code block. */
export function liveFenceOf(node: Code, pages?: boolean): LiveFence | null {
  return liveFence([node.lang, node.meta].filter(Boolean).join(" "), node.value, pages);
}

/** Whether a fence has its closing line: its own marks, behind as many quote marks as it opened with. */
function hasClosingLine(text: string, start: number, end: number): boolean {
  const run = FENCE_RUN_RE.exec(text.slice(start, end))?.[0];
  const lastBreak = text.slice(start, end).search(/[\r\n][^\r\n]*$/);
  if (!run || lastBreak === -1) return false;
  const lineStart = Math.max(text.lastIndexOf("\n", start - 1), text.lastIndexOf("\r", start - 1)) + 1;
  const quotes = text.slice(lineStart, start).split(">").length - 1;
  const close = new RegExp(`^(?:[\\t ]*>){${quotes}}[\\t ]*\\${run[0]}{${run.length},}[\\t ]*$`);
  return close.test(text.slice(start + lastBreak + 1, end));
}

/**
 * The live blocks of one raw text part, in order. `closed` is false only for a block that the text
 * ends in: a list or quote that goes on without its block has closed it.
 */
export function findLiveFences(text: string, pages?: boolean): FoundLiveFence[] {
  if (!mayHoldLive(text)) return [];
  // The renderer's own options (streaming-markdown.ts), so both see the same blocks.
  const root = fromMarkdown(text, {
    extensions: [gfm(), math({ singleDollarTextMath: true })],
    mdastExtensions: [gfmFromMarkdown(), mathFromMarkdown()],
  });
  const found: FoundLiveFence[] = [];
  const visit = (node: Nodes): void => {
    if (node.type === "code") {
      const start = node.position?.start.offset;
      const end = node.position?.end.offset;
      const live = liveFenceOf(node, pages);
      if (!live || start === undefined || end === undefined) return;
      const closed = hasClosingLine(text, start, end) || text.slice(end).trim() !== "";
      found.push({ ...live, start, end, closed });
    } else if ("children" in node) {
      node.children.forEach(visit);
    }
  };
  visit(root);
  return found;
}

/** One spelling for comparing blocks by their source: LF line ends, no white space at the end. */
export function liveSource(source: string): string {
  return source.replace(/\r\n?/g, "\n").trimEnd();
}

/**
 * The source of the live block that a stopped reply was cut off in, or null. A block with a closed
 * copy in the same text is whole.
 */
export function cutOffLiveSource(text: string, pages?: boolean): string | null {
  const fences = findLiveFences(text, pages);
  const last = fences.at(-1);
  if (!last || last.closed) return null;
  const source = liveSource(last.source);
  return fences.some((fence) => fence.closed && liveSource(fence.source) === source) ? null : source;
}
