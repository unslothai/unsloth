// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Code, Nodes } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { mathFromMarkdown } from "mdast-util-math";
import { gfm } from "micromark-extension-gfm";
import { math } from "micromark-extension-math";
import { type LiveFence, liveFence } from "../artifacts/html-fences.ts";
import { closeLiveBlocks } from "./live-closing.ts";
import { mayHoldLive } from "./live-word.ts";

export type FoundLiveFence = LiveFence & { start: number; end: number; closed: boolean };

const FENCE_RUN_RE = /^(?:`{3,}|~{3,})/;

export function liveFenceOf(node: Code, pages?: boolean): LiveFence | null {
  return liveFence([node.lang, node.meta].filter(Boolean).join(" "), node.value, pages);
}

function hasClosingLine(text: string, start: number, end: number): boolean {
  const run = FENCE_RUN_RE.exec(text.slice(start, end))?.[0];
  const lastBreak = text.slice(start, end).search(/[\r\n][^\r\n]*$/);
  if (!run || lastBreak === -1) return false;
  const lineStart = Math.max(text.lastIndexOf("\n", start - 1), text.lastIndexOf("\r", start - 1)) + 1;
  const quotes = text.slice(lineStart, start).split(">").length - 1;
  const close = new RegExp(`^(?:[\\t ]*>){${quotes}}[\\t ]*\\${run[0]}{${run.length},}[\\t ]*$`);
  return close.test(text.slice(start + lastBreak + 1, end));
}

/** `start` and `end` count in closeLiveBlocks(reply). */
export function findLiveFences(reply: string, pages?: boolean): FoundLiveFence[] {
  if (!mayHoldLive(reply)) return [];
  const text = closeLiveBlocks(reply);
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

export function liveSource(source: string): string {
  return source.replace(/\r\n?/g, "\n").trimEnd();
}

export function cutOffLiveSource(text: string, pages?: boolean): string | null {
  const fences = findLiveFences(text, pages);
  const last = fences.at(-1);
  if (!last || last.closed) return null;
  const source = liveSource(last.source);
  return fences.some((fence) => fence.closed && liveSource(fence.source) === source) ? null : source;
}
