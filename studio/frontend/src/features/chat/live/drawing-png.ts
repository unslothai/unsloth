// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Drawings in HTML and PDF exports. Loaded only for a chat that has some.

import type { LiveFence } from "../artifacts/html-fences.ts";
import { endedEarlyInPart } from "../utils/continuation.ts";
import { stillPicture } from "./drawing-picture.ts";
import { readDrawing } from "./drawing-svg.ts";
import { liveColors } from "./live-colors.ts";
import { cutOffLiveSource, findLiveFences, liveSource } from "./live-fences.ts";
import { liveNames } from "./live-names.ts";
import { liveTitle } from "./live-text.ts";

/** An export shows a picture at its size in pixels. */
const MAX_WIDTH = 800;
const PNG = "data:image/png;base64,";

type Part = { type: string; text?: unknown };

/** The still version in light colours on white, or null where there is none or it is too large. */
async function drawingPng(source: string, maxBytes: number): Promise<string | null> {
  const drawing = readDrawing(source);
  if (typeof drawing === "string") return null;
  const width = Math.min(drawing.width, MAX_WIDTH);
  const png = await stillPicture(drawing, liveColors().white, width, { file: true }).catch(() => "");
  return png.startsWith(PNG) && (png.length - PNG.length) * 0.75 <= maxBytes ? png : null;
}

/** The picture in place of the block, as a paragraph of its own in the same list item or quote. */
function pictureMarkdown(text: string, fence: LiveFence & { start: number }, png: string): string {
  const before = text.slice(text.lastIndexOf("\n", fence.start - 1) + 1, fence.start);
  const inside = before.replace(/[^\s>]/g, " ");
  const alt = liveTitle(fence, liveNames()).replace(/[\\[\]]/g, "\\$&");
  // Right after a list marker there is nothing to stand apart from.
  return `${before === inside ? `\n${inside}` : ""}![${alt}](${png})\n${inside}`;
}

/** The content of a saved live reply with its finished drawings as pictures. The others stay code. */
export async function withDrawingPictures(
  parts: readonly Part[],
  metadata: unknown,
  maxBytes: number,
): Promise<Part[]> {
  return Promise.all(
    parts.map(async (part, index) => {
      if (part?.type !== "text" || typeof part.text !== "string") return part;
      const { text } = part;
      const cutOff = endedEarlyInPart({ metadata: { custom: metadata }, parts }, index) ? cutOffLiveSource(text) : null;
      let out = "";
      let at = 0;
      for (const fence of findLiveFences(text)) {
        if (fence.kind !== "drawing" || cutOff === liveSource(fence.source)) continue;
        const png = await drawingPng(fence.source, maxBytes);
        if (!png) continue;
        out += text.slice(at, fence.start) + pictureMarkdown(text, fence, png);
        at = fence.end;
      }
      return { ...part, text: out + text.slice(at) };
    }),
  );
}
