// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { AgentAnswer } from "./page-agent";

// Matches MAX_MODEL_IMAGES and MAX_TOTAL_MCP_IMAGE_CHARS in chat/api/mcp-images.ts.
const MAX_TILES = 4;
const MAX_CHARS = 12_000_000;

// The panel sends these field names to browser_agent._with_page_tiles.
export type PageTiles = {
  document_height: number;
  viewport_height: number;
  tiles: { y: number; image: string }[];
};

type View = (top?: number, doc?: string) => Promise<AgentAnswer>;

const dimension = (n: number | undefined): n is number =>
  n !== undefined && Number.isSafeInteger(n) && n >= 2 && n <= 100_000_000;

function layout(initial: AgentAnswer, tile?: number) {
  const { doc, width, height, documentHeight, scrollY } = initial;
  const measured =
    initial.ok &&
    doc &&
    dimension(width) &&
    dimension(height) &&
    dimension(documentHeight);
  if (
    !measured ||
    documentHeight < height ||
    initial.scrollX !== 0 ||
    scrollY === undefined ||
    !Number.isSafeInteger(scrollY) ||
    scrollY < 0 ||
    scrollY > documentHeight - height
  ) {
    throw new Error(
      "Cannot measure the full vertical document. Use a viewport screenshot for wide pages or scrolling panels.",
    );
  }
  const last = documentHeight - height;
  const step = height - Math.ceil(height / 8);
  const count = 1 + Math.ceil(last / step);
  const supported =
    tile === undefined
      ? count <= MAX_TILES
      : Number.isSafeInteger(tile) && tile >= 1 && tile <= count;
  if (!supported) {
    throw new Error(
      `This page needs ${count} tiles. Request full_page with a tile number from 1 to ${count}.`,
    );
  }
  return { doc, width, height, documentHeight, scrollY, last, step, count };
}

/** One document, one viewport size. Never describe a partial set of tiles as a full page. */
export async function captureFullPage(
  view: View,
  capture: (at: AgentAnswer) => Promise<string>,
  tile?: number,
  signal?: AbortSignal,
): Promise<PageTiles> {
  signal?.throwIfAborted();
  const initial = await view();
  const { doc, width, height, documentHeight, scrollY, last, step, count } =
    layout(initial, tile);
  const matches = (at: AgentAnswer, y: number) =>
    at.ok &&
    at.doc === doc &&
    at.width === width &&
    at.height === height &&
    at.documentHeight === documentHeight &&
    at.scrollX === 0 &&
    at.scrollY === y;
  const changed =
    "Incomplete screenshot: the document, viewport or scroll position changed.";
  let remaining = MAX_CHARS;
  const tiles: PageTiles["tiles"] = [];
  let moved = false;
  let restored = true;
  try {
    for (let index = tile ?? 1; index <= (tile ?? count); index++) {
      signal?.throwIfAborted();
      const y = Math.min((index - 1) * step, last);
      moved ||= y !== scrollY;
      const at = await view(y, doc);
      if (!matches(at, y)) {
        throw new Error(changed);
      }
      signal?.throwIfAborted();
      const image = await capture(at);
      signal?.throwIfAborted();
      if (!matches(await view(), y)) {
        throw new Error(changed);
      }
      remaining -= image.length;
      if (remaining < 0) {
        throw new Error(
          "Full-page images exceed the size limit. Request a single tile.",
        );
      }
      tiles.push({ y, image });
    }
  } finally {
    // The page agent refuses to scroll a replacement document, even at the same URL.
    if (moved) {
      restored = await view(scrollY, doc).then(
        (at) => matches(at, scrollY),
        () => false,
      );
    }
  }
  if (!restored) {
    throw new Error(
      "Incomplete screenshot: could not restore the original view.",
    );
  }
  signal?.throwIfAborted();
  return { tiles, document_height: documentHeight, viewport_height: height };
}
