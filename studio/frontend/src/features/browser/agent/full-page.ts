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
  const { doc, width, documentHeight, scrollY } = initial;
  const height = initial.visibleHeight ?? initial.height;
  const measured =
    initial.ok &&
    doc &&
    dimension(width) &&
    dimension(initial.height) &&
    dimension(height) &&
    height <= initial.height &&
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
  capture: (at: AgentAnswer) => Promise<string | undefined>,
  tile?: number,
  signal?: AbortSignal,
): Promise<PageTiles> {
  signal?.throwIfAborted();
  const initial = await view();
  const { doc, width, height, documentHeight, scrollY, last, step, count } =
    layout(initial, tile);
  // Bound drift against the initial layout so it cannot accumulate across tiles.
  const tolerance = Math.min(8, Math.floor((height - step) / 8));
  const matches = (
    at: AgentAnswer,
    y: number,
  ): at is AgentAnswer & { documentHeight: number; scrollY: number } =>
    at.ok &&
    at.doc === doc &&
    at.width === width &&
    at.height === initial.height &&
    (at.visibleHeight ?? at.height) === height &&
    dimension(at.documentHeight) &&
    at.documentHeight >= height &&
    Math.abs(at.documentHeight - documentHeight) <= tolerance &&
    1 + Math.ceil((at.documentHeight - height) / step) === count &&
    at.scrollX === 0 &&
    at.scrollY !== undefined &&
    Number.isSafeInteger(at.scrollY) &&
    at.scrollY >= 0 &&
    at.scrollY <= at.documentHeight - height &&
    Math.abs(at.scrollY - y) <= tolerance;
  const changed =
    "Incomplete screenshot: the document, viewport or scroll position changed.";
  let measuredHeight = documentHeight;

  const readPosition = async (y: number, target?: number) => {
    const at = target === undefined ? await view() : await view(target, doc);
    if (!matches(at, y) || (y === 0 && at.scrollY !== 0)) {
      throw new Error(changed);
    }
    return at;
  };

  const captureTile = async (index: number) => {
    const y = Math.min((index - 1) * step, last);
    let target = index === count ? measuredHeight - height : y;
    for (let attempt = 0; attempt < 2; attempt++) {
      signal?.throwIfAborted();
      const at = await readPosition(y, target);
      if (index === count && at.scrollY !== at.documentHeight - height) {
        target = at.documentHeight - height;
        continue;
      }
      signal?.throwIfAborted();
      const image = await capture(at);
      signal?.throwIfAborted();
      const after = await readPosition(y);
      // Never relabel an image if its viewport moved during capture.
      target = index === count ? after.documentHeight - height : after.scrollY;
      if (
        image !== undefined &&
        at.scrollY === after.scrollY &&
        at.scrollY === target
      ) {
        measuredHeight = after.documentHeight;
        return { y: at.scrollY, image };
      }
    }
    throw new Error(changed);
  };

  let remaining = MAX_CHARS;
  const tiles: PageTiles["tiles"] = [];
  let restored: boolean;
  signal?.throwIfAborted();
  try {
    for (let index = tile ?? 1; index <= (tile ?? count); index++) {
      const { y, image } = await captureTile(index);
      const previous = tiles.at(-1);
      if (previous && (y <= previous.y || y >= previous.y + height)) {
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
    restored = await view(scrollY, doc).then(
      (at) => matches(at, scrollY),
      () => false,
    );
  }
  if (!restored) {
    throw new Error(
      "Incomplete screenshot: could not restore the original view.",
    );
  }
  signal?.throwIfAborted();
  return { tiles, document_height: measuredHeight, viewport_height: height };
}
