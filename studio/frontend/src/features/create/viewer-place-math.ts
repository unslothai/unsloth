// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MediaViewerPlace } from "../../components/media-viewer-place.ts";

type Box = Pick<DOMRect, "left" | "right" | "bottom" | "width">;

/** Under this width the strip lies below the picture, so the viewer keeps its own places. */
const BESIDE = 704;
/** An arrow beside the picture, with the air on both sides of it. */
const ARROW = 68;
/** From the page's edge to the viewer's thumbnails, whose own padding is narrower than the strip's. */
const RAIL_EDGE = 18;
const RAIL_WIDTH = 80;
/** The one-line prompt for edits and the air above it. */
const BAR_HEIGHT = 64;

export function viewerPlace(
  page: Box,
  dock: Box,
  dockPad: number,
  window: { width: number; height: number },
  scale = 1,
): MediaViewerPlace | null {
  if (page.width < BESIDE * scale || window.width < 640) return null;
  const shown = dock.width > 0;
  const middle = shown
    ? (dock.left + dock.right) / 2
    : (page.left + page.right) / 2;
  const width = shown ? dock.width : Math.min(820 * scale, page.width - 208 * scale);
  const rail = window.width - page.right + RAIL_EDGE * scale;
  const bottom = shown ? window.height - dock.bottom + dockPad : 16;
  const meets = middle + width / 2 > window.width - rail - RAIL_WIDTH * scale;
  return {
    left: Math.round(ARROW * scale),
    right: Math.round(rail + (RAIL_WIDTH + ARROW) * scale),
    middle: Math.round(middle),
    rail: Math.round(rail),
    railBottom: meets ? Math.round(bottom + BAR_HEIGHT * scale) : 0,
    bar: {
      left: Math.round(middle - width / 2),
      width: Math.round(width),
      bottom: Math.round(bottom),
    },
  };
}
