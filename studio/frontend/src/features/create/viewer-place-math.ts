// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MediaViewerPlace } from "../../components/media-viewer-place.ts";

type Box = Pick<DOMRect, "left" | "right" | "bottom" | "width">;

/** Under this width the strip lies below the picture, so the viewer keeps its own places. */
const BESIDE = 704;
/** The strips beside the stage, and the air around the picture. */
const SIDE = 104;
/** From the page's edge to the viewer's thumbnails, whose own padding is narrower than the strip's. */
const RAIL_EDGE = 18;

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
  const half = Math.min(middle - page.left, page.right - middle) - SIDE * scale;
  if (half < 160) return null;
  const width = shown ? dock.width : Math.min(820 * scale, 2 * half);
  return {
    left: Math.round(middle - half),
    right: Math.round(window.width - middle - half),
    pageLeft: Math.round(page.left),
    rail: Math.round(window.width - page.right + RAIL_EDGE * scale),
    bar: {
      left: Math.round(middle - width / 2),
      width: Math.round(width),
      bottom: Math.round(shown ? window.height - dock.bottom + dockPad : 16),
    },
  };
}
