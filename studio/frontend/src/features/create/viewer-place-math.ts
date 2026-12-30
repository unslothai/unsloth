// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { MediaViewerPlace } from "../../components/media-viewer-place.ts";

const PHONE = 640;
const NARROW = 704;
const ARROW = 68;
const RAIL_EDGE = 18;
const RAIL_WIDTH = 80;
const BAR_MAX = 664;
const BAR_BOTTOM = 16;

export function viewerPlace(width: number, scale = 1): MediaViewerPlace | null {
  if (width < Math.max(PHONE, NARROW * scale)) {
    return null;
  }
  const beside = (RAIL_EDGE + RAIL_WIDTH) * scale;
  const bar = Math.min(BAR_MAX * scale, width - 2 * beside);
  return {
    side: Math.round(beside + ARROW * scale),
    rail: Math.round(RAIL_EDGE * scale),
    arrow: Math.round(beside),
    bar: {
      left: Math.round((width - bar) / 2),
      width: Math.round(bar),
      bottom: Math.round(BAR_BOTTOM * scale),
    },
  };
}
