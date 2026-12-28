// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CSSProperties } from "react";
import { useUiSpaceScale } from "./use-ui-space-scale";
import { createPanelWidthStore } from "./use-panel-width.ts";

export const MEDIA_RAIL_WIDTH_MIN = 264;
const MEDIA_RAIL_WIDTH_DEFAULT = 336;
export const MEDIA_RAIL_WIDTH_MAX = 760;

const stores = {
  images: createPanelWidthStore({
    key: "images_rail_width",
    min: MEDIA_RAIL_WIDTH_MIN,
    max: MEDIA_RAIL_WIDTH_MAX,
    fallback: MEDIA_RAIL_WIDTH_DEFAULT,
    maxViewportFraction: 0.6,
  }),
  video: createPanelWidthStore({
    key: "video_rail_width",
    min: MEDIA_RAIL_WIDTH_MIN,
    max: MEDIA_RAIL_WIDTH_MAX,
    fallback: MEDIA_RAIL_WIDTH_DEFAULT,
    maxViewportFraction: 0.6,
  }),
  audio: createPanelWidthStore({
    key: "audio_rail_width",
    min: MEDIA_RAIL_WIDTH_MIN,
    max: MEDIA_RAIL_WIDTH_MAX,
    fallback: MEDIA_RAIL_WIDTH_DEFAULT,
    maxViewportFraction: 0.6,
  }),
};

export type MediaRailKind = keyof typeof stores;

export const MEDIA_RAIL_ROOT_ATTR = "data-media-rail-root";

export function useMediaRailWidth(kind: MediaRailKind) {
  const store = stores[kind];
  const rail = store.useWidth();
  const scale = useUiSpaceScale();
  return {
    ...rail,
    scale,
    clamp: store.clamp,
    rootStyle: { "--media-rail-width": `${rail.width * scale}px` } as CSSProperties,
  };
}
