// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createPanelWidthStore } from "./use-panel-width.ts";

/** The previous fixed 26rem, at a 16px root font size. */
export const CLAW_PANEL_WIDTH_DEFAULT = 416;
/** Below this the segmented tabs clip their labels. */
export const CLAW_PANEL_WIDTH_MIN = 320;
export const CLAW_PANEL_WIDTH_MAX = 720;

const store = createPanelWidthStore({
  key: "claw_panel_width",
  min: CLAW_PANEL_WIDTH_MIN,
  max: CLAW_PANEL_WIDTH_MAX,
  fallback: CLAW_PANEL_WIDTH_DEFAULT,
  // 416 up to a 1600px window, 500 at 1920, 560 from about 2150.
  grow: { viewportFraction: 0.26, max: 560 },
});

export const clampClawPanelWidth = store.clamp;
export const useClawPanelWidth = store.useWidth;
