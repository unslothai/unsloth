// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Stacking order of full-viewport fixed surfaces, bottom to top; values are relative, so change them together. */
export const Z_LAYER = {
  OVERLAY_STACK: 9000,
  WINDOW_RESIZE_EDGE: 9050,
  FLOATING_PANEL: 9100,
  FLOATING_PANEL_TOP: 9101,
  STARTUP_SCREEN: 9999,
  TOOLTIP: 999999,
  DRAG_CURSOR_OVERLAY: 1000000,
  WINDOW_BARS: 2147483000,
  ZOOM_POPUP: 2147483001,
} as const;
