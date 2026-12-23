// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createPanelWidthStore } from "./use-panel-width.ts";

export const ACTIVITY_SIDEBAR_WIDTH_MIN = 260;

const store = createPanelWidthStore({
  key: "chat_activity_width",
  min: ACTIVITY_SIDEBAR_WIDTH_MIN,
  max: 480,
  fallback: 300,
});

export const clampActivitySidebarWidth = store.clamp;
export const useActivitySidebarWidth = store.useWidth;
