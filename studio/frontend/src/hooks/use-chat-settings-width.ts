// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createPanelWidthStore } from "./use-panel-width.ts";

/** Fits slider+pill */
export const CHAT_SETTINGS_WIDTH_MIN = 224;
export const CHAT_SETTINGS_WIDTH_MAX = 560;

const store = createPanelWidthStore({
  key: "chat_settings_width",
  min: CHAT_SETTINGS_WIDTH_MIN,
  max: CHAT_SETTINGS_WIDTH_MAX,
  share: 0.26,
});

export const clampChatSettingsWidth = store.clamp;
export const useChatSettingsWidth = store.useWidth;

export const CHAT_SETTINGS_POPOVER_MIN = 300;

const popover = createPanelWidthStore({
  key: "unsloth_run_settings_popover_width",
  min: CHAT_SETTINGS_POPOVER_MIN,
  max: 640,
  share: 0.26,
  maxViewportFraction: 1,
});

export const clampChatSettingsPopoverWidth = popover.clamp;
export const useChatSettingsPopoverWidth = popover.useWidth;
