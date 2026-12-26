// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export const useRunSettingsDock = create<{ slot: HTMLElement | null }>(() => ({
  slot: null,
}));

export const useInstructionsRequest = create<{ asked: boolean }>(() => ({
  asked: false,
}));

export function claimRunSettingsDock(slot: HTMLElement): () => void {
  useRunSettingsDock.setState({ slot });
  return () => {
    if (useRunSettingsDock.getState().slot === slot)
      useRunSettingsDock.setState({ slot: null });
  };
}

/**
 * Where Run settings goes: the side panel's slot, or null for its own column. A new place rebuilds the
 * whole panel, so while it is closed it stays put: opening or closing the side panel must not pay for
 * settings nobody sees. It still leaves a slot that is gone.
 */
export function runSettingsPlace<T>(
  open: boolean,
  placed: T | null,
  slot: T | null,
): T | null {
  return open || placed === slot ? slot : null;
}
