// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export const useRunSettingsDock = create<{ slot: HTMLElement | null }>(() => ({
  slot: null,
}));

/** Run settings owns the instructions editor; others ask it to open. */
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
