// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

/** Where the run settings dock while the side panel is open beside the chat: between the two, not past the panel. */
export const useRunSettingsDock = create<{ slot: HTMLElement | null }>(() => ({
  slot: null,
}));

export function claimRunSettingsDock(slot: HTMLElement): () => void {
  useRunSettingsDock.setState({ slot });
  return () => {
    if (useRunSettingsDock.getState().slot === slot)
      useRunSettingsDock.setState({ slot: null });
  };
}
