// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

export const MINI_PLAYER_KEY = "unsloth_mini_player";

export const useMiniPlayerStore = create<{
  shown: boolean;
  setShown: (shown: boolean) => void;
}>()(
  persist(
    (set) => ({ shown: true, setShown: (shown) => set({ shown }) }),
    { name: MINI_PLAYER_KEY },
  ),
);
