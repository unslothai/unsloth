// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  type StateStorage,
  createJSONStorage,
  persist,
} from "zustand/middleware";

// localStorage can throw (private browsing) and zustand's persist write is unguarded.
const guardedLocalStorage: StateStorage = {
  getItem: (name) => {
    try {
      return window.localStorage.getItem(name);
    } catch {
      return null;
    }
  },
  setItem: (name, value) => {
    try {
      window.localStorage.setItem(name, value);
    } catch {
      // stays in memory for this session
    }
  },
  removeItem: (name) => {
    try {
      window.localStorage.removeItem(name);
    } catch {
      // ignore
    }
  },
};

export type CardShape = "portrait" | "square";

interface CharacterPreferences {
  cardShape: CardShape;
  /** Portraits beside each turn in a character chat. */
  chatPortraits: boolean;
  /** "{name}, go on" and "Write my reply" in the empty composer. */
  replySuggestions: boolean;
  set: (patch: Partial<Omit<CharacterPreferences, "set">>) => void;
}

export const useCharacterPreferences = create<CharacterPreferences>()(
  persist(
    (set) => ({
      cardShape: "portrait",
      chatPortraits: true,
      replySuggestions: true,
      set: (patch) => set(patch),
    }),
    {
      name: "unsloth_character_preferences",
      storage: createJSONStorage(() => guardedLocalStorage),
      partialize: ({ set: _set, ...prefs }) => prefs,
    },
  ),
);
