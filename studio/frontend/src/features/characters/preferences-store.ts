// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { type StateStorage, createJSONStorage, persist } from "zustand/middleware";
import { DEFAULT_LORE_BUDGET, DEFAULT_SCAN_DEPTH } from "./prompt/defaults";
import type { CharacterPromptOptions } from "./prompt/build";
import type { ReplyOrder } from "./types";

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
export type ChatAvatarStyle = "portrait" | "square" | "circle" | "hidden";
/** What read aloud says of a reply: all of it, without *actions*, or only "quoted" speech. */
export type NarrationMode = "all" | "skipActions" | "dialogue";

export const LORE_SCAN_DEPTH_RANGE = { min: 1, max: 100 } as const;
export const LORE_BUDGET_RANGE = { min: 64, max: 32768 } as const;

export interface CharacterPreferenceValues {
  cardShape: CardShape;
  chatAvatars: ChatAvatarStyle;
  timestamps: boolean;
  /** "{name}, go on" and "Write my reply" in the empty composer. */
  replySuggestions: boolean;
  exampleDialogue: "always" | "never";
  /** Cut a reply back to its last full sentence once it finishes. */
  trimIncomplete: boolean;
  collapseBlankLines: boolean;
  /** For lorebooks that set no scan depth or token budget of their own. */
  loreScanDepth: number;
  loreBudget: number;
  replyOrder: ReplyOrder;
  allowSelfReplies: boolean;
  /** Read each finished character reply aloud, in the speaker's voice. */
  autoNarrate: boolean;
  narration: NarrationMode;
}

export const CHARACTER_PREFERENCE_DEFAULTS: CharacterPreferenceValues = {
  cardShape: "portrait",
  chatAvatars: "portrait",
  timestamps: true,
  replySuggestions: true,
  exampleDialogue: "always",
  trimIncomplete: false,
  collapseBlankLines: false,
  loreScanDepth: DEFAULT_SCAN_DEPTH,
  loreBudget: DEFAULT_LORE_BUDGET,
  replyOrder: "natural",
  allowSelfReplies: false,
  autoNarrate: false,
  narration: "all",
};

interface CharacterPreferences extends CharacterPreferenceValues {
  set: (patch: Partial<CharacterPreferenceValues>) => void;
  reset: () => void;
}

export const useCharacterPreferences = create<CharacterPreferences>()(
  persist(
    (set) => ({
      ...CHARACTER_PREFERENCE_DEFAULTS,
      set: (patch) => set(patch),
      reset: () => set(CHARACTER_PREFERENCE_DEFAULTS),
    }),
    {
      name: "unsloth_character_preferences",
      version: 1,
      storage: createJSONStorage(() => guardedLocalStorage),
      partialize: ({ set: _set, reset: _reset, ...prefs }) => prefs,
      // v0 had a portraits on/off switch.
      migrate: (persisted, version) => {
        const state = (persisted ?? {}) as Partial<CharacterPreferenceValues> & { chatPortraits?: boolean };
        if (version < 1 && state.chatPortraits === false) state.chatAvatars = "hidden";
        delete state.chatPortraits;
        return state as CharacterPreferences;
      },
    },
  ),
);

/** What the prompt builder reads, outside React (the chat runtime builds prompts in plain functions). */
export function characterPromptOptions(): CharacterPromptOptions {
  const prefs = useCharacterPreferences.getState();
  return {
    examples: prefs.exampleDialogue,
    trimIncomplete: prefs.trimIncomplete,
    collapseBlankLines: prefs.collapseBlankLines,
    loreScanDepth: prefs.loreScanDepth,
    loreBudget: prefs.loreBudget,
  };
}
