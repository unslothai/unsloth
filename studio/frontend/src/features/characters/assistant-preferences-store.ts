// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { guardedLocalStorage } from "./guarded-storage";

export interface AssistantPreferenceValues {
  starters: boolean;
  modelHint: boolean;
  /** New chat opens a chat with this assistant; null is a plain chat. */
  defaultAssistantId: string | null;
}

export const ASSISTANT_PREFERENCE_DEFAULTS: AssistantPreferenceValues = {
  starters: true,
  modelHint: true,
  defaultAssistantId: null,
};

interface AssistantPreferences extends AssistantPreferenceValues {
  set: (patch: Partial<AssistantPreferenceValues>) => void;
  reset: () => void;
}

export const useAssistantPreferences = create<AssistantPreferences>()(
  persist(
    (set) => ({
      ...ASSISTANT_PREFERENCE_DEFAULTS,
      set: (patch) => set(patch),
      reset: () => set(ASSISTANT_PREFERENCE_DEFAULTS),
    }),
    {
      name: "unsloth_assistant_preferences",
      version: 2,
      storage: createJSONStorage(() => guardedLocalStorage),
      partialize: ({ set: _set, reset: _reset, ...prefs }) => prefs,
      // v1 kept tool defaults for new assistants; templates cover that now.
      migrate: (persisted) => {
        const state = { ...(persisted as Record<string, unknown>) };
        delete state.newDefaults;
        return state as unknown as AssistantPreferences;
      },
    },
  ),
);
