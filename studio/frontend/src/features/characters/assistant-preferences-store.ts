// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { guardedLocalStorage } from "./preferences-store";
import type { AssistantSettings } from "./types";

// Sampling is left out: a good value depends on the model, which each model's recommendation covers.
export type NewAssistantDefaults = Pick<
  AssistantSettings,
  "webSearch" | "webFetch" | "deepResearch" | "codeTools" | "mcpTools" | "thinking" | "thinkingEffort"
>;

export interface AssistantPreferenceValues {
  starters: boolean;
  modelHint: boolean;
  newDefaults: NewAssistantDefaults;
}

export const ASSISTANT_PREFERENCE_DEFAULTS: AssistantPreferenceValues = {
  starters: true,
  modelHint: true,
  newDefaults: {},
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
      version: 1,
      storage: createJSONStorage(() => guardedLocalStorage),
      partialize: ({ set: _set, reset: _reset, ...prefs }) => prefs,
    },
  ),
);

const NEW_DEFAULT_KEYS = ["webSearch", "webFetch", "deepResearch", "codeTools", "mcpTools", "thinking", "thinkingEffort"] as const;

export function newAssistantSettings(): AssistantSettings {
  const saved: Record<string, unknown> = useAssistantPreferences.getState().newDefaults;
  const picked = Object.fromEntries(NEW_DEFAULT_KEYS.filter((key) => saved[key] !== undefined).map((key) => [key, saved[key]]));
  return { ...(picked as NewAssistantDefaults), emoji: "", starters: [] };
}
