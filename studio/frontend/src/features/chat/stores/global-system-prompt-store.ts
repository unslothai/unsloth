// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";

export const GLOBAL_SYSTEM_PROMPT_KEY = "unsloth_global_system_prompt";

export type GlobalSystemPrompt = { systemPrompt: string; systemVariables: string };

// Hydration (including other windows) and confirmed server writes must not
// enqueue an unconditional PUT of a possibly stale prompt.
let editing = false;
export const isEditingGlobalPrompt = () => editing;

interface GlobalSystemPromptState extends GlobalSystemPrompt {
  setGlobalSystemPrompt: (value: GlobalSystemPrompt) => void;
}

export const useGlobalSystemPromptStore = create<GlobalSystemPromptState>()(
  persist(
    (set) => ({
      systemPrompt: "",
      systemVariables: "",
      setGlobalSystemPrompt: ({ systemPrompt, systemVariables }) => {
        editing = true;
        try {
          set({ systemPrompt, systemVariables });
        } finally {
          editing = false;
        }
      },
    }),
    {
      name: GLOBAL_SYSTEM_PROMPT_KEY,
      partialize: ({ systemPrompt, systemVariables }) => ({
        systemPrompt,
        systemVariables,
      }),
      merge: (persisted, current) => {
        const saved = persisted as Partial<GlobalSystemPrompt> | undefined;
        return {
          ...current,
          systemPrompt:
            typeof saved?.systemPrompt === "string" ? saved.systemPrompt : "",
          systemVariables:
            typeof saved?.systemVariables === "string"
              ? saved.systemVariables
              : "",
        };
      },
    },
  ),
);

syncAcrossWindows(useGlobalSystemPromptStore);
