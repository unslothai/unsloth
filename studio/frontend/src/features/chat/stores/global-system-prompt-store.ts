// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";

export const GLOBAL_SYSTEM_PROMPT_KEY = "unsloth_global_system_prompt";

type GlobalSystemPrompt = { systemPrompt: string; systemVariables: string };

interface GlobalSystemPromptState extends GlobalSystemPrompt {
  setGlobalSystemPrompt: (value: GlobalSystemPrompt) => void;
}

/** Sent with every model, before the chat's own system prompt. Prompt text is content, so like
 *  per-model prompts it stays in this browser and an account switch clears it. */
export const useGlobalSystemPromptStore = create<GlobalSystemPromptState>()(
  persist(
    (set) => ({
      systemPrompt: "",
      systemVariables: "",
      setGlobalSystemPrompt: ({ systemPrompt, systemVariables }) =>
        set({ systemPrompt, systemVariables }),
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
