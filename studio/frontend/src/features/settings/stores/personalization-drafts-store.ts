// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Memory only, for account privacy.

import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT, AUTH_SESSION_MARK_KEY } from "@/features/auth";
import type { SystemPromptEditorValue } from "@/features/chat";

export type MemoryDraft = { kind: "new" | "edit"; key: string; value: string };

export type InstructionsDraft = { text: string; base: string | null };

interface PersonalizationDrafts {
  instructions: InstructionsDraft | null;
  promptBase: SystemPromptEditorValue | null;
  promptSaving: SystemPromptEditorValue | null;
  promptConflict: boolean;
  systemPrompt: string | null;
  systemPromptEditor: Partial<SystemPromptEditorValue> | null;
  // Key "" is Personal; last draft shown.
  memories: Record<string, MemoryDraft[]>;
}

const NO_DRAFTS: PersonalizationDrafts = {
  instructions: null,
  promptBase: null,
  promptSaving: null,
  promptConflict: false,
  systemPrompt: null,
  systemPromptEditor: null,
  memories: {},
};

export const usePersonalizationDraftsStore = create<PersonalizationDrafts>(
  () => NO_DRAFTS,
);

export function updateMemoryDrafts(
  scope: string,
  update: (drafts: MemoryDraft[]) => MemoryDraft[],
): void {
  usePersonalizationDraftsStore.setState(({ memories }) => {
    const { [scope]: current = [], ...others } = memories;
    const next = update(current);
    return { memories: next.length > 0 ? { ...others, [scope]: next } : others };
  });
}

if (typeof window !== "undefined") {
  const clear = () => usePersonalizationDraftsStore.setState(NO_DRAFTS);
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, clear);
  window.addEventListener("storage", ({ key, newValue }) => {
    if ((key === AUTH_SESSION_MARK_KEY || key === null) && newValue === null) clear();
  });
}
