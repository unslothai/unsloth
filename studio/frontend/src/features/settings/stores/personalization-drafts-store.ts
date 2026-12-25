// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Memory only: unsaved text must survive closing Settings, never reach another account.

import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT, AUTH_SESSION_MARK_KEY } from "@/features/auth";
import type { SystemPromptEditorValue } from "@/features/chat";

export type MemoryDraft = { kind: "new" | "edit"; key: string; value: string };

// `base`: the saved text this started from, null once a newer one is shown beside it.
export type InstructionsDraft = { text: string; base: string | null };

interface PersonalizationDrafts {
  instructions: InstructionsDraft | null;
  systemPrompt: string | null;
  systemPromptEditor: Partial<SystemPromptEditorValue> | null;
  // By project id ("" is Personal); the last draft is the one on screen.
  memories: Record<string, MemoryDraft[]>;
}

const NO_DRAFTS: PersonalizationDrafts = {
  instructions: null,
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
  // Another tab signing out reaches this one only as a storage event.
  window.addEventListener("storage", ({ key, newValue }) => {
    if ((key === AUTH_SESSION_MARK_KEY || key === null) && newValue === null) clear();
  });
}
