// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { EditedFile } from "../lib/chat-edits";

/** `session` is the sandbox folder the edits ran in: the project's, or the chat's own. */
export const useEditsStore = create<{ files: EditedFile[]; session: string }>(
  () => ({ files: [], session: "" }),
);

export function useChatEdits(): EditedFile[] {
  return useEditsStore((state) => state.files);
}

export function useHasChatEdits(): boolean {
  return useEditsStore((state) => state.files.length > 0);
}
