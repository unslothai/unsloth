// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { EditedFile } from "../lib/chat-edits";

export const useEditsStore = create<{ files: EditedFile[]; session: string; folder?: number }>(
  () => ({ files: [], session: "" }),
);

export function useChatEdits(): EditedFile[] {
  return useEditsStore((state) => state.files);
}

export function useHasChatEdits(): boolean {
  return useEditsStore((state) => state.files.length > 0);
}
