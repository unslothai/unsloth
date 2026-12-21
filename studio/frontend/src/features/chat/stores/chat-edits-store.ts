// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { EditedFile } from "../lib/chat-edits";

/** Files the shown chat's edit calls changed in its project folder; empty outside a project. */
export const useEditsStore = create<{ files: EditedFile[] }>(() => ({
  files: [],
}));

export function useChatEdits(): EditedFile[] {
  return useEditsStore((state) => state.files);
}

export function useHasChatEdits(): boolean {
  return useEditsStore((state) => state.files.length > 0);
}
