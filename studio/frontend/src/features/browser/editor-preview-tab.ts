// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type BrowserTab, currentEntry, useBrowserStore } from "./store";

export function toggleEditorPreviewTab(): void {
  const state = useBrowserStore.getState();
  const front = state.tabs.find((tab) => tab.id === state.activeTabId);
  if (state.open && front && isEditorPreviewTab(front)) {
    state.closeTab(front.id, true);
    return;
  }
  state.openInternal("editor");
}

// The page shown now, not openKey: the tab may have navigated away.
export function isEditorPreviewTab(tab: BrowserTab): boolean {
  const entry = currentEntry(tab);
  return entry.kind === "internal" && entry.page === "editor";
}

export function threadOfChatKey(chat: string): string | null {
  const thread = chat.startsWith("single:") ? chat.slice("single:".length) : "";
  return thread && thread !== "new" ? thread : null;
}
