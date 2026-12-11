// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type BrowserTab, currentEntry, useBrowserStore } from "./store";

/** Brings the chat's editor preview tab to the front, or closes it when it already is. */
export function toggleEditorPreviewTab(): void {
  const state = useBrowserStore.getState();
  const front = state.tabs.find((tab) => tab.id === state.activeTabId);
  if (state.open && front && isEditorPreviewTab(front)) {
    state.closeTab(front.id);
    return;
  }
  state.openInternal("editor");
}

/** Showing the editor preview now, not just opened for it: the tab may have moved on to a page. */
export function isEditorPreviewTab(tab: BrowserTab): boolean {
  const entry = currentEntry(tab);
  return entry.kind === "internal" && entry.page === "editor";
}

/** The saved thread a tab's chat key names (`chatKeyOfThread`); hosted viewports are looked up by it. */
export function threadOfChatKey(chat: string): string | null {
  const thread = chat.startsWith("single:") ? chat.slice("single:".length) : "";
  return thread && thread !== "new" ? thread : null;
}
