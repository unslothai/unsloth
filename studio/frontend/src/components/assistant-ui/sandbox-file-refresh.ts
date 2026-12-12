// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useBrowserStore } from "../../features/browser/store.ts";

import { loadSandboxFile } from "./sandbox-file-load.ts";

/**
 * Re-reads a chat-folder file into every browser tab showing it, when one is open.
 *
 * A tab holds the bytes from when it was opened; a tool result naming the file means
 * the disk has moved on. Silent: no panel focus, no toast. A file that is gone or
 * fails to load leaves the tab on its last good bytes.
 */
export function refreshSandboxFileTabs(sessionId: string, file: string): void {
  const openKey = `file:sandbox:${sessionId}:${file}`;
  if (!useBrowserStore.getState().tabs.some((tab) => tab.openKey === openKey)) return;
  loadSandboxFile(sessionId, file)
    .then((blob) => useBrowserStore.getState().refreshFile(openKey, blob))
    .catch(() => {
      // Gone or unreadable: keep the tab's last good bytes.
    });
}
