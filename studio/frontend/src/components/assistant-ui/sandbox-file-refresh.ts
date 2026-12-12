// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The relative store import keeps this module loadable in node tests, which resolve
// neither the @/ alias nor a component barrel.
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
  const isOpen = (openKey: string) =>
    useBrowserStore.getState().tabs.some((tab) => tab.openKey === openKey);

  // HTML files open under an `html:`-prefixed key, so a preview tab and a source tab can coexist.
  const keysFor = () =>
    [
      `file:sandbox:${sessionId}:${file}`,
      `file:html:sandbox:${sessionId}:${file}`,
    ].filter(isOpen);

  if (keysFor().length === 0) return;
  loadSandboxFile(sessionId, file)
    .then((blob) => {
      // Re-checked at apply time: a tab opened while the fetch was in flight still gets the new bytes.
      for (const openKey of keysFor()) useBrowserStore.getState().refreshFile(openKey, blob);
    })
    .catch((error) => {
      // Gone or unreadable: keep the tab's last good bytes.
      console.debug("[Unsloth Studio] sandbox file refresh failed:", error);
    });
}
