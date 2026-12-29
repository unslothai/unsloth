// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The relative store import keeps this module loadable in node tests, which resolve
// neither the @/ alias nor a component barrel.
import { fileReadId } from "../../features/browser/file-read-order.ts";
import {
  fileRefetcher,
  isLatestRefreshToken,
  nextRefreshToken,
  useBrowserStore,
} from "../../features/browser/store.ts";

import { loadSandboxFile } from "./sandbox-file-load.ts";

/**
 * Re-reads a chat-folder file into every browser tab showing it, when one is open.
 *
 * A tab holds the bytes from when it was opened; a tool result naming the file means
 * the disk has moved on. Silent: no panel focus, no toast. A file that is gone or
 * fails to load leaves the tab on its last good bytes. Two rapid edits to one file can
 * have fetches in flight at once; the token drops the stale one so the newest bytes win.
 * The store checks read order per tab, including any intervening re-click.
 */
export function refreshSandboxFileTabs(sessionId: string, file: string): void {
  try {
    const isOpen = (openKey: string) =>
      useBrowserStore.getState().tabs.some((tab) => tab.openKey === openKey);

    // HTML files open under an `html:`-prefixed key, so a preview tab and a source tab can coexist.
    const keys = [
      `file:sandbox:${sessionId}:${file}`,
      `file:html:sandbox:${sessionId}:${file}`,
    ];
    // Check both views again when the read lands. An earlier open may still be in flight.
    const openKeys = keys.filter(isOpen);
    if (!openKeys.length) return;

    // Same scope a manual Reload derives from the tab's openKey, so the two order together.
    const scope = `sandbox:${sessionId}:${file}`;
    const token = nextRefreshToken(scope);
    // Project readers can reach files deeper than the sandbox endpoint allows.
    // Read once for both views, ignoring readers retained only for Back history.
    const refetch = openKeys.map(fileRefetcher).find(Boolean);
    const request = refetch ? refetch() : loadSandboxFile(sessionId, file);
    const readId = fileReadId(request) ?? token;
    request
      .then((blob) => {
        if (!isLatestRefreshToken(scope, token)) return;
        return Promise.all(keys.map((key) => useBrowserStore.getState().refreshFile(key, blob, readId)));
      })
      .catch((error) => {
        // Gone or unreadable: keep the tab's last good bytes.
        console.debug("[sandbox-file-refresh] sandbox file refresh failed:", error);
      });
  } catch (error) {
    // A refresh bug must not break the tool-result handling that calls this.
    console.debug("[sandbox-file-refresh] sandbox file refresh setup failed:", error);
  }
}
