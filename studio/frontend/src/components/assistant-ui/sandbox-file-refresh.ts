// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The relative store import keeps this module loadable in node tests, which resolve
// neither the @/ alias nor a component barrel.
import {
  isLatestRefreshToken,
  nextRefreshToken,
  openKeyEpoch,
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
 * A key opened after the claim read the file after this fetch did, so its epoch check
 * drops this fetch for that key and the open's fresh bytes win.
 */
export function refreshSandboxFileTabs(sessionId: string, file: string): void {
  try {
    const isOpen = (openKey: string) =>
      useBrowserStore.getState().tabs.some((tab) => tab.openKey === openKey);

    // HTML files open under an `html:`-prefixed key, so a preview tab and a source tab can coexist.
    const keysFor = () =>
      [
        `file:sandbox:${sessionId}:${file}`,
        `file:html:sandbox:${sessionId}:${file}`,
      ].filter(isOpen);

    // Snapshot the open keys and their epochs at claim time; the epochs decide at landing
    // which keys were opened after this fetch and keep the bytes their own open read.
    const keysAtClaim = keysFor();
    if (keysAtClaim.length === 0) return;
    const epochsAtClaim = new Map(keysAtClaim.map((openKey) => [openKey, openKeyEpoch(openKey)]));

    // Same scope a manual Reload derives from the tab's openKey, so the two order together.
    const scope = `sandbox:${sessionId}:${file}`;
    const token = nextRefreshToken(scope);
    loadSandboxFile(sessionId, file)
      .then((blob) => {
        if (!isLatestRefreshToken(scope, token)) return;
        // Re-checked at apply time, so only tabs still showing the file are touched; a key
        // opened after the claim (its epoch moved, or it was not open at all) is skipped.
        for (const openKey of keysFor()) {
          if (openKeyEpoch(openKey) !== epochsAtClaim.get(openKey)) continue;
          useBrowserStore.getState().refreshFile(openKey, blob);
        }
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
