// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";

import { sandboxFilePath } from "./sandbox-files.ts";

/** Fetches a chat-folder file with the session's credentials. */
export function loadSandboxFile(sessionId: string, file: string): Promise<Blob> {
  return authFetch(sandboxFilePath(sessionId, file)).then((response) => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.blob();
  });
}

/** Fetches a backend-served file with the session's credentials. */
export function loadBackendFile(path: string): Promise<Blob> {
  return authFetch(path).then((response) => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.blob();
  });
}
