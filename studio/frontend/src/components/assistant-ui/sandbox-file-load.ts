// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";

import { readFileBlob } from "../../features/browser/file-read-order.ts";
import { sandboxFilePath } from "./sandbox-files.ts";

/** The response body, or an error for a non-ok status. */
function asBlob(response: Response): Promise<Blob> {
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.blob();
}

/** Fetches a chat-folder file with the session's credentials. */
export function loadSandboxFile(
  sessionId: string,
  file: string,
  read?: () => Promise<Blob>,
): Promise<Blob> {
  const path = sandboxFilePath(sessionId, file);
  // Project reads use a different endpoint but share the same tab and read order.
  return readFileBlob(read ?? (() => authFetch(path).then(asBlob)), path);
}

/** Fetches a backend-served file with the session's credentials. */
export function loadBackendFile(path: string): Promise<Blob> {
  return readFileBlob(() => authFetch(path).then(asBlob));
}
