// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";

import { readFileBlob } from "../../features/browser/file-read-order.ts";
import { isLaterVersion, sandboxFilePath } from "./sandbox-files.ts";

/** Says when a read returned a newer version than the one on screen. */
export const noteLaterVersion = (name: string) =>
  void toast.info(translate("linkMenu.versionNotKept", { name }));

/** The response body, or an error for a non-ok status. A later version in the project folder
 *  is noted, as it was when this read lived in the link menu. */
function asBlob(response: Response, noted?: string): Promise<Blob> {
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  if (noted !== undefined && isLaterVersion(response)) noteLaterVersion(noted);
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
  return readFileBlob(read ?? (() => authFetch(path).then((response) => asBlob(response, file))), path);
}

/** Fetches a backend-served file with the session's credentials. */
export function loadBackendFile(path: string): Promise<Blob> {
  return readFileBlob(() => authFetch(path).then(asBlob));
}
