// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createChatProject } from "../hooks/use-chat-projects";
import type { WorkingFolderSelection } from "../hooks/use-desktop-folder-pick";
import type { ProjectRecord } from "../types";

/** The project that already uses the folder, or a new one. */
export function projectForFolder(
  selection: WorkingFolderSelection,
): Promise<ProjectRecord> {
  const byPath = "serverPath" in selection;
  return createChatProject(
    selection.displayName,
    byPath ? undefined : selection.token,
    undefined,
    {
      reuseExisting: true,
      serverPath: byPath ? selection.serverPath : undefined,
    },
  );
}
