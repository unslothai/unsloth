// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listChatProjects, setChatProjectWorkingFolderPath } from "../api/chat-api";
import type { WorkingFolderSelection } from "../components/working-folder-picker";
import { createChatProject, deleteChatProject } from "../hooks/use-chat-projects";
import { sameFolder } from "../lib/folder-path";
import type { ProjectRecord } from "../types";

export async function projectForFolder(
  selection: WorkingFolderSelection,
): Promise<ProjectRecord> {
  if ("token" in selection) {
    return createChatProject(
      selection.displayName,
      selection.token,
      undefined,
      { reuseExisting: true },
    );
  }
  const existing = (await listChatProjects()).find(
    (project) =>
      project.workingFolder &&
      sameFolder(project.workingFolder, selection.serverPath),
  );
  if (existing) {
    return (existing.workingFolderStatus ?? "ok") === "ok"
      ? existing
      : setChatProjectWorkingFolderPath(existing.id, selection.serverPath);
  }
  const project = await createChatProject(selection.displayName);
  try {
    return await setChatProjectWorkingFolderPath(
      project.id,
      selection.serverPath,
    );
  } catch (error) {
    await deleteChatProject(project.id, { deleteFiles: true }).catch(
      () => undefined,
    );
    throw error;
  }
}
