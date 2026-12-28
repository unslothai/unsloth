// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import { useSyncExternalStore } from "react";
import { createChatProject } from "../hooks/use-chat-projects";
import type {
  DesktopFolderPick,
  WorkingFolderSelection,
} from "../hooks/use-desktop-folder-pick";
import type { ProjectRecord } from "../types";

let opening = false;
const openingListeners = new Set<() => void>();

function setOpening(value: boolean): void {
  opening = value;
  openingListeners.forEach((listener) => listener());
}

export function useOpeningFolder(): boolean {
  return useSyncExternalStore(
    (listener) => {
      openingListeners.add(listener);
      return () => openingListeners.delete(listener);
    },
    () => opening,
  );
}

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

export async function openFolderAsProject(
  pickFolder: DesktopFolderPick,
): Promise<ProjectRecord | null> {
  if (opening) return null;
  setOpening(true);
  try {
    const selected = await pickFolder();
    if (!selected) return null;
    return await projectForFolder(selected);
  } catch (error) {
    toast.error("Could not open folder", {
      description: error instanceof Error ? error.message : String(error),
    });
    return null;
  } finally {
    setOpening(false);
  }
}
