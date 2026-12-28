// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useIsAccountOwner } from "@/features/auth";
import {
  type NativeDocumentFolderSelection,
  pickNativeDocumentFolder,
  pickNativeWorkingFolder,
  useNativePathLeases,
} from "@/features/native-intents";
import { isTauri } from "@/lib/api-base";
import { folderName } from "../lib/folder-path";

export type ServerFolderSelection = { serverPath: string; displayName: string };
export type WorkingFolderSelection =
  | NativeDocumentFolderSelection
  | ServerFolderSelection;
export type DesktopFolderPick = () => Promise<WorkingFolderSelection | null>;

async function pickFolderPath(): Promise<ServerFolderSelection | null> {
  const serverPath = await pickNativeWorkingFolder();
  return serverPath ? { serverPath, displayName: folderName(serverPath) } : null;
}

/** The OS folder dialog. Unsloth started outside the app cannot check a grant, so it gets the path and decides. */
export function useDesktopFolderPick(): DesktopFolderPick | null {
  const isOwner = useIsAccountOwner();
  const { supported, byPath } = useNativePathLeases();
  if (!isTauri || !isOwner) return null;
  if (supported) return pickNativeDocumentFolder;
  return byPath ? pickFolderPath : null;
}
