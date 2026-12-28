// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { libraryFileType } from "@/features/library/file-name";
import { projectFolder } from "../hooks/use-chat-projects";
import { splitProjectPath, withProjectPlace } from "../utils/project-files";
import { readProjectFile } from "./chat-api";

async function projectFile(projectId: string, path: string): Promise<File> {
  const { folder, sessionId } = projectFolder(projectId);
  const blob = await readProjectFile(projectId, path, folder);
  const { name } = splitProjectPath(path);
  const file = new File([blob], name, { type: libraryFileType(name, blob.type) });
  return withProjectPlace(file, { sessionId, file: path });
}

type PaneFileTarget = { attach: (file: File) => Promise<boolean> };
export const paneFileTargets = new Map<string, PaneFileTarget>();

export function capturePaneFileTarget(chat: string) {
  const target = paneFileTargets.get(chat);
  if (!target) return;
  return async (file: File) => paneFileTargets.get(chat) === target && target.attach(file);
}

type Loading = { loading: number; failed: number };
const NONE: Loading = { loading: 0, failed: 0 };

export const useProjectFilesLoading = create(() => ({}) as Record<string, Loading>);

export const projectFilesOf = (state: Record<string, Loading>, chat: string): Loading => state[chat] ?? NONE;

export function beginComposerFileLoad(chat: string) {
  const count = (loading: number, failed: number) =>
    useProjectFilesLoading.setState((state) => {
      const now = projectFilesOf(state, chat);
      return { [chat]: { loading: now.loading + loading, failed: now.failed + failed } };
    });
  count(1, 0);
  return (attached: boolean) => count(-1, attached ? 0 : 1);
}

export async function attachProjectFile(
  chat: string,
  projectId: string,
  path: string,
  attach: (file: File) => Promise<boolean | undefined>,
): Promise<boolean | undefined> {
  const finish = beginComposerFileLoad(chat);
  let attached: boolean | undefined = false;
  try {
    attached = await attach(await projectFile(projectId, path));
    return attached;
  } finally {
    finish(Boolean(attached));
  }
}
