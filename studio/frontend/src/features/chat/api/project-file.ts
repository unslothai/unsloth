// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { libraryFileType } from "@/features/library/file-name";
import { splitProjectPath } from "../utils/project-files";
import { readProjectFile } from "./chat-api";

async function projectFile(projectId: string, path: string): Promise<File> {
  const blob = await readProjectFile(projectId, path);
  const { name } = splitProjectPath(path);
  return new File([blob], name, { type: libraryFileType(name, blob.type) });
}

/** Project files on their way to a message, which no card shows yet, and how many never got there. */
export const useProjectFilesLoading = create(() => ({ loading: 0, failed: 0 }));

/** `attach` resolves false when the message could not take the file. */
export async function attachProjectFile(
  projectId: string,
  path: string,
  attach: (file: File) => Promise<boolean | undefined>,
): Promise<boolean | undefined> {
  useProjectFilesLoading.setState(({ loading }) => ({ loading: loading + 1 }));
  let attached: boolean | undefined = false;
  try {
    attached = await attach(await projectFile(projectId, path));
    return attached;
  } finally {
    useProjectFilesLoading.setState(({ loading, failed }) => ({ loading: loading - 1, failed: attached === false ? failed + 1 : failed }));
  }
}
