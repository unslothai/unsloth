// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { libraryFileType } from "@/features/library/file-name";
import { splitProjectPath } from "../utils/project-files";
import { readProjectFile } from "./chat-api";

/** A file of the project's folder as if it were picked from disk. The server names a type only for pictures. */
export async function projectFile(projectId: string, path: string): Promise<File> {
  const blob = await readProjectFile(projectId, path);
  const { name } = splitProjectPath(path);
  return new File([blob], name, { type: libraryFileType(name, blob.type) });
}
