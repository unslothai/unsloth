// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MAX_FOLDER_FILES, openFolderPicker } from "@/lib/dropped-folders";
import { toast } from "@/lib/toast";
import {
  SUPPORTED_LIBRARY_SOURCES_HINT,
  isSupportedLibrarySourceName,
} from "./source-drop-policy";
import { type RagUploadItem, fileItems } from "./use-rag-documents";

export function pickSourceFolder(onItems: (items: RagUploadItem[]) => void): void {
  openFolderPicker(({ files, truncated }) => {
    if (files.length === 0) {
      toast.info("No supported files in that folder", {
        description: SUPPORTED_LIBRARY_SOURCES_HINT,
      });
      return;
    }
    if (truncated > 0) {
      toast.info(`Added the first ${MAX_FOLDER_FILES} files`, {
        description: "The rest were left out. Pick a smaller folder for them.",
      });
    }
    onItems(fileItems(files));
  }, isSupportedLibrarySourceName);
}
