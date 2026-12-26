// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { useAui } from "@assistant-ui/react";
import { notifyGalleryChanged } from "@/lib/gallery-flags";
import { withSavedAttachmentOriginals } from "../attachment-originals";
import { persistTemporaryThread } from "../runtime-provider";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { isThreadIncognito } from "./chat-history-storage";

/** The user can open another chat during the upload, so only a chat still shown afterwards is updated. */
export async function saveTemporaryChat(aui: ReturnType<typeof useAui>): Promise<void> {
  const threadId = aui.threadListItem().getState().remoteId;
  if (!threadId || !isThreadIncognito(threadId)) return;
  const saved = await persistTemporaryThread({
    threadId,
    modelType: "base",
    messages: aui.thread().export().messages,
  });
  // The save lists what the chat made, and these pages stay mounted.
  for (const kind of ["images", "videos", "audio"] as const) notifyGalleryChanged(kind);
  if (aui.threadListItem().getState().remoteId !== threadId) return;
  // Patch the current thread rather than import the earlier export, which would undo later edits.
  const thread = aui.thread();
  const patched = withSavedAttachmentOriginals(thread.export(), saved);
  if (patched) thread.import(patched);
  useChatRuntimeStore.getState().setIncognito(false);
  aui.threadListItem().generateTitle();
}
