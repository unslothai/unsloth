// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

type ChatUploads = "uploading" | "queued";

const useChatUploads = create<Record<string, ChatUploads>>(() => ({}));

export function setChatUploads(chatId: string, uploads: ChatUploads | null): void {
  useChatUploads.setState(
    ({ [chatId]: _previous, ...others }) => (uploads ? { ...others, [chatId]: uploads } : others),
    true,
  );
}

/** Queued files are dropped when their chat changes project, running uploads when it leaves its page. */
export function chatUploadsSettled(chatId: string, leavesPage: boolean): Promise<void> {
  const settled = () => {
    const uploads = useChatUploads.getState()[chatId];
    return !uploads || (uploads === "uploading" && !leavesPage);
  };
  return new Promise((resolve) => {
    if (settled()) return resolve();
    const stop = useChatUploads.subscribe(() => {
      if (!settled()) return;
      stop();
      resolve();
    });
  });
}
