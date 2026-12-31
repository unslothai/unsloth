// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { newChatsStartTemporary, useChatRuntimeStore } from "@/features/chat";
import { seedQueryDraft } from "@/features/chat/query-draft";

export function chatAboutTranscript(
  title: string,
  text: string,
  navigate: (options: {
    to: "/chat";
    search: { new: string };
  }) => Promise<void>,
): void {
  const runtime = useChatRuntimeStore.getState();
  runtime.setActiveThreadId(null);
  runtime.setActiveProjectId(null);
  const temporary = newChatsStartTemporary();
  runtime.setIncognito(temporary);
  const nonce = seedQueryDraft(
    `Here is a transcript of “${title}”:\n\n${text.trim()}\n\n`,
    temporary,
  );
  void navigate({ to: "/chat", search: { new: nonce } });
}
