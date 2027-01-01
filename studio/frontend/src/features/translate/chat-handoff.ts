// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { seedQueryDraft } from "@/features/chat/query-draft";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { newChatsStartTemporary } from "@/features/chat/utils/temporary-chat-default";
import {
  type TranslateHistoryEntry,
  buildChatHandoff,
} from "./translate-history";

type HandoffEntry = Pick<
  TranslateHistoryEntry,
  "at" | "source" | "output" | "target" | "from"
>;

export function chatAboutTranslations(
  entries: readonly HandoffEntry[],
  navigate: (options: {
    to: "/chat";
    search: { new: string };
  }) => Promise<void>,
): boolean {
  const handoff = buildChatHandoff(entries);
  if (!handoff) return false;
  const runtime = useChatRuntimeStore.getState();
  runtime.setActiveThreadId(null);
  runtime.setActiveProjectId(null);
  const temporary = newChatsStartTemporary();
  runtime.setIncognito(temporary);
  void navigate({ to: "/chat", search: { new: seedQueryDraft(handoff, temporary) } });
  return true;
}
