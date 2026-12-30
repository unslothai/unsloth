// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatArtifactsStore } from "@/features/chat/artifacts/store";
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
  runtime.setIncognito(newChatsStartTemporary());
  // Stage after navigating: a new chat empties the box.
  void navigate({ to: "/chat", search: { new: crypto.randomUUID() } }).then(
    () => useChatArtifactsStore.getState().stageFixPrompt(handoff),
  );
  return true;
}
