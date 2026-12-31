// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { useNavigate } from "@tanstack/react-router";
// eslint-disable-next-line no-restricted-imports -- the chat barrel imports the Library back
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
// eslint-disable-next-line no-restricted-imports -- as above
import { LIBRARY_DRAFT_ID_PREFIX, rememberLibraryDraft } from "@/features/chat/utils/composer-draft";
// eslint-disable-next-line no-restricted-imports -- as above
import { newChatsStartTemporary } from "@/features/chat/utils/temporary-chat-default";
import { createModelConfigHandoffRequestId } from "@/features/model-picker/model-config/model-config-handoff";
import {
  type LibraryChatHandoff,
  useLibraryChatHandoffStore,
} from "./chat-handoff-store";

type Navigate = ReturnType<typeof useNavigate>;

export function resetToNewChat(): void {
  const runtime = useChatRuntimeStore.getState();
  runtime.setActiveThreadId(null);
  runtime.setActiveProjectId(null);
  runtime.setIncognito(newChatsStartTemporary());
}

export function startLibraryChat(
  navigate: Navigate,
  handoff: LibraryChatHandoff,
): void {
  const nonce = LIBRARY_DRAFT_ID_PREFIX + createModelConfigHandoffRequestId();
  resetToNewChat();
  useChatRuntimeStore.getState().giveUpDraft();
  void navigate({ to: "/chat", search: { new: nonce } }).then(() => {
    requestAnimationFrame(() => {
      if (!useChatRuntimeStore.getState().incognito) rememberLibraryDraft(nonce);
      useLibraryChatHandoffStore.getState().offer(`single:${nonce}`, handoff);
    });
  });
}

export const MAX_IMAGE_OR_TEXT_BYTES = 20 * 1024 * 1024;
