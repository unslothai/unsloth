// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { useNavigate } from "@tanstack/react-router";
// eslint-disable-next-line no-restricted-imports -- the chat barrel imports the Library back
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
// eslint-disable-next-line no-restricted-imports -- as above
import { convertedImageType } from "@/features/chat/image-normalize";
// eslint-disable-next-line no-restricted-imports -- as above
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
// eslint-disable-next-line no-restricted-imports -- as above
import { LIBRARY_DRAFT_ID_PREFIX, NEW_CHAT_DRAFT_ID, composerDraftKey, draftTextWaits, dropPerChatDraft } from "@/features/chat/utils/composer-draft";
// eslint-disable-next-line no-restricted-imports -- as above
import { draftFiles, sameFile } from "@/features/chat/utils/draft-files";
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

let handedOver: readonly File[] = [];
let libraryDraft: { id: string; files: readonly File[] } | null = null;

const stem = (name: string) => name.replace(/\.[^.]*$/, "");

// The composer can have converted a photo, which renames it.
const isGiven = (file: File, given: File) =>
  sameFile(file, given) ||
  (file.type === convertedImageType(given) && file.lastModified === given.lastModified && stem(file.name) === stem(given.name));

async function isUntouched(key: string, given: readonly File[]): Promise<boolean> {
  const files = await draftFiles(key);
  return !draftTextWaits(key) && files.every((file) => given.some((one) => isGiven(file, one)));
}

// Only an unfinished New chat needs a second draft; otherwise this is the New chat.
export function startLibraryChat(
  navigate: Navigate,
  handoff: LibraryChatHandoff,
): void {
  const newChat = composerDraftKey(NEW_CHAT_DRAFT_ID, useChatPreferencesStore.getState().shareComposerDraft);
  void isUntouched(newChat, handedOver).then((reuse) => {
    if (reuse) handedOver = handoff.files;
    const nonce = (reuse ? "" : LIBRARY_DRAFT_ID_PREFIX) + createModelConfigHandoffRequestId();
    const last = libraryDraft;
    libraryDraft = reuse ? null : { id: nonce, files: handoff.files };
    resetToNewChat();
    useChatRuntimeStore.getState().giveUpDraft();
    void navigate({ to: "/chat", search: { new: nonce } }).then(() => {
      requestAnimationFrame(() => {
        if (last) {
          void isUntouched(composerDraftKey(last.id), last.files).then((untouched) => {
            if (untouched) dropPerChatDraft(last.id);
          });
        }
        useLibraryChatHandoffStore.getState().offer(`single:${nonce}`, handoff);
      });
    });
  });
}

export const MAX_IMAGE_OR_TEXT_BYTES = 20 * 1024 * 1024;
