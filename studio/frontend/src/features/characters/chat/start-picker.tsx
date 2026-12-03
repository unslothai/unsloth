// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { resolveProjectId } from "@/features/chat/api/chat-adapter";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useOpenCharacterChat } from "../actions";
import { CharacterPickerDialog } from "./character-picker";

/** "Chat with a character" from the composer's + menu: pick one (or several), and the chat opens. */
export function CharacterChatPicker({ onClose }: { onClose: () => void }) {
  const { open } = useOpenCharacterChat();
  return (
    <CharacterPickerDialog
      open={true}
      mode="start"
      onClose={onClose}
      onPick={async (ids) => {
        onClose();
        // From the thread's own row: activeProjectId lags a thread opened without ?project=.
        const threadId = useChatRuntimeStore.getState().activeThreadId ?? undefined;
        void open(ids, { projectId: await resolveProjectId(threadId).catch(() => null) });
      }}
    />
  );
}
