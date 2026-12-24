// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { resolveProjectId } from "@/features/chat/api/chat-adapter";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useOpenCharacterChat } from "../actions";
import { CharacterPickerDialog } from "./character-picker";

export function CharacterChatPicker({ onClose, only }: { onClose: () => void; only: "character" | "assistant" }) {
  const { open } = useOpenCharacterChat();
  return (
    <CharacterPickerDialog
      open={true}
      mode="start"
      only={only}
      onClose={onClose}
      onPick={async (ids) => {
        onClose();
        if (useChatRuntimeStore.getState().incognito) {
          void open(ids, { temporary: true });
          return;
        }
        // From the thread's own row: activeProjectId lags a thread opened without ?project=.
        const threadId = useChatRuntimeStore.getState().activeThreadId ?? undefined;
        void open(ids, { projectId: await resolveProjectId(threadId).catch(() => null) });
      }}
    />
  );
}
