// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLayoutEffect, useRef, useState } from "react";
import {
  dropFromWindowDraft,
  moveWindowDraft,
  readWindowDraft,
  setWindowDraft,
  useWindowDraft,
} from "@/stores/window-drafts";
import type { SystemPromptEditorDraft } from "../components/system-prompt-editor-dialog";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { isCarriedDraftChat } from "../utils/draft-project-pick";

const draftKey = (chatKey: string, temporary: boolean) =>
  `chat-prompt:${temporary ? "temporary:" : ""}${chatKey}`;

/** For a chat whose key changes with its first message. */
export const movePromptDraft = (from: string, to: string) =>
  moveWindowDraft(draftKey(from, false), draftKey(to, false));

export function useSystemPromptDraft(chatKey: string) {
  const temporary = useChatRuntimeStore((state) => state.incognito);
  const key = draftKey(chatKey, temporary);
  // Another chat can come up behind the open editor.
  const [openKey, setOpenKey] = useState(key);
  const draft = useWindowDraft<SystemPromptEditorDraft>(openKey);

  const shown = useRef({ chatKey, temporary });
  // A layout effect: the carried draft is claimed by the first passive one.
  useLayoutEffect(() => {
    const left = shown.current;
    shown.current = { chatKey, temporary };
    const sameKey = left.chatKey === chatKey;
    if (sameKey && left.temporary === temporary) return;
    const from = draftKey(left.chatKey, left.temporary);
    const savedAsChat =
      sameKey && left.temporary && useChatRuntimeStore.getState().activeThreadId !== null;
    if (savedAsChat || isCarriedDraftChat(chatKey)) {
      moveWindowDraft(from, draftKey(chatKey, temporary));
    } else if (left.temporary) setWindowDraft(from, null);
  }, [chatKey, temporary]);

  return {
    draft,
    keep: (next: SystemPromptEditorDraft | null) => setWindowDraft(openKey, next),
    typedBeside: () => dropFromWindowDraft(key, "systemPrompt"),
    open: () => {
      const kept = readWindowDraft<SystemPromptEditorDraft>(key);
      // The tick to clear new chats too was for the prompt shown back then.
      if (kept) setWindowDraft(key, { ...kept, clearDefault: undefined });
      setOpenKey(key);
    },
  };
}
