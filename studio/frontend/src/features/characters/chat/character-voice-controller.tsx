// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { registerSpeechRouter, setThreadAutoRead } from "@/features/chat/voice/speech-routing";
import { useAui } from "@assistant-ui/react";
import { useEffect } from "react";
import { useCharacterPreferences } from "../preferences-store";
import { useCharactersStore } from "../store";
import { speakerOfSpokenText, spokenReply } from "../voice";
import { useCharacterChat } from "./character-chat-context";

/** Read aloud in this chat speaks each reply in its speaker's voice, filtered by the narration setting. */
export function CharacterVoiceController() {
  const aui = useAui();
  const chat = useCharacterChat();
  const threadId = chat?.threadId ?? null;
  const autoNarrate = useCharacterPreferences((s) => s.autoNarrate);

  useEffect(() => {
    if (!chat) return;
    return registerSpeechRouter((text) => {
      // Only the chat on screen: a chat kept mounted behind another must not claim its replies.
      if (aui.threads().getState().mainThreadId !== chat.threadId) return null;
      const { characters } = useCharactersStore.getState();
      const speaker = speakerOfSpokenText(aui.thread().getState().messages, text, chat.cast, characters);
      if (!speaker) return null;
      return {
        text: spokenReply(text, speaker, useCharacterPreferences.getState().narration),
        voice: speaker.voice ?? null,
      };
    });
  }, [aui, chat]);

  useEffect(() => (threadId && autoNarrate ? setThreadAutoRead(threadId) : undefined), [threadId, autoNarrate]);

  return null;
}
