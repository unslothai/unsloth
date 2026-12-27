// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { markAutomaticRunStart } from "@/components/assistant-ui/automatic-run-start";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { threadAutoReads } from "@/features/chat/voice/speech-routing";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { useAui, useAuiState } from "@assistant-ui/react";
import { useEffect, useRef } from "react";
import { nextInRound } from "../prompt/round";
import { useCharactersStore } from "../store";
import { registerAsk, useAskToReply } from "./ask-bridge";
import { useCharacterChat } from "./character-chat-context";

const advancing = new Set<string>();

const SETTLE_MS = 350;
const NARRATION_START_MS = 1500;
const POLL_MS = 150;

export function groupRoundPending(threadId: string | null | undefined): boolean {
  return Boolean(threadId && advancing.has(threadId));
}

export function GroupRoundController({ focused }: { focused: boolean }) {
  const aui = useAui();
  const threadId = useCharacterChat()?.threadId ?? null;
  // The runtime's thread lags the route a render; isRunning belongs to it.
  const mainThreadId = useAuiState(({ threads }) => threads.mainThreadId);
  const running = useAuiState(({ thread }) => thread.isRunning);
  const ask = useAskToReply();
  // A chat switch is not a finish.
  const seen = useRef<{ threadId: string | null; running: boolean }>({ threadId: null, running: false });

  useEffect(() => {
    if (mainThreadId !== threadId) {
      seen.current = { threadId: null, running: false };
      return;
    }
    const finished = seen.current.threadId === threadId && seen.current.running && !running;
    seen.current = { threadId, running };
    if (!finished || !threadId) return;
    const scene = useCharactersStore.getState().scenes[threadId];
    if (!scene || scene.cast.length < 2) return;
    const messages = aui.thread().getState().messages;
    if (messages[messages.length - 1]?.role !== "assistant") return;
    const next = nextInRound(messages, scene);
    if (!next) return;
    const name = useCharactersStore.getState().characters[next]?.name ?? "";
    advancing.add(threadId);
    // Wait for narration: the next run would cut it off.
    const narrated = useVoiceSettingsStore.getState().autoReadAloud || threadAutoReads(threadId);
    const startedAt = Date.now();
    let heard = false;
    let timer = 0;
    let resume: (() => void) | undefined;
    const advance = () => {
      const state = useChatRuntimeStore.getState();
      if (state.activeThreadId !== threadId || state.threadScopedSettingsPending) {
        resume = useChatRuntimeStore.subscribe((s) => {
          if (s.activeThreadId !== threadId || s.threadScopedSettingsPending) return;
          resume?.();
          timer = window.setTimeout(advance, SETTLE_MS);
        });
        return;
      }
      if (narrated) {
        const speaking = Boolean(aui.thread().getState().speech);
        heard ||= speaking;
        if (speaking || (!heard && Date.now() - startedAt < NARRATION_START_MS)) {
          timer = window.setTimeout(advance, POLL_MS);
          return;
        }
      }
      advancing.delete(threadId);
      if (aui.threads().getState().mainThreadId === threadId && !aui.thread().getState().isRunning) {
        markAutomaticRunStart(aui.threadListItem().getState().id);
        ask(next, name);
      }
    };
    timer = window.setTimeout(advance, SETTLE_MS);
    return () => {
      resume?.();
      window.clearTimeout(timer);
      advancing.delete(threadId);
    };
  }, [running, threadId, mainThreadId, aui, ask]);

  useEffect(
    () => (focused && threadId ? registerAsk(threadId, ask, () => aui.thread().getState().messages) : undefined),
    [focused, threadId, ask, aui],
  );

  return null;
}
