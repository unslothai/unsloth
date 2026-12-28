// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { markAutomaticRunStart } from "@/components/assistant-ui/automatic-run-start";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useBoundRun } from "@/features/chat/use-bound-run";
import { threadAutoReads } from "@/features/chat/voice/speech-routing";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { useAui, useAuiState } from "@assistant-ui/react";
import { useEffect, useRef } from "react";
import { nextInRound } from "../prompt/round";
import { useCharactersStore } from "../store";
import { registerAsk, useAskToReply } from "./ask-bridge";
import { useCharacterChat } from "./character-chat-context";
import { claimGroupRound, watchGroupRound } from "./group-round-pending";

const SETTLE_MS = 350;
const NARRATION_START_MS = 1500;
const POLL_MS = 150;

export function GroupRoundController({ focused }: { focused: boolean }) {
  const aui = useAui();
  const threadId = useCharacterChat()?.threadId ?? null;
  // The runtime's thread lags the route a render; isRunning belongs to it.
  const mainThreadId = useAuiState(({ threads }) => threads.mainThreadId);
  const running = useAuiState(({ thread }) => thread.isRunning);
  const ask = useAskToReply();
  const round = useBoundRun(threadId);
  const seen = useRef<{ threadId: string | null; running: boolean }>({ threadId: null, running: false });

  useEffect(() => watchGroupRound(threadId), [threadId]);
  useEffect(() => {
    if (mainThreadId !== threadId) {
      seen.current = { threadId: null, running: false };
      return;
    }
    const finished = seen.current.threadId === threadId && seen.current.running && !running;
    seen.current = { threadId, running };
    if (running && threadId && (useCharactersStore.getState().scenes[threadId]?.cast.length ?? 0) > 1) {
      round.capture(true, aui.threads().__internal_getAssistantRuntime?.()?.threads.getById(threadId));
      return;
    }
    round.release();
    if (!finished || !threadId) return;
    const scene = useCharactersStore.getState().scenes[threadId];
    if (!scene || scene.cast.length < 2) return;
    const messages = aui.thread().getState().messages;
    const reply = messages.at(-1);
    if (reply?.role !== "assistant") return;
    const next = nextInRound(messages, scene);
    if (!next) return;
    const name = useCharactersStore.getState().characters[next]?.name ?? "";
    let release = claimGroupRound(threadId, reply.id);
    if (!release) return;
    // Wait for narration: the next run would cut it off.
    const narrated = useVoiceSettingsStore.getState().autoReadAloud || threadAutoReads(threadId);
    const startedAt = Date.now();
    let heard = false;
    let timer = 0;
    let resume: (() => void) | undefined;
    const advance = () => {
      const state = useChatRuntimeStore.getState();
      const background = state.activeThreadId !== threadId || state.threadScopedSettingsPending;
      if (background && !round.has(threadId)) {
        release?.();
        resume = useChatRuntimeStore.subscribe((s) => {
          if (s.activeThreadId !== threadId || s.threadScopedSettingsPending) return;
          resume?.();
          release = claimGroupRound(threadId, reply.id);
          if (release) timer = window.setTimeout(advance, SETTLE_MS);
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
      const thread = aui.thread().getState();
      if (aui.threads().getState().mainThreadId !== threadId || thread.isRunning || thread.messages.at(-1)?.id !== reply.id) {
        release?.();
        return;
      }
      if (background) round.bind();
      markAutomaticRunStart(aui.threadListItem().getState().id);
      ask(next, name, background);
      release?.(true);
    };
    timer = window.setTimeout(advance, SETTLE_MS);
    return () => {
      resume?.();
      window.clearTimeout(timer);
      release?.();
    };
  }, [running, threadId, mainThreadId, aui, ask, round]);

  useEffect(
    () => (focused && threadId ? registerAsk(threadId, ask, () => aui.thread().getState().messages) : undefined),
    [focused, threadId, ask, aui],
  );

  return null;
}
