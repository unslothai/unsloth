// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { decideAutoRead, useChatActive, useChatRuntimeStore } from "@/features/chat";
import { useVoiceSettingsStore } from "@/features/settings";
import { useUnseenScheduledRuns } from "@/features/scheduled-tasks";
import { dictationRecording } from "@/features/chat/adapters/dictation-progress";
import { speakAutomatically, threadAutoReads } from "@/features/chat/voice/speech-routing";
import {
  type AssistantRuntime,
  useAui,
  useAuiEvent,
  useAuiState,
} from "@assistant-ui/react";
import { type FC, useCallback, useEffect, useRef } from "react";

export const AutoReadAloud: FC = () => {
  const aui = useAui();
  const active = useChatActive();
  const pendingRef = useRef(false);
  const lastSpokenRef = useRef<string | null>(null);
  const threadId = useAuiState(({ threadListItem }) => threadListItem.id);
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const loading = useAuiState(({ thread }) => thread.isLoading);
  const scheduledPending = useUnseenScheduledRuns((state) => state.pendingReadAloudThreadId);
  const voiceActive = useChatRuntimeStore((s) => s.voiceMode === "active");
  const lastId = useAuiState(({ thread }) => thread.messages.at(-1)?.id);
  const lastStatus = useAuiState(
    ({ thread }) => thread.messages.at(-1)?.status?.type,
  );
  const autoReads = useCallback(
    () =>
      useVoiceSettingsStore.getState().autoReadAloud ||
      threadAutoReads(aui.threadListItem().getState().id, aui.threadListItem().getState().remoteId),
    [aui],
  );

  // runEnd may beat final status; effect retries.
  const resolvePending = useCallback(() => {
    if (!pendingRef.current) return;
    const thread = aui.thread();
    const decision = decideAutoRead(thread.getState().messages);
    if (decision.kind === "wait") return;
    pendingRef.current = false;
    if (decision.kind !== "speak" || !active) return;
    if (!autoReads()) return;
    // Voice mode speaks the reply itself: a second read-aloud doubled it and talked over barge-ins.
    if (useChatRuntimeStore.getState().voiceMode === "active") return;
    if (lastSpokenRef.current === decision.messageId) return;
    if (dictationRecording()) return;
    lastSpokenRef.current = decision.messageId;
    try {
      speakAutomatically(() => thread.message({ id: decision.messageId }).speak());
    } catch {
      // No adapter or message.
    }
  }, [aui, active, autoReads]);

  useAuiEvent("thread.runStart", () => {
    pendingRef.current = false;
    if (!autoReads()) return;
    const thread = aui.thread();
    if (!thread.getState().speech) return;
    try {
      thread.stopSpeaking();
    } catch {
      // Ended.
    }
  });

  useAuiEvent("thread.runEnd", () => {
    pendingRef.current = true;
    resolvePending();
  });

  useEffect(() => {
    resolvePending();
  }, [lastId, lastStatus, resolvePending]);

  useEffect(() => {
    if (!active || loading || !remoteId || scheduledPending !== remoteId) return;
    const thread = aui.thread();
    const state = thread.getState();
    // New runtimes are empty before history loads.
    if (state.messages.length === 0) return;
    const decision = decideAutoRead(state.messages);
    if (decision.kind === "wait") return;
    if (voiceActive) return;
    if (!useUnseenScheduledRuns.getState().takeReadAloud(remoteId)) return;
    const { ttsEnabled, autoReadAloud } = useVoiceSettingsStore.getState();
    const source = state.messages.at(-1)?.metadata?.custom?.scheduledTask as
      | { taskId?: unknown; runId?: unknown }
      | undefined;
    if (
      !ttsEnabled ||
      !autoReadAloud ||
      dictationRecording() ||
      state.speech ||
      decision.kind !== "speak" ||
      typeof source?.taskId !== "string" ||
      typeof source?.runId !== "string" ||
      lastSpokenRef.current === decision.messageId
    ) {
      return;
    }
    lastSpokenRef.current = decision.messageId;
    try {
      speakAutomatically(() => thread.message({ id: decision.messageId }).speak());
    } catch {
      // Manual reading still works.
    }
  }, [active, aui, lastId, lastStatus, loading, remoteId, scheduledPending, voiceActive]);

  // Old runtimes would speak over the next chat.
  useEffect(() => {
    let bound: ReturnType<AssistantRuntime["threads"]["getById"]> | null = null;
    try {
      bound =
        aui
          .threads()
          .__internal_getAssistantRuntime?.()
          ?.threads.getById(threadId) ?? null;
    } catch {
      bound = null;
    }
    return () => {
      pendingRef.current = false;
      const spoken = lastSpokenRef.current;
      if (!bound || !spoken) return;
      try {
        if (bound.getState().speech?.messageId === spoken) bound.stopSpeaking();
      } catch {
        // Thread gone.
      }
    };
  }, [aui, threadId]);

  return null;
};
