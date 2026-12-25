// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { decideAutoRead, useChatActive } from "@/features/chat";
import { useVoiceSettingsStore } from "@/features/settings";
import { useUnseenScheduledRuns } from "@/features/scheduled-tasks";
import {
  dictationRecording,
  subscribeDictationStart,
} from "@/features/chat/adapters/dictation-progress";
import { useInCharacterChat } from "@/features/characters";
import {
  speakAutomatically,
  threadAutoReads,
} from "@/features/chat/voice/speech-routing";
import {
  createEarlyReadFeed,
  settledSpeechSentences,
  withEarlyReadFeed,
  type EarlyReadFeed,
} from "@/features/chat/voice/early-read-aloud";
import { markdownToSpeechText } from "@/features/chat/utils/speech-text";
import { stripSearchImageTokens } from "@/features/chat/search-images/search-images";
import type { AutoReadMessage } from "@/features/chat/utils/auto-read-aloud";
import {
  type AssistantRuntime,
  useAui,
  useAuiEvent,
  useAuiState,
} from "@assistant-ui/react";
import { type FC, useCallback, useEffect, useRef } from "react";

// Speak only visible assistant text. Tool/approval and other structured turns
// retain the finished-reply path; continuation turns are also left alone.
function earlyAnswer(message: AutoReadMessage | undefined): string | null {
  if (!message || message.role !== "assistant") return null;
  if (
    message.content.some(
      (part) => part.type !== "text" && part.type !== "reasoning",
    )
  )
    return null;
  const text = message.content
    .filter((part) => part.type === "text")
    .map((part) => part.text ?? "")
    .join("");
  return markdownToSpeechText(stripSearchImageTokens(text));
}

export const AutoReadAloud: FC = () => {
  const aui = useAui();
  // False for the single chat kept mounted behind Compare or off-route.
  const active = useChatActive();
  const inCharacterChat = useInCharacterChat();
  const pendingRef = useRef(false);
  const lastSpokenRef = useRef<string | null>(null);
  const earlyRef = useRef<{ id: string; feed: EarlyReadFeed } | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const earlyAllowed = useVoiceSettingsStore(
    (state) =>
      state.ttsEnabled && state.autoReadAloud && state.ttsEngine === "studio",
  );
  const stopPoll = useCallback(() => {
    if (pollRef.current !== null) clearInterval(pollRef.current);
    pollRef.current = null;
  }, []);
  const cancelEarly = useCallback(() => {
    stopPoll();
    earlyRef.current?.feed.cancel();
    earlyRef.current = null;
  }, [stopPoll]);
  const threadId = useAuiState(({ threadListItem }) => threadListItem.id);
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const loading = useAuiState(({ thread }) => thread.isLoading);
  const scheduledPending = useUnseenScheduledRuns(
    (state) => state.pendingReadAloudThreadId,
  );
  const lastId = useAuiState(({ thread }) => thread.messages.at(-1)?.id);
  const lastStatus = useAuiState(
    ({ thread }) => thread.messages.at(-1)?.status?.type,
  );
  // A character chat can read its replies aloud with the global setting off.
  const autoReads = useCallback(
    () =>
      useVoiceSettingsStore.getState().autoReadAloud ||
      threadAutoReads(
        aui.threadListItem().getState().id,
        aui.threadListItem().getState().remoteId,
      ),
    [aui],
  );

  const canEarlyRead = useCallback(() => {
    const { ttsEnabled, autoReadAloud, ttsEngine } =
      useVoiceSettingsStore.getState();
    const item = aui.threadListItem().getState();
    return (
      active &&
      !inCharacterChat &&
      ttsEnabled &&
      autoReadAloud &&
      ttsEngine === "studio" &&
      !dictationRecording() &&
      !threadAutoReads(item.id, item.remoteId)
    );
  }, [active, aui, inCharacterChat]);

  // runEnd can fire before the final status lands; the effect below retries then.
  const resolvePending = useCallback(() => {
    if (!pendingRef.current) return;
    const thread = aui.thread();
    const decision = decideAutoRead(thread.getState().messages);
    if (decision.kind === "wait") return;
    pendingRef.current = false;
    const early = earlyRef.current;
    earlyRef.current = null;
    if (early) {
      // This run was handed to the live reader. Flush the last fragment only on
      // a successful completion; never start the ordinary reader over again.
      const last = thread.getState().messages.at(-1);
      const text = earlyAnswer(last);
      if (
        decision.kind === "speak" &&
        decision.messageId === early.id &&
        text !== null &&
        canEarlyRead()
      ) {
        early.feed.push(text, true);
        // Keep a reference while the remaining clips play, for settings/route cleanup.
        earlyRef.current = early;
        return;
      }
      early.feed.cancel();
    }
    if (decision.kind !== "speak" || !active) return;
    if (!autoReads()) return;
    if (lastSpokenRef.current === decision.messageId) return;
    if (dictationRecording()) return;
    lastSpokenRef.current = decision.messageId;
    try {
      speakAutomatically(() => thread.message({ id: decision.messageId }).speak());
    } catch {
      // No speech adapter, or the message is gone.
    }
  }, [aui, active, autoReads, canEarlyRead]);

  useAuiEvent("thread.runStart", () => {
    pendingRef.current = false;
    cancelEarly();
    if (!autoReads()) return;
    const thread = aui.thread();
    if (thread.getState().speech) {
      try {
        thread.stopSpeaking();
      } catch {
        /* Already ended. */
      }
    }
    if (!canEarlyRead()) return;
    // Do not speak a previous completed reply, or reread a continuation that
    // already had answer text when this run started.
    const initial = thread.getState().messages.at(-1);
    const blockedId =
      initial?.role === "assistant" &&
      (initial.status?.type !== "running" ||
        Boolean(earlyAnswer(initial)?.trim()))
        ? initial.id
        : null;
    const tick = () => {
      if (!canEarlyRead()) {
        cancelEarly();
        return;
      }
      const last = thread.getState().messages.at(-1);
      const early = earlyRef.current;
      if (
        early &&
        (last?.id !== early.id ||
          last?.status?.type === "incomplete" ||
          last?.status?.type === "requires-action")
      ) {
        cancelEarly();
        return;
      }
      if (
        !last ||
        last.role !== "assistant" ||
        last.id === blockedId ||
        last.status?.type !== "running"
      )
        return;
      const text = earlyAnswer(last);
      if (text === null) {
        cancelEarly();
        return;
      }
      if (early) {
        if (early.feed.signal.aborted) {
          stopPoll();
          return;
        }
        early.feed.push(text);
        return;
      }
      if (
        !settledSpeechSentences(text).length ||
        lastSpokenRef.current === last.id
      )
        return;
      const feed = createEarlyReadFeed();
      feed.push(text);
      try {
        withEarlyReadFeed(feed, () =>
          speakAutomatically(() => thread.message({ id: last.id }).speak()),
        );
      } catch {
        // The runtime has not accepted this live speech request. The original
        // runEnd behavior can still read the final reply.
      }
      if (!feed.accepted) {
        feed.cancel();
        stopPoll();
        return;
      }
      lastSpokenRef.current = last.id;
      earlyRef.current = { id: last.id, feed };
    };
    pollRef.current = setInterval(tick, 150);
    tick();
  });

  useAuiEvent("thread.runEnd", () => {
    stopPoll();
    pendingRef.current = true;
    resolvePending();
  });

  // The text may already be finished while the last generated clips play.
  // Cancel the live feed on microphone start/resume, even after polling ends.
  useEffect(() => subscribeDictationStart(cancelEarly), [cancelEarly]);

  useEffect(() => {
    if (!active || !earlyAllowed || inCharacterChat) cancelEarly();
  }, [active, earlyAllowed, inCharacterChat, cancelEarly]);

  useEffect(() => {
    resolvePending();
  }, [lastId, lastStatus, resolvePending]);

  useEffect(() => {
    if (!active || loading || !remoteId || scheduledPending !== remoteId)
      return;
    const thread = aui.thread();
    const state = thread.getState();
    // A new runtime starts empty before its history adapter enters the loading state.
    if (state.messages.length === 0) return;
    const decision = decideAutoRead(state.messages);
    if (decision.kind === "wait") return;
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
      // Keep the manual Read aloud action available when speech cannot start.
    }
  }, [active, aui, lastId, lastStatus, loading, remoteId, scheduledPending]);

  // The old thread's runtime stays alive, so its playback would overlap the next chat's.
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
      cancelEarly();
      const spoken = lastSpokenRef.current;
      if (!bound || !spoken) return;
      try {
        if (bound.getState().speech?.messageId === spoken) bound.stopSpeaking();
      } catch {
        // Thread removed or already ended.
      }
    };
  }, [aui, threadId, cancelEarly]);

  return null;
};
