// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ThreadRuntime } from "@assistant-ui/react";
import { useEffect, useMemo } from "react";
import { useChatRuntimeStore, withChatOwnedSettings } from "./stores/chat-runtime-store";
import { chatOwnedSamplingKeys, withChatMaxTokens } from "./stores/compare-settings-store";
import { findPreStreamRunReservation, subscribePreStreamRunReservations } from "./utils/pre-stream-run-reservation";
import { persistChatModelSelection } from "./utils/chat-model-selection-persistence";
import {
  consumeQueuedChatRunSettings,
  discardQueuedChatRunSettings,
  registerQueuedChatRunSettings,
  snapshotQueuedChatRunSettings,
  type QueuedChatRunSettings,
} from "./utils/queued-chat-run-settings";

const runningGroups = new Map<string, QueuedChatRunSettings>();

export function useBoundRun(threadId: string | null | undefined, localId?: string) {
  // The local adapter keeps the runtime ID when it first persists a draft.
  const key = threadId ?? localId;
  const run = useMemo(() => {
    let snapshot: QueuedChatRunSettings | null = null;
    let registration: number | null = null;
    let stopWatching: (() => void) | undefined;
    function release() {
      stopWatching?.();
      stopWatching = undefined;
      if (registration === null) return;
      const pending = registration;
      registration = null;
      const token = key && findPreStreamRunReservation([key]);
      if (!token || !key) return discardQueuedChatRunSettings(pending);
      const stop = subscribePreStreamRunReservations(() => {
        if (findPreStreamRunReservation([key]) === token) return;
        stop();
        discardQueuedChatRunSettings(pending);
      });
    }
    return {
      capture(queued = true, group?: ThreadRuntime) {
        if (!key) return;
        const state = useChatRuntimeStore.getState();
        snapshot = queued ? consumeQueuedChatRunSettings(key) ?? runningGroups.get(key) ?? null : null;
        const owner = state.activeThreadId ?? localId;
        if (!snapshot && owner === key && !state.threadScopedSettingsPending) {
          snapshot = snapshotQueuedChatRunSettings(withChatMaxTokens(state, state.activeThreadId), {
            chatOwnedSamplingKeys: chatOwnedSamplingKeys(),
            chatThinking: withChatOwnedSettings(state).reasoningEnabled,
            modelIntent: persistChatModelSelection.intent(),
          });
          snapshot.interactive = true;
          snapshot.activeNativePathToken = state.activeNativePathToken;
        }
        if (snapshot && group?.getState().isRunning && !runningGroups.has(key)) {
          runningGroups.set(key, snapshot);
          const stop = group.subscribe(() => {
            if (group.getState().isRunning) return;
            stop();
            runningGroups.delete(key);
          });
        }
      },
      protectStart() {
        if (!key || !snapshot || registration !== null || consumeQueuedChatRunSettings(key)) return;
        stopWatching?.();
        stopWatching = useChatRuntimeStore.subscribe((state, previous) => {
          if (previous.activeThreadId !== key || state.activeThreadId === key) return;
          stopWatching?.();
          if (findPreStreamRunReservation([key])) this.bind();
        });
      },
      forThread: (id: string | null | undefined) => key === (id ?? localId) ? snapshot : null,
      has: (id: string | null | undefined) => Boolean(snapshot && key === (id ?? localId)),
      bound: () => registration === null ? null : snapshot,
      bind() {
        if (!snapshot || !key) return;
        release();
        registration = registerQueuedChatRunSettings([key], snapshot);
      },
      release,
    };
  }, [key, localId]);
  useEffect(() => run.release, [run]);
  return run;
}
