// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo } from "react";
import { useChatRuntimeStore, withChatOwnedSettings } from "./stores/chat-runtime-store";
import { chatOwnedSamplingKeys, withChatMaxTokens } from "./stores/compare-settings-store";
import { persistChatModelSelection } from "./utils/chat-model-selection-persistence";
import {
  consumeQueuedChatRunSettings,
  discardQueuedChatRunSettings,
  registerQueuedChatRunSettings,
  snapshotQueuedChatRunSettings,
  type QueuedChatRunSettings,
} from "./utils/queued-chat-run-settings";

export function useBoundRun(threadId: string | null | undefined) {
  const run = useMemo(() => {
    let snapshot: QueuedChatRunSettings | null = null;
    let registration: number | null = null;
    function release() {
      if (registration !== null) discardQueuedChatRunSettings(registration);
      registration = null;
    }
    return {
      capture(queued = true) {
        if (!threadId) return;
        const state = useChatRuntimeStore.getState();
        snapshot = queued ? consumeQueuedChatRunSettings(threadId) : null;
        if (!snapshot && state.activeThreadId === threadId && !state.threadScopedSettingsPending) {
          snapshot = snapshotQueuedChatRunSettings(withChatMaxTokens(state, threadId), {
            chatOwnedSamplingKeys: chatOwnedSamplingKeys(),
            chatThinking: withChatOwnedSettings(state).reasoningEnabled,
            modelIntent: persistChatModelSelection.intent(),
          });
        }
      },
      has: (id: string | null | undefined) => Boolean(snapshot && threadId === id),
      bind() {
        if (!snapshot || !threadId) return;
        release();
        registration = registerQueuedChatRunSettings([threadId], snapshot);
      },
      release,
    };
  }, [threadId]);
  useEffect(() => run.release, [run]);
  return run;
}
