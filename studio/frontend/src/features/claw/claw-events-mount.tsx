// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { requestChatHistoryPoll } from "@/lib/chat-history-poll";
import { followClawEvents, onClawEffect, refreshClawStatus, useClawStore } from "./store";

const RUNNING_REFRESH_MS = 30_000;
let refetching = false;

// Loaded on first use: it brings Chat's title code, which startup does not need.
function titleConversation(threadId: string): void {
  void import("./conversation-title").then(
    (module) => module.titleClawConversation(threadId),
    () => undefined,
  );
}

/** One claw event stream per tab, for the signed-in owner (mounted by the root layout). */
export function ClawEventsMount(): null {
  useEffect(() => {
    const controller = new AbortController();
    void followClawEvents(controller.signal);
    // A conversation answered on Telegram while no Studio tab was open is titled once one opens.
    let caughtUp = false;
    const catchUp = ({ status }: ReturnType<typeof useClawStore.getState>) => {
      if (caughtUp || !status?.running || !status.thread_id) return;
      caughtUp = true;
      titleConversation(status.thread_id);
    };
    catchUp(useClawStore.getState());
    const offStatus = useClawStore.subscribe(catchUp);
    const off = onClawEffect((effect) => {
      // As Chat titles a chat when its run ends.
      if (effect.kind === "turnFinished" && effect.threadId) titleConversation(effect.threadId);
      // The open claw thread reloads now, not at the next poll, and follows a new live run.
      if (effect.kind === "historyUpdated" || effect.kind === "conversationChanged") {
        requestChatHistoryPoll();
      }
      if (effect.kind === "refetchStatus" && !refetching) {
        // Coalesced: a burst of events asks once.
        refetching = true;
        window.setTimeout(() => {
          refetching = false;
          void refreshClawStatus();
        }, 150);
      }
    });
    // Times that move without an event (a model unloaded by Studio, a job's next run).
    const timer = window.setInterval(() => {
      if (useClawStore.getState().status?.running) void refreshClawStatus();
    }, RUNNING_REFRESH_MS);
    return () => {
      offStatus();
      off();
      window.clearInterval(timer);
      controller.abort();
    };
  }, []);
  return null;
}
