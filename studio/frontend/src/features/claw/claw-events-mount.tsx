// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { requestChatHistoryPoll } from "@/lib/chat-history-poll";
import { followClawEvents, onClawEffect, refreshClawStatus, useClawStore } from "./store";

// What no event reports, such as the context in use.
const PAGE_REFRESH_MS = 30_000;
let refetching = false;

function titleConversation(threadId: string): void {
  void import("./conversation-title").then(
    (module) => module.titleClawConversation(threadId),
    () => undefined,
  );
}

export function ClawEventsMount(): null {
  useEffect(() => {
    const controller = new AbortController();
    void followClawEvents(controller.signal);
    let caughtUp = false;
    const catchUp = ({ status }: ReturnType<typeof useClawStore.getState>) => {
      if (caughtUp || !status?.running || !status.thread_id) return;
      caughtUp = true;
      titleConversation(status.thread_id);
    };
    catchUp(useClawStore.getState());
    const offStatus = useClawStore.subscribe(catchUp);
    const off = onClawEffect((effect) => {
      if (effect.kind === "turnFinished" && effect.threadId) titleConversation(effect.threadId);
      if (effect.kind === "historyUpdated" || effect.kind === "conversationChanged") {
        requestChatHistoryPoll();
      }
      if (effect.kind === "refetchStatus" && !refetching) {
        refetching = true;
        window.setTimeout(() => {
          refetching = false;
          void refreshClawStatus();
        }, 150);
      }
    });
    const timer = window.setInterval(() => {
      if (window.location.pathname === "/agent" && document.visibilityState === "visible") void refreshClawStatus();
    }, PAGE_REFRESH_MS);
    return () => {
      offStatus();
      off();
      window.clearInterval(timer);
      controller.abort();
    };
  }, []);
  return null;
}
