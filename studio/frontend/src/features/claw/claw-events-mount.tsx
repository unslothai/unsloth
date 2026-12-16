// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { requestChatHistoryPoll } from "@/lib/chat-history-poll";
import { followClawEvents, onClawEffect } from "./store";

/** One claw event stream per tab, for the signed-in owner (mounted by the root layout). */
export function ClawEventsMount(): null {
  useEffect(() => {
    const controller = new AbortController();
    void followClawEvents(controller.signal);
    const off = onClawEffect((effect) => {
      // The open claw thread reloads now, not at the next poll, and follows a new live run.
      if (effect.kind === "historyUpdated" || effect.kind === "conversationChanged") {
        requestChatHistoryPoll();
      }
    });
    return () => {
      off();
      controller.abort();
    };
  }, []);
  return null;
}
