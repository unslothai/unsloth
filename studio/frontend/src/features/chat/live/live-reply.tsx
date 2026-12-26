// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { useMessagePartTextSafe } from "@/components/assistant-ui/stale-safe-scopes";
import { useAui, useAuiState } from "@assistant-ui/react";
import { type ReactNode, createContext, useContext, useMemo } from "react";
import { endedEarlyInPart } from "../utils/continuation";
import { cutOffLiveSource } from "./live-fences";
import { type LiveMark, liveMarkOf } from "./live-replies";
import { type SavedPage, savedPages } from "./python-page";

export type LiveReply = {
  messageId: string;
  partIndex: number;
  mark: LiveMark;
  /** This text part is still being written. The reply can go on after it, for example with a tool call. */
  writing: boolean;
  running: boolean;
  /** The source of the block that a stopped reply was cut off in. */
  cutOff: string | null;
};

// Empty by default, so thinking, the user's messages and file previews show code.
const LiveReplyContext = createContext<LiveReply | null>(null);

export function useLiveReply(): LiveReply | null {
  return useContext(LiveReplyContext);
}

/** The files that a block may mean if it only names a page, looked for once the reply has ended. */
export function useSavedPages(source: string): SavedPage[] | null {
  const aui = useAui();
  const { messageId = "", partIndex = 0, running = true } = useLiveReply() ?? {};
  return useMemo(
    () => savedPages(source, running ? [] : aui.thread().getState().messages, messageId, partIndex),
    [aui, source, running, messageId, partIndex],
  );
}

/** Around one text part of a reply. Does nothing for a reply without the live mark. */
export function LiveReplyProvider({ children }: { children: ReactNode }) {
  const aui = useAui();
  const partIndex =
    aui.part.source === "message" && aui.part.query.type === "index" ? aui.part.query.index : 0;
  const { text, status } = useMessagePartTextSafe();
  const messageId = useAuiState(({ message }) => message.id);
  const mark = useAuiState(({ message }) => liveMarkOf(message.metadata));
  const running = useAuiState(({ message }) => message.status?.type === "running");
  const cut = useAuiState(({ message }) => endedEarlyInPart(message, partIndex));
  const writing = status.type === "running";
  const cutOff = useMemo(() => (mark && cut ? cutOffLiveSource(text) : null), [mark, cut, text]);
  const reply = useMemo(
    () => (mark ? { messageId, partIndex, mark, writing, running, cutOff } : null),
    [messageId, partIndex, mark, writing, running, cutOff],
  );
  return <LiveReplyContext.Provider value={reply}>{children}</LiveReplyContext.Provider>;
}
