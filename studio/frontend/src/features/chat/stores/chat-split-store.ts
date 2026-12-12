// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

/** The chat shown beside the main one. Not persisted: a reload returns to the single view. */
export type ChatSplit = {
  threadId: string;
  projectId: string | null;
  /** The sidebar's title at open time, so the pane header is never blank while the record loads. */
  title: string | null;
};

type ChatSplitState = {
  split: ChatSplit | null;
  /** A saved single chat is being dragged from the sidebar, so the chat page shows its drop zone. */
  dragging: boolean;
  open: (split: ChatSplit) => void;
  close: () => void;
  setDragging: (dragging: boolean) => void;
};

export const useChatSplitStore = create<ChatSplitState>((set) => ({
  split: null,
  dragging: false,
  open: (split) => set({ split }),
  close: () => set({ split: null }),
  setDragging: (dragging) =>
    set((state) => (state.dragging === dragging ? state : { dragging })),
}));

export function openChatInSplit(split: ChatSplit): void {
  useChatSplitStore.getState().open(split);
}

export function closeChatSplit(): void {
  useChatSplitStore.getState().close();
}

/** The thread on screen in the split pane, if any. */
export function splitThreadId(): string | null {
  return useChatSplitStore.getState().split?.threadId ?? null;
}

/** Marks the drop target on the chat page; the sidebar drag opens the chat there on release. */
export const CHAT_SPLIT_DROP_ATTR = "data-chat-split-drop";
