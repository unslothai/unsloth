// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ThreadRuntime } from "@assistant-ui/react";
import { create } from "zustand";

import { groupRoundPending } from "../../characters/chat/group-round-pending.ts";
import { hasPreStreamRunReservation } from "../utils/pre-stream-run-reservation.ts";

// A paused queue can outlive the pane where it was created.
export const queueThreads = new Map<string, ThreadRuntime>();

export type ChatSplit = {
  threadId: string;
  projectId: string | null;
  title: string | null;
};

type Runtime = {
  activeThreadId: string | null;
  setActiveThreadId: (id: string | null, options: { paneFocus: boolean }) => void;
  runningByThreadId: Record<string, boolean>;
};

type ChatSplitState = {
  split: ChatSplit | null;
  draftId: string | null;
  returnTo: string | null | undefined;
  dragging: boolean;
  runtimeRunning: boolean;
  mirroredThreadId: string | null;
  cancelParked: (() => void) | null;
};

export const useChatSplitStore = create<ChatSplitState>(() => ({
  split: null,
  draftId: null,
  returnTo: undefined,
  dragging: false,
  runtimeRunning: false,
  mirroredThreadId: null,
  cancelParked: null,
}));

export function mainThreadId(
  active: string | null,
  { split, returnTo }: ChatSplitState,
) {
  return split?.threadId === active && returnTo !== undefined
    ? returnTo
    : active;
}

export function focusedProjectId(active: string | null, mainProject: string | null) {
  const { split, returnTo } = useChatSplitStore.getState();
  return split?.threadId === active && returnTo !== undefined ? split.projectId : mainProject;
}

export function retainSavedDraft(active: string | null, saved: string) {
  const { split, returnTo } = useChatSplitStore.getState();
  if (returnTo === null && split?.threadId === active && saved !== active) {
    useChatSplitStore.setState({ returnTo: saved });
    return true;
  }
  return false;
}

export function focusPane(runtime: Runtime, right: boolean) {
  const state = useChatSplitStore.getState();
  if (!state.split) return;
  const main = mainThreadId(runtime.activeThreadId, state);
  const next = right ? state.split.threadId : main;
  if (runtime.activeThreadId !== next) {
    useChatSplitStore.setState({ returnTo: right ? main : undefined });
    runtime.setActiveThreadId(next, { paneFocus: true });
  } else if (!right && state.returnTo !== undefined) {
    useChatSplitStore.setState({ returnTo: undefined });
  }
}

export function changeSplit(runtime: Runtime, next: ChatSplit | null) {
  const state = useChatSplitStore.getState();
  const id = state.split?.threadId;
  if (
    id &&
    (state.cancelParked ||
      state.runtimeRunning ||
      runtime.runningByThreadId[id] ||
      groupRoundPending(id) ||
      hasPreStreamRunReservation([id]))
  )
    return false;
  if (
    next &&
    (next.threadId === id || next.threadId === state.draftId ||
      next.threadId === mainThreadId(runtime.activeThreadId, state))
  )
    return false;
  focusPane(runtime, false);
  useChatSplitStore.setState({ split: next });
  return true;
}

export const CHAT_SPLIT_DROP_ATTR = "data-chat-split-drop";
