// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export type PromptQueueUIEntry = {
  runId: string;
  current: number;
  total: number;
  local: boolean;
  temporary: boolean;
  dispatched: boolean;
  paused: boolean;
  /** the next prompt is paused; `paused` means any is. */
  held: boolean;
  editing: boolean;
};

export type PromptQueueUIItemStatus =
  | "queued"
  | "next"
  | "waiting"
  | "running"
  | "paused";

export type PromptQueueUIItem = {
  id: string;
  runId: string;
  prompt: string;
  attachmentNames?: string[];
  position: number;
  total: number;
  status: PromptQueueUIItemStatus;
  threadIds: string[];
  canEdit: boolean;
  canRemove: boolean;
  editDraft?: string;
};

export interface PromptQueueUIState {
  byThreadId: Record<string, PromptQueueUIEntry>;
  current: number;
  total: number;
  items: PromptQueueUIItem[];
  isRunning: boolean;
  /** saved by a reload, not opened since. */
  savedThreadIds: string[];
}

export const usePromptQueueUI = create<PromptQueueUIState>(() => ({
  byThreadId: {},
  current: 0,
  total: 0,
  items: [],
  isRunning: false,
  savedThreadIds: [],
}));

export function dropSavedPromptQueueMarks(threadIds?: readonly string[]) {
  usePromptQueueUI.setState((state) => ({
    savedThreadIds: threadIds
      ? state.savedThreadIds.filter((id) => !threadIds.includes(id))
      : [],
  }));
}
