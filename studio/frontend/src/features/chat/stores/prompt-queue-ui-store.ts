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
  /** the next prompt waits for Resume; `paused` also covers later ones. */
  held: boolean;
  /** the next prompt waits for its open editor. */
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
  /** open editor's text, kept while the chat is off screen. */
  editDraft?: string;
};

export interface PromptQueueUIState {
  byThreadId: Record<string, PromptQueueUIEntry>;
  current: number;
  total: number;
  items: PromptQueueUIItem[];
  isRunning: boolean;
  /** chats whose queue a reload left saved, until they are opened. */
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
