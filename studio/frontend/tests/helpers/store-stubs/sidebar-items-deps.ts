// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface StubThread {
  id: string;
  archived?: boolean;
  pairId?: string;
  title?: string;
  updatedAt?: number;
}

interface Recorder {
  notifications: number;
  patched: string[];
  events: string[];
  threads: StubThread[];
  failOn: Set<string>;
  slowOn: Set<string>;
  restored: Set<string>;
  stopped: string[];
  /** Signed-in session, and the most writes that were open at once. */
  epoch: number;
  open: number;
  peak: number;
}

export const recorder: Recorder = {
  notifications: 0,
  patched: [],
  events: [],
  threads: [],
  failOn: new Set(),
  slowOn: new Set(),
  restored: new Set(),
  stopped: [],
  epoch: 0,
  open: 0,
  peak: 0,
};

export function resetRecorder(
  threads: StubThread[],
  failOn: string[] = [],
  slowOn: string[] = [],
) {
  recorder.notifications = 0;
  recorder.patched = [];
  recorder.events = [];
  recorder.threads = threads;
  recorder.failOn = new Set(failOn);
  recorder.slowOn = new Set(slowOn);
  recorder.restored = new Set();
  recorder.stopped = [];
  recorder.epoch = 0;
  recorder.open = 0;
  recorder.peak = 0;
}

export const getAuthSessionEpoch = (): number => recorder.epoch;

export const CHAT_HISTORY_UPDATED_EVENT = "unsloth:chat-history-updated";

export function notifyChatHistoryUpdated(): void {
  recorder.notifications += 1;
  recorder.events.push("notify");
}

export async function listStoredChatThreads(): Promise<StubThread[]> {
  return recorder.threads;
}

export async function updateStoredChatThread(
  threadId: string,
  _patch: unknown,
  options: { notify?: boolean } = {},
): Promise<StubThread> {
  recorder.open += 1;
  recorder.peak = Math.max(recorder.peak, recorder.open);
  await Promise.resolve();
  recorder.open -= 1;
  if (recorder.slowOn.has(threadId)) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  if (recorder.failOn.has(threadId)) {
    recorder.events.push(`fail:${threadId}`);
    throw new Error(`PATCH failed for ${threadId}`);
  }
  recorder.patched.push(threadId);
  recorder.events.push(`patch:${threadId}`);
  if (options.notify !== false) notifyChatHistoryUpdated();
  return { id: threadId, archived: true };
}

export async function listStoredChatThreadsWithMessages(): Promise<StubThread[]> {
  return [];
}
export async function deleteStoredChatThreads(ids: string[], args: unknown): Promise<void> {
  recorder.events.push(`delete:${ids}:${JSON.stringify(args)}`);
  const failed = ids.find((id) => recorder.failOn.has(id));
  if (failed) throw new Error(recorder.restored.has(failed) ? "chat_not_archived" : "offline");
}
export const isChatNotArchived = (error: unknown): boolean =>
  (error as Error).message === "chat_not_archived";
export function isExpectedBackgroundChatStorageError(): boolean {
  return false;
}
export function clearComposerDraft(): void {}
export function closeComposerDraft(): void {}
export function reopenComposerDraft(): void {}
export async function offerToDeleteKeptSandboxes(): Promise<void> {}
export async function stopChatThread(id: string): Promise<void> {
  recorder.stopped.push(id);
}
export function markChatThreadsDeleted(): void {}
export function notifyChatThreadsDeleted(): void {}
export function removeChatThreadTombstones(): void {}
export function requestPromptQueueStop(): void {}
export async function repairLegacyChatTitles(): Promise<void> {}

const inertStore = {
  getState: () => ({
    setActiveThreadId: () => {},
    cancelIfRunning: () => {},
  }),
};
export const useChatRuntimeStore = inertStore;
export const useChatArtifactsStore = inertStore;
