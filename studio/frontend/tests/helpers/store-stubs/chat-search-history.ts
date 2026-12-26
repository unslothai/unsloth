// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

let threads: unknown[] = [];
let messagesByThread = new Map<string, unknown[]>();
let batchFails = false;
let batchFailures = new Set<string>();
let messageReadsFail = false;
let messageReadFailures = new Set<string>();

export function listStoredChatThreads(): Promise<unknown[]> {
  return Promise.resolve(threads);
}

export function listStoredChatMessages(threadId: string): Promise<unknown[]> {
  if (messageReadsFail || messageReadFailures.has(threadId)) {
    return Promise.reject(new Error("message read failed"));
  }
  return Promise.resolve(messagesByThread.get(threadId) ?? []);
}

let batchRequests: { threadIds: string[]; options?: unknown }[] = [];

type SearchBatch = {
  messages: Map<string, unknown[]>;
  revisions: Map<string, string>;
};
type SearchBatchReader = (
  threadIds: string[],
  known: ReadonlyMap<string, string>,
) => SearchBatch;
let readSearchBatch: SearchBatchReader | undefined;

// Without a readSearchBatch this is a server that sends no revisions.
export function batchListChatSearchMessages(
  threadIds: string[],
  known: ReadonlyMap<string, string>,
): Promise<SearchBatch> {
  batchRequests.push({ threadIds, options: { view: "search" } });
  if (batchFails || threadIds.some((id) => batchFailures.has(id))) {
    return Promise.reject(new Error("batch read failed"));
  }
  if (readSearchBatch) return Promise.resolve(readSearchBatch(threadIds, known));
  return Promise.resolve({
    messages: new Map(
      threadIds.map((id) => [id, messagesByThread.get(id) ?? []]),
    ),
    revisions: new Map(),
  });
}

export function configureChatSearchHistoryStub(options: {
  threads?: unknown[];
  messagesByThread?: Map<string, unknown[]>;
  batchFails?: boolean;
  // A batch holding any of these threads fails.
  batchFailures?: Set<string>;
  messageReadsFail?: boolean;
  messageReadFailures?: Set<string>;
  readSearchBatch?: SearchBatchReader;
}): void {
  batchRequests = [];
  threads = options.threads ?? [];
  messagesByThread = options.messagesByThread ?? new Map();
  batchFails = options.batchFails ?? false;
  batchFailures = options.batchFailures ?? new Set();
  messageReadsFail = options.messageReadsFail ?? false;
  messageReadFailures = options.messageReadFailures ?? new Set();
  readSearchBatch = options.readSearchBatch;
}

export function chatSearchBatchRequests(): {
  threadIds: string[];
  options?: unknown;
}[] {
  return batchRequests;
}

export const CHAT_HISTORY_UPDATED_EVENT = "unsloth-chat-history-updated";
// Must match the real chat-api constant: the cross-tab listener keys off it.
export const CHAT_HISTORY_REVISION_KEY = "unsloth_chat_history_revision";
