// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { QueuedPrompt } from "./queued-text-attachments.ts";

export type StoredQueuedPrompt = Pick<QueuedPrompt, "prompt" | "attachments">;

// account-transition.ts clears "unsloth" keys on an account switch.
const KEY_PREFIX = "unsloth_prompt_queue:";
const CHANNEL_NAME = "unsloth-prompt-queue";
export const PROMPT_QUEUE_CLAIM_WAIT_MS = 200;

type ChannelMessage =
  | { type: "claim"; threadId: string; tabId: string }
  | { type: "ask"; threadId: string }
  | { type: "held"; threadId: string };

const tabId = `${Date.now()}-${Math.random()}`;
/** This tab's queues, by thread id. */
const savedQueues = new Map<string, string>();
const pendingClaims = new Map<
  string,
  { refuse: () => void; result: Promise<StoredQueuedPrompt[]> }
>();
let channel: BroadcastChannel | null | undefined;

function queueChannel(): BroadcastChannel | null {
  if (channel !== undefined) return channel;
  channel =
    typeof BroadcastChannel === "undefined"
      ? null
      : new BroadcastChannel(CHANNEL_NAME);
  channel?.addEventListener("message", (event: MessageEvent<ChannelMessage>) => {
    const message = event.data;
    const claim = pendingClaims.get(message.threadId);
    if (message.type === "held") {
      claim?.refuse();
    } else if (message.type === "ask") {
      if (savedQueues.has(message.threadId)) {
        channel?.postMessage({ type: "held", threadId: message.threadId });
      }
    } else if (
      savedQueues.has(message.threadId) ||
      // Two tabs asking at once: one wins, even if it missed the other's question.
      (claim && tabId < message.tabId)
    ) {
      channel?.postMessage({ type: "held", threadId: message.threadId });
    } else {
      claim?.refuse();
    }
  });
  return channel;
}

function writeStorage(threadId: string, value: string | null): void {
  try {
    if (value === null) window.localStorage.removeItem(KEY_PREFIX + threadId);
    else window.localStorage.setItem(KEY_PREFIX + threadId, value);
  } catch {
    // An older copy would bring back prompts that were already sent.
    if (value !== null) writeStorage(threadId, null);
  }
}

function parseStoredQueue(raw: string | null): StoredQueuedPrompt[] {
  if (!raw) return [];
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is StoredQueuedPrompt =>
        typeof item?.prompt === "string" &&
        (item.attachments === undefined || Array.isArray(item.attachments)),
    );
  } catch {
    return [];
  }
}

export function savePromptQueues(
  queues: ReadonlyMap<string, readonly (StoredQueuedPrompt & { id: string })[]>,
): void {
  for (const [threadId, items] of queues) {
    // Attachments never change under an id, and can run to megabytes.
    const signature = JSON.stringify(items.map(({ id, prompt }) => [id, prompt]));
    if (savedQueues.get(threadId) === signature) continue;
    savedQueues.set(threadId, signature);
    queueChannel();
    writeStorage(
      threadId,
      JSON.stringify(
        items.map(({ prompt, attachments }) => ({ prompt, attachments })),
      ),
    );
  }
  for (const threadId of [...savedQueues.keys()]) {
    if (!queues.has(threadId)) forgetPromptQueues([threadId]);
  }
}

/** Without ids, forgets every saved queue. */
export function forgetPromptQueues(threadIds?: readonly string[]): void {
  if (threadIds) {
    for (const threadId of threadIds) {
      savedQueues.delete(threadId);
      writeStorage(threadId, null);
    }
    return;
  }
  savedQueues.clear();
  try {
    for (const key of Object.keys(window.localStorage)) {
      if (key.startsWith(KEY_PREFIX)) window.localStorage.removeItem(key);
    }
  } catch {
    // Blocked storage.
  }
}

/** Chats with a queue waiting to be restored. Asks without claiming, so a chat being opened wins. */
export async function findSavedPromptQueues(): Promise<string[]> {
  let threadIds: string[] = [];
  try {
    threadIds = Object.keys(window.localStorage)
      .filter((key) => key.startsWith(KEY_PREFIX))
      .map((key) => key.slice(KEY_PREFIX.length));
  } catch {
    // Blocked storage.
  }
  const others = threadIds.length > 0 ? queueChannel() : null;
  if (!others) return threadIds;
  const heldElsewhere = new Set<string>();
  const onMessage = ({ data }: MessageEvent<ChannelMessage>) => {
    if (data.type === "held") heldElsewhere.add(data.threadId);
  };
  others.addEventListener("message", onMessage);
  for (const threadId of threadIds) others.postMessage({ type: "ask", threadId });
  await new Promise((resolve) => setTimeout(resolve, PROMPT_QUEUE_CLAIM_WAIT_MS));
  others.removeEventListener("message", onMessage);
  return threadIds.filter((threadId) => !heldElsewhere.has(threadId));
}

/** The queue a reload or closed tab left. Empty while another tab holds it: both would send it. */
export function claimPromptQueue(
  threadId: string,
): Promise<StoredQueuedPrompt[]> {
  const pending = pendingClaims.get(threadId);
  if (pending) return pending.result;
  let stored: StoredQueuedPrompt[] = [];
  if (!savedQueues.has(threadId)) {
    try {
      stored = parseStoredQueue(
        window.localStorage.getItem(KEY_PREFIX + threadId),
      );
    } catch {
      // Blocked storage.
    }
  }
  const others = stored.length > 0 ? queueChannel() : null;
  if (!others) return Promise.resolve(stored);
  let refuse = () => {};
  const result = new Promise<StoredQueuedPrompt[]>((resolve) => {
    const settle = (prompts: StoredQueuedPrompt[]) => {
      clearTimeout(timer);
      pendingClaims.delete(threadId);
      resolve(prompts);
    };
    const timer = setTimeout(() => settle(stored), PROMPT_QUEUE_CLAIM_WAIT_MS);
    refuse = () => settle([]);
  });
  pendingClaims.set(threadId, { refuse, result });
  others.postMessage({ type: "claim", threadId, tabId });
  return result;
}
