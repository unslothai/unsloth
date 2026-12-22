// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { strFromU8, strToU8 } from "fflate";
import {
  cachedTextAttachment,
  nonUtf8AttachmentBytes,
  rememberTextAttachment,
} from "../text-attachment-accept.ts";
import type { QueuedPrompt } from "./queued-text-attachments.ts";

type StoredFile = { name: string; type: string; text: string; base64?: string };

// account-transition.ts clears "unsloth" keys on an account switch.
const KEY_PREFIX = "unsloth_prompt_queue:";
const CHANNEL_NAME = "unsloth-prompt-queue";
export const PROMPT_QUEUE_CLAIM_WAIT_MS = 200;

type ChannelMessage =
  | { type: "ask" }
  | { type: "alive"; tabId: string }
  | { type: "claim"; threadId: string; tabId: string }
  | { type: "refuse"; threadId: string; tabId: string };

type SavedKey = { key: string; tabId: string; threadId: string };

const tabId = `${Date.now()}-${Math.random()}`;
const savedQueues = new Map<string, string>();
const writtenThreads = new Set<string>();
const claimedKeys = new Map<string, string[]>();
const pendingClaims = new Map<
  string,
  { refuse: () => void; result: Promise<boolean> }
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
    if (message.type === "ask") {
      if (savedQueues.size > 0) channel?.postMessage({ type: "alive", tabId });
    } else if (message.type === "refuse") {
      if (message.tabId === tabId) pendingClaims.get(message.threadId)?.refuse();
    } else if (message.type === "claim") {
      const claim = pendingClaims.get(message.threadId);
      if (!claim) return;
      if (tabId < message.tabId) {
        channel?.postMessage({ ...message, type: "refuse" });
      } else {
        claim.refuse();
      }
    }
  });
  return channel;
}

function ownKey(threadId: string): string {
  return `${KEY_PREFIX}${tabId}:${threadId}`;
}

function savedKeys(): SavedKey[] {
  try {
    return Object.keys(window.localStorage)
      .filter((key) => key.startsWith(KEY_PREFIX))
      .sort()
      .map((key) => {
        const [owner, ...threadId] = key.slice(KEY_PREFIX.length).split(":");
        return { key, tabId: owner, threadId: threadId.join(":") };
      });
  } catch {
    return [];
  }
}

function writeStorage(key: string, value: string | null): boolean {
  try {
    if (value === null) window.localStorage.removeItem(key);
    else window.localStorage.setItem(key, value);
    return true;
  } catch {
    // An older copy would resend prompts.
    if (value !== null) writeStorage(key, null);
    return false;
  }
}

/** Another tab took this tab's copy while it could not answer, or deleted the chat. */
export function isPromptQueueTakenOver(threadId: string): boolean {
  if (!writtenThreads.has(threadId)) return false;
  try {
    return window.localStorage.getItem(ownKey(threadId)) === null;
  } catch {
    return false;
  }
}

function serializeFiles(files: File[] | undefined): StoredFile[] | undefined {
  return files?.map((file) => {
    const bytes = nonUtf8AttachmentBytes(file);
    return {
      name: file.name,
      type: file.type,
      text: cachedTextAttachment(file) ?? "",
      ...(bytes && { base64: btoa(strFromU8(bytes, true)) }),
    };
  });
}

function restoreFile({ name, type, text, base64 }: StoredFile): File {
  const bytes = base64 === undefined ? undefined : new Uint8Array(strToU8(atob(base64), true));
  const file = new File([bytes ?? text], name, { type });
  rememberTextAttachment(file, text, bytes);
  return file;
}

function parseStoredQueue(key: string): QueuedPrompt[] {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(key) ?? "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item) =>
          typeof item?.prompt === "string" &&
          (item.attachments === undefined || Array.isArray(item.attachments)),
      )
      .map(({ prompt, attachments, files }) => ({
        prompt,
        ...(attachments && { attachments }),
        ...(files && { attachmentFiles: files.map(restoreFile) }),
      }));
  } catch {
    return [];
  }
}

export function savePromptQueues(
  queues: ReadonlyMap<string, readonly (QueuedPrompt & { id: string })[]>,
): void {
  for (const [threadId, items] of queues) {
    const signature = JSON.stringify(items.map(({ id, prompt }) => [id, prompt]));
    if (savedQueues.get(threadId) === signature) continue;
    if (isPromptQueueTakenOver(threadId)) continue;
    savedQueues.set(threadId, signature);
    queueChannel();
    const written = writeStorage(
      ownKey(threadId),
      JSON.stringify(
        items.map(({ prompt, attachments, attachmentFiles }) => ({
          prompt,
          attachments,
          files: serializeFiles(attachmentFiles),
        })),
      ),
    );
    if (written) writtenThreads.add(threadId);
    else writtenThreads.delete(threadId);
  }
  for (const threadId of [...savedQueues.keys()]) {
    if (queues.has(threadId)) continue;
    savedQueues.delete(threadId);
    writtenThreads.delete(threadId);
    writeStorage(ownKey(threadId), null);
  }
}

/** Reads and removes at once, so what an owner sent since the claim is not sent again. */
export function takeClaimedPromptQueue(threadId: string): QueuedPrompt[] {
  const keys = claimedKeys.get(threadId) ?? [];
  claimedKeys.delete(threadId);
  const prompts = keys.flatMap(parseStoredQueue);
  for (const key of keys) writeStorage(key, null);
  return prompts;
}

export function forgetPromptQueues(threadIds?: readonly string[]): void {
  for (const { key, threadId } of savedKeys()) {
    if (!threadIds || threadIds.includes(threadId)) writeStorage(key, null);
  }
  for (const threadId of threadIds ?? [...savedQueues.keys()]) {
    savedQueues.delete(threadId);
    writtenThreads.delete(threadId);
  }
}

async function abandonedKeys(message: ChannelMessage): Promise<SavedKey[]> {
  const alive = new Set([tabId]);
  const others = savedKeys().some((saved) => saved.tabId !== tabId)
    ? queueChannel()
    : null;
  if (others) {
    const onMessage = ({ data }: MessageEvent<ChannelMessage>) => {
      if (data.type === "alive") alive.add(data.tabId);
    };
    others.addEventListener("message", onMessage);
    others.postMessage({ type: "ask" });
    if (message.type !== "ask") others.postMessage(message);
    await new Promise((resolve) =>
      setTimeout(resolve, PROMPT_QUEUE_CLAIM_WAIT_MS),
    );
    others.removeEventListener("message", onMessage);
  }
  return savedKeys().filter((saved) => !alive.has(saved.tabId));
}

/** Asks without claiming, so a tab opening the chat still wins. */
export async function findSavedPromptQueues(): Promise<string[]> {
  const saved = await abandonedKeys({ type: "ask" });
  return [...new Set(saved.map(({ threadId }) => threadId))];
}

export function claimPromptQueue(threadId: string): Promise<boolean> {
  const pending = pendingClaims.get(threadId);
  if (pending) return pending.result;
  let refused = false;
  const result = abandonedKeys({ type: "claim", threadId, tabId }).then(
    (saved) => {
      pendingClaims.delete(threadId);
      if (refused) return false;
      const keys = saved
        .filter((item) => item.threadId === threadId)
        .map(({ key }) => key);
      claimedKeys.set(threadId, keys);
      return keys.length > 0;
    },
  );
  pendingClaims.set(threadId, {
    refuse: () => {
      refused = true;
    },
    result,
  });
  return result;
}
