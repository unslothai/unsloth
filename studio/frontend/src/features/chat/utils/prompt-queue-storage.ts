// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { strFromU8, strToU8 } from "fflate";
import { dropSavedPromptQueueMarks } from "../stores/prompt-queue-ui-store.ts";
import {
  cachedTextAttachment,
  nonUtf8AttachmentBytes,
  rememberTextAttachment,
} from "../text-attachment-accept.ts";
import type { QueuedPrompt } from "./queued-text-attachments.ts";

type StoredFile = { name: string; type: string; text: string; base64?: string };

type ChannelMessage =
  | { type: "alive"; tabId: string }
  // With a threadId it also claims that chat's queue; the lowest tabId wins.
  | { type: "ask"; tabId: string; threadId?: string };

type Claim = {
  refused: boolean;
  /** Reads and removes at once, so what an owner sent since the claim is not sent again. */
  result: Promise<(() => QueuedPrompt[]) | null>;
};

// account-transition.ts clears "unsloth" keys on an account switch.
const KEY_PREFIX = "unsloth_prompt_queue:";
const CLAIM_WAIT_MS = 200;

const tabId = `${Date.now()}-${Math.random()}`;
const savedQueues = new Map<string, { signature: string; written: boolean }>();
const pendingClaims = new Map<string, Claim>();
const aliveAt = new Map<string, number>();
let channel: BroadcastChannel | undefined;

function post(message: ChannelMessage): void {
  openChannel();
  channel?.postMessage(message);
}

function openChannel(): void {
  if (channel || typeof BroadcastChannel === "undefined") return;
  channel = new BroadcastChannel("unsloth-prompt-queue");
  channel.addEventListener("message", ({ data }: MessageEvent<ChannelMessage>) => {
    if (data.type === "alive") {
      aliveAt.set(data.tabId, performance.now());
      return;
    }
    if (savedQueues.size > 0) post({ type: "alive", tabId });
    const claim = data.threadId && pendingClaims.get(data.threadId);
    if (!claim) return;
    if (tabId < data.tabId) post({ type: "ask", tabId, threadId: data.threadId });
    else claim.refused = true;
  });
}

function ownKey(threadId: string): string {
  return `${KEY_PREFIX}${tabId}:${threadId}`;
}

function savedKeys() {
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
  if (!savedQueues.get(threadId)?.written) return false;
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
    if (savedQueues.get(threadId)?.signature === signature) continue;
    if (isPromptQueueTakenOver(threadId)) continue;
    openChannel();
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
    savedQueues.set(threadId, { signature, written });
  }
  for (const threadId of [...savedQueues.keys()]) {
    if (queues.has(threadId)) continue;
    savedQueues.delete(threadId);
    writeStorage(ownKey(threadId), null);
  }
}

export function forgetPromptQueues(threadIds?: readonly string[]): void {
  for (const { key, threadId } of savedKeys()) {
    if (!threadIds || threadIds.includes(threadId)) writeStorage(key, null);
  }
  for (const threadId of threadIds ?? [...savedQueues.keys()]) {
    savedQueues.delete(threadId);
  }
  dropSavedPromptQueueMarks(threadIds);
}

async function abandonedKeys(threadId?: string) {
  const asked = performance.now();
  if (savedKeys().some((saved) => saved.tabId !== tabId)) {
    post({ type: "ask", tabId, threadId });
    await new Promise((resolve) => setTimeout(resolve, CLAIM_WAIT_MS));
  }
  return savedKeys().filter(
    (saved) => saved.tabId !== tabId && (aliveAt.get(saved.tabId) ?? -1) < asked,
  );
}

/** Asks without claiming, so a tab opening the chat still wins. */
export async function findSavedPromptQueues(): Promise<string[]> {
  return [...new Set((await abandonedKeys()).map(({ threadId }) => threadId))];
}

export function claimPromptQueue(threadId: string): Claim["result"] {
  const pending = pendingClaims.get(threadId);
  if (pending) return pending.result;
  const claim: Claim = {
    refused: false,
    result: abandonedKeys(threadId).then((saved) => {
      pendingClaims.delete(threadId);
      const keys = saved
        .filter((item) => item.threadId === threadId)
        .map(({ key }) => key);
      if (claim.refused || keys.length === 0) return null;
      return () => {
        const prompts = keys.flatMap(parseStoredQueue);
        for (const key of keys) writeStorage(key, null);
        return prompts;
      };
    }),
  };
  pendingClaims.set(threadId, claim);
  return claim.result;
}
