// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { strFromU8, strToU8 } from "fflate";
import { readChatImageDataURL } from "../image-normalize.ts";
import { dropSavedPromptQueueMarks } from "../stores/prompt-queue-ui-store.ts";
import {
  cachedTextAttachment,
  nonUtf8AttachmentBytes,
  rememberTextAttachment,
} from "../text-attachment-accept.ts";
import {
  QUEUED_FILES_PREFIX,
  dropUnusedQueuedFiles,
  keepDraftFiles,
  savedDraftFiles,
} from "./draft-files.ts";
import { type ProjectPlace, projectPlaceOf, withProjectPlace } from "./project-files.ts";
import { type QueuedPrompt, queuedPromptUnread } from "./queued-text-attachments.ts";

type QueueItem = QueuedPrompt & { id: string };
type StoredFile = { name: string; type: string; text: string; base64?: string; projectPlace?: ProjectPlace };

type ChannelMessage =
  | { type: "alive"; tabId: string }
  | { type: "ask"; tabId: string; threadId?: string };

type Claim = {
  refused: boolean;
  /** Reads and removes at once, so what an owner sent since the claim is not sent again. */
  result: Promise<(() => QueuedPrompt[]) | null>;
};

// account-transition.ts clears "unsloth" keys on an account switch.
const KEY_PREFIX = "unsloth_prompt_queue:";
const CLAIM_WAIT_MS = 200;
// localStorage holds about 5 MB for the whole app, so larger files go to the drafts' file store.
const MAX_INLINE_FILE_BYTES = 100_000;
// Another tab's newest reference may not be visible in this one yet.
const UNUSED_FILES_AGE_MS = 60_000;

const tabId = `${Date.now()}-${Math.random()}`;
const savedQueues = new Map<string, { signature: string; written: boolean }>();
const itemsInFileStore = new Set<string>();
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
      projectPlace: projectPlaceOf(file),
    };
  });
}

const fileKey = (itemId: string) => `${QUEUED_FILES_PREFIX}${itemId}`;

function dropStoredFiles(itemIds: Iterable<string>): void {
  for (const id of itemIds) {
    itemsInFileStore.delete(id);
    void keepDraftFiles(fileKey(id), []);
  }
}

function serializeItem(threadId: string, item: QueueItem, inline: boolean) {
  const { id, prompt, attachments, attachmentFiles } = item;
  if (!attachmentFiles?.length && !itemsInFileStore.has(id)) {
    return { prompt, attachments };
  }
  const bytes = attachmentFiles?.reduce((sum, { size }) => sum + size, 0) ?? 0;
  if (
    inline &&
    !itemsInFileStore.has(id) &&
    bytes <= MAX_INLINE_FILE_BYTES &&
    attachmentFiles?.every((file) => cachedTextAttachment(file) !== undefined)
  ) {
    return { prompt, attachments, files: serializeFiles(attachmentFiles) };
  }
  if (attachmentFiles?.length) {
    itemsInFileStore.add(id);
    // An image's content is its file again, a third larger.
    const withoutImages = JSON.stringify(attachments, (key, value) => (key === "image" ? undefined : value));
    const content = new File([withoutImages], "attachments.json", { lastModified: 0 });
    void keepDraftFiles(fileKey(id), [...attachmentFiles, content]).then(() => {
      // Another tab deleted the chat before this write landed.
      if (isPromptQueueTakenOver(threadId)) dropStoredFiles([id]);
    });
  }
  return { prompt, storedFiles: { id, names: attachments?.map(({ name }) => name) ?? [] } };
}

function restoreFile({ name, type, text, base64, projectPlace }: StoredFile): File {
  const bytes = base64 === undefined ? undefined : new Uint8Array(strToU8(atob(base64), true));
  const file = new File([bytes ?? text], name, { type });
  rememberTextAttachment(file, text, bytes);
  return withProjectPlace(file, projectPlace);
}

function readStoredQueue(key: string) {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(key) ?? "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item) =>
        typeof item?.prompt === "string" &&
        (item.attachments === undefined || Array.isArray(item.attachments)),
    );
  } catch {
    return [];
  }
}

function storedFileIds(keys: readonly string[]): string[] {
  return keys
    .flatMap(readStoredQueue)
    .flatMap(({ storedFiles }) => (typeof storedFiles?.id === "string" ? [storedFiles.id] : []));
}

async function loadStoredFiles(keys: readonly string[]) {
  const loaded = new Map<string, QueuedPrompt>();
  for (const id of storedFileIds(keys)) {
    const files = await savedDraftFiles(fileKey(id));
    try {
      const attachments = JSON.parse((await files.pop()?.text()) ?? "");
      if (attachments.length === files.length) {
        for (const [index, { content }] of attachments.entries()) {
          for (const part of content ?? []) {
            if (part.type === "image") part.image = await readChatImageDataURL(files[index]);
          }
        }
        loaded.set(id, { prompt: "", attachments, attachmentFiles: files });
      }
    } catch {
      // Reported as lost when the prompt comes back.
    }
  }
  return loaded;
}

function parseStoredQueue(key: string, loaded: ReadonlyMap<string, QueuedPrompt>): QueuedPrompt[] {
  try {
    return readStoredQueue(key).map(({ prompt, attachments, files, storedFiles }) => {
      if (storedFiles) {
        const found = loaded.get(storedFiles.id);
        return found ? { ...found, prompt } : { prompt, lostFiles: storedFiles.names };
      }
      return {
        prompt,
        ...(attachments && { attachments }),
        ...(files && { attachmentFiles: files.map(restoreFile) }),
      };
    });
  } catch {
    return [];
  }
}

export function savePromptQueues(
  queues: ReadonlyMap<string, readonly QueueItem[]>,
): void {
  for (const [threadId, items] of queues) {
    const signature = JSON.stringify(items.map((item) => [item.id, item.prompt, queuedPromptUnread(item)]));
    if (savedQueues.get(threadId)?.signature === signature) continue;
    if (isPromptQueueTakenOver(threadId)) continue;
    openChannel();
    const write = (inline: boolean) =>
      writeStorage(
        ownKey(threadId),
        JSON.stringify(items.map((item) => serializeItem(threadId, item, inline))),
      );
    const written = write(true) || write(false);
    savedQueues.set(threadId, { signature, written });
    if (!written) dropStoredFiles(items.map(({ id }) => id).filter((id) => itemsInFileStore.has(id)));
  }
  for (const threadId of [...savedQueues.keys()]) {
    if (queues.has(threadId)) continue;
    savedQueues.delete(threadId);
    writeStorage(ownKey(threadId), null);
  }
  if (itemsInFileStore.size === 0) return;
  const unsent = new Set([...queues.values()].flat().map(({ id }) => id));
  dropStoredFiles([...itemsInFileStore].filter((id) => !unsent.has(id)));
}

export function forgetPromptQueues(threadIds?: readonly string[]): void {
  const keys = savedKeys()
    .filter(({ threadId }) => !threadIds || threadIds.includes(threadId))
    .map(({ key }) => key);
  dropStoredFiles(storedFileIds(keys));
  for (const key of keys) writeStorage(key, null);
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
  void dropUnusedQueuedFiles(
    Date.now() - UNUSED_FILES_AGE_MS,
    () => new Set(storedFileIds(savedKeys().map(({ key }) => key)).map(fileKey)),
  );
  return [...new Set((await abandonedKeys()).map(({ threadId }) => threadId))];
}

export function claimPromptQueue(threadId: string): Claim["result"] {
  const pending = pendingClaims.get(threadId);
  if (pending) return pending.result;
  const claim: Claim = {
    refused: false,
    result: abandonedKeys(threadId).then(async (saved) => {
      const keys = saved
        .filter((item) => item.threadId === threadId)
        .map(({ key }) => key);
      const loaded = await loadStoredFiles(keys);
      pendingClaims.delete(threadId);
      if (claim.refused || keys.length === 0) return null;
      return () => {
        const prompts = keys.flatMap((key) => parseStoredQueue(key, loaded));
        const fileIds = storedFileIds(keys);
        for (const key of keys) writeStorage(key, null);
        // After the caller queued the prompts again, which stores the files under their new ids.
        queueMicrotask(() => dropStoredFiles(fileIds));
        return prompts;
      };
    }),
  };
  pendingClaims.set(threadId, claim);
  return claim.result;
}
