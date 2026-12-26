// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, hasAuthToken } from "@/features/auth";
import { TEMPORARY_CHAT_PREFIX, browserAccountKey } from "@/lib/account-transition";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { isThreadIncognito } from "./chat-history-storage";

const FIRST_RETRY_MS = 15_000;
const LAST_RETRY_MS = 30 * 60_000;

const open = new Set<string>();
let leftRetry: ReturnType<typeof setTimeout> | undefined;

const keyOf = (id: string) => `${TEMPORARY_CHAT_PREFIX}${browserAccountKey()}:${id}`;

/** The lock goes with the page, also in a crash, so a record without one is a chat that is gone. */
export function holdTemporaryChat(id: string): void {
  if (open.has(id)) return;
  open.add(id);
  const key = keyOf(id);
  void navigator.locks
    ?.request(key, () => {
      if (open.has(id)) localStorage.setItem(key, "");
      return new Promise(() => {});
    })
    .catch(() => undefined);
}

export function keepTemporaryChat(id: string): void {
  open.delete(id);
  localStorage.removeItem(keyOf(id));
}

async function removeOutputs(ids: string[]): Promise<void> {
  if (ids.length === 0 || !hasAuthToken()) return;
  const keys = ids.map(keyOf);
  const response = await authFetch("/api/chat/temporary/ended", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ids }),
    keepalive: true,
  });
  if (!response.ok) return;
  const { kept } = (await response.json()) as { kept: string[] };
  ids.forEach((id, i) => {
    if (kept.includes(id)) return;
    open.delete(id);
    localStorage.removeItem(keys[i]);
  });
}

export async function endTemporaryChat(id: string | undefined, retryMs = FIRST_RETRY_MS): Promise<void> {
  if (!id || !isThreadIncognito(id)) return;
  // Until its request arrives, a reply is unknown to the server, and maybe not held here yet.
  if (useChatRuntimeStore.getState().cancelByThreadId[id]) {
    setTimeout(endTemporaryChat, 1000, id, retryMs);
    return;
  }
  if (!open.has(id)) return;
  await removeOutputs([id]).catch(() => undefined);
  if (open.has(id) && retryMs <= LAST_RETRY_MS) setTimeout(endTemporaryChat, retryMs, id, retryMs * 2);
}

export function endLeftTemporaryChats(retryMs = FIRST_RETRY_MS): void {
  clearTimeout(leftRetry);
  const prefix = keyOf("");
  for (const key of Object.keys(localStorage)) {
    if (!key.startsWith(prefix)) continue;
    void navigator.locks
      ?.request(key, { ifAvailable: true }, async (lock) => {
        if (!lock) return;
        await removeOutputs([key.slice(prefix.length)]).catch(() => undefined);
        if (localStorage.getItem(key) === null || retryMs > LAST_RETRY_MS) return;
        clearTimeout(leftRetry);
        leftRetry = setTimeout(endLeftTemporaryChats, retryMs, retryMs * 2);
      })
      .catch(() => undefined);
  }
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", (event) => {
    // A persisted page can come back with its chat.
    if (!event.persisted) void removeOutputs([...open].filter(isThreadIncognito)).catch(() => undefined);
  });
}
