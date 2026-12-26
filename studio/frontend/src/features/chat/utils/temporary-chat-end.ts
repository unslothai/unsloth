// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, hasAuthToken } from "@/features/auth";
import { TEMPORARY_CHAT_PREFIX, browserAccountKey } from "@/lib/account-transition";
import { isThreadIncognito } from "./chat-history-storage";

const FIRST_RETRY_MS = 15_000;
const LAST_RETRY_MS = 30 * 60_000;

const open = new Set<string>();
const ended = new Set<string>();
let retry: ReturnType<typeof setTimeout> | undefined;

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

/** The chat was saved: what it left on disk is a saved chat's now. */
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
    ended.delete(id);
    localStorage.removeItem(keys[i]);
  });
}

function removeEnded(nextRetryMs = FIRST_RETRY_MS): void {
  clearTimeout(retry);
  void removeOutputs([...ended])
    .catch(() => undefined)
    .then(() => {
      // A reply still being written, or a file open on Windows.
      if (ended.size > 0 && nextRetryMs <= LAST_RETRY_MS)
        retry = setTimeout(() => removeEnded(nextRetryMs * 2), nextRetryMs);
    });
}

export function endTemporaryChat(id: string | undefined): void {
  if (!id || !open.has(id) || !isThreadIncognito(id)) return;
  ended.add(id);
  removeEnded();
}

/** For chats whose page went away without a sign; one open in another window keeps its lock. */
export function endLeftTemporaryChats(): void {
  const prefix = keyOf("");
  for (const key of Object.keys(localStorage)) {
    if (!key.startsWith(prefix)) continue;
    void navigator.locks
      ?.request(key, { ifAvailable: true }, (lock) =>
        lock ? removeOutputs([key.slice(prefix.length)]) : undefined,
      )
      .catch(() => undefined);
  }
}

if (typeof window !== "undefined") {
  window.addEventListener("pagehide", (event) => {
    // A persisted page can come back with its chat.
    if (!event.persisted) void removeOutputs([...open].filter(isThreadIncognito)).catch(() => undefined);
  });
}
