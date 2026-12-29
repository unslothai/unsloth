// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { reserveKeepaliveBody } from "@/lib/keepalive-budget";

export type LivePageRow = {
  messageId: string;
  pageKey: string;
  startMark: boolean;
  height: number | null;
  data: Record<string, string> | null;
};
export type LivePageChanges = Partial<Pick<LivePageRow, "startMark" | "height" | "data">>;
export type LivePageSaveFailure = "notSaved" | "tooLarge" | "noAnswer";

const pagesUrl = (threadId: string) => `/api/chat/threads/${encodeURIComponent(threadId)}`;

export async function readLivePages(threadId: string, signal?: AbortSignal): Promise<LivePageRow[] | null> {
  const response = await authFetch(`${pagesUrl(threadId)}/live-pages`, { signal });
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`live pages: ${response.status}`);
  return ((await response.json()) as { pages: LivePageRow[] }).pages;
}

const writer = crypto.randomUUID();
let seq = 0;

export async function saveLivePage(
  threadId: string,
  messageId: string,
  pageKey: string,
  changes: LivePageChanges,
  { signal, keepalive = false }: { signal?: AbortSignal; keepalive?: boolean } = {},
): Promise<LivePageRow | LivePageSaveFailure> {
  const body = JSON.stringify(changes);
  const release = keepalive ? reserveKeepaliveBody(body) : null;
  try {
    const response = await authFetch(
      `${pagesUrl(threadId)}/messages/${encodeURIComponent(messageId)}/live-pages/${pageKey}?writer=${writer}&seq=${++seq}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body,
        signal,
        keepalive: release !== null,
      },
    );
    if (response.ok) return (await response.json()) as LivePageRow;
    if (response.status === 404) return "notSaved";
    return response.status === 413 || response.status === 422 ? "tooLarge" : "noAnswer";
  } catch {
    return "noAnswer";
  } finally {
    release?.();
  }
}
