// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type LearnedMemory,
  requestLearnedMemory,
} from "@/features/settings/api/learned-memory";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { mainThreadId, useChatSplitStore } from "../stores/chat-split-store";
import { useContextReportStore } from "../stores/context-report-store";
import { ensureStoredChatThread, listStoredChatThreads } from "./chat-history-storage";
import { refreshContextUsage } from "./refresh-context-usage";

export type MemoryChat = { threadId?: string; pairId?: string };

async function createdThreads({ threadId, pairId }: MemoryChat): Promise<string[]> {
  if (pairId) return (await listStoredChatThreads({ pairId })).map(({ id }) => id);
  if (!threadId) return [];
  await ensureStoredChatThread(threadId);
  return [threadId];
}

const threadQuery = (threadId: string) =>
  new URLSearchParams({ thread_id: threadId }).toString();

export async function loadChatMemory(
  chat: MemoryChat,
  projectId: string | null,
): Promise<LearnedMemory> {
  const created = await createdThreads(chat);
  const queries = created.length
    ? created.map(threadQuery)
    : [projectId ? new URLSearchParams({ project_id: projectId }).toString() : ""];
  const loaded = await Promise.all(queries.map((query) => requestLearnedMemory(query)));
  const waiting =
    created.length < (chat.pairId ? 2 : 1) &&
    useChatRuntimeStore.getState().draftMemoryOff.includes(chat.pairId ?? "");
  return {
    ...loaded[0],
    thread_enabled: !waiting && loaded.every((memory) => memory.thread_enabled),
  };
}

async function setChatMemory(chat: MemoryChat, on: boolean): Promise<void> {
  const { setDraftMemoryOff } = useChatRuntimeStore.getState();
  // Before the lookup: a comparison can create its second thread meanwhile.
  if (!chat.threadId) setDraftMemoryOff(!on, chat.pairId);
  const created = await createdThreads(chat);
  await Promise.all(
    created.map((id) => requestLearnedMemory(threadQuery(id), { thread_enabled: on })),
  );
}

function recount(): void {
  useContextReportStore.getState().setBreakdown(null, null);
  void refreshContextUsage({ invalidate: true });
}

export async function turnMemoryOffForChat(chat: MemoryChat): Promise<void> {
  await setChatMemory(chat, false);
  recount();
}

export async function turnMemoryOn(
  chat: MemoryChat,
  before: Pick<LearnedMemory, "enabled" | "thread_enabled">,
): Promise<(() => Promise<void>) | null> {
  const draft = useChatRuntimeStore.getState().draftEpoch;
  if (!before.thread_enabled) await setChatMemory(chat, true);
  if (!before.enabled) await requestLearnedMemory("", { enabled: true });
  recount();
  if (before.enabled) return null;
  return async () => {
    await requestLearnedMemory("", { enabled: false });
    const state = useChatRuntimeStore.getState();
    const sameDraft = draft === state.draftEpoch &&
      mainThreadId(state.activeThreadId, useChatSplitStore.getState()) === null;
    if (!before.thread_enabled && (chat.threadId || chat.pairId || sameDraft)) {
      await setChatMemory(chat, false);
    }
    recount();
  };
}
