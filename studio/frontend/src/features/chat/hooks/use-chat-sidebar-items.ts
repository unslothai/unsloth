// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { getAuthSessionEpoch } from "@/features/auth";
import { translate } from "@/i18n";
import { keepUnchanged } from "@/lib/keep-unchanged";
import { firstFew, nameFailures } from "@/lib/name-failures";
import { settleEach } from "@/lib/settle-each";
import {
  CHAT_HISTORY_UPDATED_EVENT,
  isChatNotArchived,
  notifyChatHistoryUpdated,
} from "../api/chat-api";
import { useBookmarkedTurnsStore } from "../stores/bookmarked-turns-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { applyTemporaryChatDefault } from "../utils/temporary-chat-default";
import type { ThreadRecord } from "../types";
import {
  deleteStoredChatThreads,
  isExpectedBackgroundChatStorageError,
  listStoredChatThreads,
  listStoredChatThreadsWithMessages,
  updateStoredChatThread,
} from "../utils/chat-history-storage";
import { clearBranchHead } from "../utils/branch-head";
import {
  clearComposerDraft,
  closeComposerDraft,
  reopenComposerDraft,
} from "../utils/composer-draft";
import { offerToDeleteKeptSandboxes } from "../utils/offer-kept-sandbox-files";
import { stopChatThread } from "../utils/stop-chat-thread";
import {
  markChatThreadsDeleted,
  notifyChatThreadsDeleted,
  removeChatThreadTombstones,
} from "../utils/chat-thread-tombstones";
import { requestPromptQueueStop } from "../utils/prompt-queue-boundary";
import { repairLegacyChatTitles } from "../utils/repair-legacy-chat-titles";

export interface SidebarItem {
  type: "single" | "compare";
  id: string;
  threadIds?: string[];
  title: string;
  createdAt: number;
  updatedAt: number;
  modifiedAt?: number;
  modelIds?: string[];
  isFork?: boolean;
  isScheduled?: boolean;
  projectId?: string | null;
  sleepUntil?: number | null;
  sleepEvent?: string | null;
  wokeAt?: number | null;
}

function sleepOf(thread: ThreadRecord): Pick<SidebarItem, "sleepUntil" | "sleepEvent"> {
  return {
    ...(thread.sleepUntil ? { sleepUntil: thread.sleepUntil } : {}),
    ...(thread.sleepEvent ? { sleepEvent: thread.sleepEvent } : {}),
  };
}

function lastActivityAt(thread: ThreadRecord): number {
  return thread.updatedAt ?? thread.createdAt;
}

export function groupThreads(
  threads: ThreadRecord[],
  archived = false,
): SidebarItem[] {
  const items: SidebarItem[] = [];
  const pairItems = new Map<string, SidebarItem>();

  for (const t of threads) {
    // Legacy threads may have archived undefined or null; treat missing as false.
    if (Boolean(t.archived) !== archived) {
      continue;
    }
    if (t.pairId) {
      const existing = pairItems.get(t.pairId);
      if (existing) {
        existing.createdAt = Math.max(existing.createdAt, t.createdAt);
        existing.updatedAt = Math.max(existing.updatedAt, lastActivityAt(t));
        if (t.modifiedAt) existing.modifiedAt = Math.max(existing.modifiedAt ?? 0, t.modifiedAt);
        if (t.modelId && !existing.modelIds?.includes(t.modelId)) {
          existing.modelIds = [...(existing.modelIds ?? []), t.modelId];
        }
        existing.threadIds?.push(t.id);
        if (t.sleepUntil) existing.sleepUntil = Math.max(existing.sleepUntil ?? 0, t.sleepUntil);
        if (t.sleepEvent) existing.sleepEvent = t.sleepEvent;
        continue;
      }
      const item: SidebarItem = {
        type: "compare",
        id: t.pairId,
        threadIds: [t.id],
        title: t.title,
        createdAt: t.createdAt,
        updatedAt: lastActivityAt(t),
        ...(t.modifiedAt ? { modifiedAt: t.modifiedAt } : {}),
        ...(t.modelId ? { modelIds: [t.modelId] } : {}),
        projectId: t.projectId ?? null,
        ...sleepOf(t),
      };
      pairItems.set(t.pairId, item);
      items.push(item);
    } else if (!t.pairId) {
      items.push({
        type: "single",
        id: t.id,
        threadIds: [t.id],
        title: t.title,
        createdAt: t.createdAt,
        updatedAt: lastActivityAt(t),
        ...(t.modifiedAt ? { modifiedAt: t.modifiedAt } : {}),
        ...(t.modelId ? { modelIds: [t.modelId] } : {}),
        isFork: Boolean(t.forkedFromThreadId),
        ...(t.scheduledTaskId ? { isScheduled: true } : {}),
        projectId: t.projectId ?? null,
        ...sleepOf(t),
      });
    }
  }

  return items.sort((a, b) => b.updatedAt - a.updatedAt);
}

// Streaming fires the history event per chunk; debounce and discard stale responses.
const SIDEBAR_REFRESH_DEBOUNCE_MS = 300;

export function useChatSidebarItems(options?: {
  projectId?: string | null;
  enabled?: boolean;
  requireMessages?: boolean;
}) {
  // Same object while nothing changed: effects that depend on it and set state would loop forever.
  const [chats, setChats] = useState<{ items: SidebarItem[]; archivedItems: SidebarItem[] }>({
    items: [],
    archivedItems: [],
  });
  const [loaded, setLoaded] = useState(false);
  const enabled = options?.enabled ?? true;
  const requireMessages = options?.requireMessages ?? true;

  useEffect(() => {
    if (!enabled) {
      return;
    }

    let cancelled = false;
    let pendingTimer: ReturnType<typeof setTimeout> | null = null;
    let requestSeq = 0;

    async function doLoad(seq: number) {
      try {
        const listThreads = requireMessages
          ? listStoredChatThreadsWithMessages
          : listStoredChatThreads;
        const threads = await listThreads({
          includeArchived: true,
          projectId: options?.projectId,
        });
        if (cancelled || seq !== requestSeq) return;
        setChats((before) => {
          const items = keepUnchanged(groupThreads(threads), before.items);
          const archivedItems = keepUnchanged(groupThreads(threads, true), before.archivedItems);
          return items === before.items && archivedItems === before.archivedItems
            ? before
            : { items, archivedItems };
        });
        setLoaded(true);
        void repairLegacyChatTitles(threads).catch(() => undefined);
      } catch (error) {
        if (isExpectedBackgroundChatStorageError(error)) {
          return;
        }
        if (!cancelled) throw error;
      }
    }

    function load() {
      if (pendingTimer !== null) clearTimeout(pendingTimer);
      pendingTimer = setTimeout(() => {
        pendingTimer = null;
        requestSeq += 1;
        void doLoad(requestSeq);
      }, SIDEBAR_REFRESH_DEBOUNCE_MS);
    }

    requestSeq += 1;
    void doLoad(requestSeq);
    window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, load);
    return () => {
      cancelled = true;
      if (pendingTimer !== null) clearTimeout(pendingTimer);
      window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, load);
    };
  }, [enabled, options?.projectId, requireMessages]);

  const canCompare = useChatRuntimeStore((s) => Boolean(s.params.checkpoint));

  return { ...chats, canCompare, loaded };
}

function cancelIfRunning(threadId: string): void {
  // cancelByThreadId cannot reach background threads; a deleted chat must stop.
  stopChatThread(threadId);
}

const chatDeleted = () => translate("messageActions.toast.chatDeleted");

/** Acts on every chat, a few at a time. The error names the ones that failed. */
export async function eachChat<T extends { title: string }>(
  chats: readonly T[],
  act: (chat: T) => Promise<unknown>,
  atOnce?: number,
): Promise<{ done: T[]; error?: Error }> {
  const epoch = getAuthSessionEpoch();
  const signedOut = () =>
    getAuthSessionEpoch() === epoch
      ? undefined
      : new Error(translate("library.toast.signedOutBeforeSave"));
  const results = await settleEach(
    chats,
    async (chat) => {
      // Another account may have signed in while this one waited.
      const left = signedOut();
      if (left) throw left;
      await act(chat);
    },
    atOnce,
  );
  const done: T[] = [];
  const failures: { name: string; reason: unknown }[] = [];
  results.forEach((result, i) => {
    if (result.status === "fulfilled") done.push(chats[i]);
    else failures.push({ name: chats[i].title, reason: result.reason });
  });
  if (failures.length === 0) return { done };
  if (chats.length === 1) return { done, error: failures[0].reason as Error };
  // The next account must not read the names.
  return { done, error: signedOut() ?? new Error(nameFailures(failures)) };
}

/** eachChat, but the error is thrown, once every write is done. */
export async function writeEachChat<T extends { title: string }>(
  chats: readonly T[],
  write: (chat: T) => Promise<unknown>,
): Promise<void> {
  const { error } = await eachChat(chats, write);
  if (error) throw error;
}

export async function renameChatItem(
  item: SidebarItem,
  nextTitle: string,
): Promise<void> {
  const trimmed = nextTitle.trim();
  if (!trimmed || trimmed === item.title) return;

  if (item.type === "single") {
    await updateStoredChatThread(item.id, { title: trimmed });
    return;
  }

  const threads = await listStoredChatThreads({
    pairId: item.id,
    includeArchived: true,
  });
  await writeEachChat(threads, ({ id }) =>
    updateStoredChatThread(id, { title: trimmed }),
  );
}

async function collectItemThreads(
  items: SidebarItem[],
  args: { includeArchived?: boolean } = {},
): Promise<{ id: string; title: string }[]> {
  const threads = new Map<string, { id: string; title: string }>();
  for (const item of items) {
    const { id, title } = item;
    if (item.type === "single") {
      threads.set(id, { id, title });
      continue;
    }
    const pair = await listStoredChatThreads({ pairId: id, ...args });
    for (const thread of pair) threads.set(thread.id, { id: thread.id, title });
  }
  return [...threads.values()];
}

export async function archiveChatItems(
  items: SidebarItem[],
  activeId: string | undefined,
  onSelect: (view: { mode: "single"; newThreadNonce: string }) => void,
): Promise<void> {
  const threads = await collectItemThreads(items, { includeArchived: true });

  requestPromptQueueStop(threads.map(({ id }) => id));

  for (const { id } of threads) {
    cancelIfRunning(id);
  }

  await writeEachChat(threads, ({ id }) =>
    updateStoredChatThread(id, { archived: true }, { ifDeleted: chatDeleted() }),
  );

  if (activeId !== undefined && items.some((item) => item.id === activeId)) {
    useChatRuntimeStore.getState().setActiveThreadId(null);
    applyTemporaryChatDefault();
    onSelect({ mode: "single", newThreadNonce: crypto.randomUUID() });
  }

  notifyChatHistoryUpdated();
}

export async function archiveChatItem(
  item: SidebarItem,
  activeId: string | undefined,
  onSelect: (view: { mode: "single"; newThreadNonce: string }) => void,
): Promise<void> {
  return archiveChatItems([item], activeId, onSelect);
}

export async function archiveAllChatItems(
  activeId?: string,
  onSelect?: (view: { mode: "single"; newThreadNonce: string }) => void,
): Promise<number> {
  const threads = await listStoredChatThreads({ includeArchived: true });
  const toArchive = threads.filter((t) => !t.archived);
  if (toArchive.length === 0) return 0;

  requestPromptQueueStop(toArchive.map((thread) => thread.id));
  for (const t of toArchive) cancelIfRunning(t.id);

  try {
    await writeEachChat(toArchive, (t) =>
      updateStoredChatThread(t.id, { archived: true }, { notify: false, ifDeleted: chatDeleted() }),
    );
  } catch (error) {
    notifyChatHistoryUpdated();
    throw error;
  }

  const archivedActive =
    activeId !== undefined &&
    toArchive.some(
      (thread) => thread.id === activeId || thread.pairId === activeId,
    );
  if (archivedActive) {
    useChatRuntimeStore.getState().setActiveThreadId(null);
    applyTemporaryChatDefault();
    onSelect?.({ mode: "single", newThreadNonce: crypto.randomUUID() });
  }

  notifyChatHistoryUpdated();
  return groupThreads(toArchive).length;
}

export type ChatSleepTarget = { until: number } | { event: "run" };

export async function sleepChatItems(
  items: SidebarItem[],
  target: ChatSleepTarget,
  activeId: string | undefined,
  onSelect: (view: { mode: "single"; newThreadNonce: string }) => void,
): Promise<void> {
  const threads = await collectItemThreads(items, { includeArchived: false });
  const patch =
    "until" in target
      ? { sleepUntil: target.until, sleepEvent: null }
      : { sleepUntil: null, sleepEvent: target.event };
  const { error } = await eachChat(threads, ({ id }) =>
    updateStoredChatThread(id, patch, { notify: false }),
  );
  if (error) {
    notifyChatHistoryUpdated();
    throw error;
  }
  if (activeId !== undefined && items.some((item) => item.id === activeId)) {
    useChatRuntimeStore.getState().setActiveThreadId(null);
    applyTemporaryChatDefault();
    onSelect({ mode: "single", newThreadNonce: crypto.randomUUID() });
  }
  notifyChatHistoryUpdated();
}

export async function wakeChatItems(
  items: SidebarItem[],
  args: { arrivedAt?: number } = {},
): Promise<void> {
  const threads = await collectItemThreads(items, { includeArchived: false });
  const patch = {
    sleepUntil: null,
    sleepEvent: null,
    ...(args.arrivedAt !== undefined ? { updatedAt: args.arrivedAt } : {}),
  };
  const { error } = await eachChat(threads, ({ id }) =>
    updateStoredChatThread(id, patch, { notify: false }),
  );
  notifyChatHistoryUpdated();
  if (error) throw error;
}

export async function unarchiveChatItem(item: SidebarItem): Promise<void> {
  const threads = await collectItemThreads([item], { includeArchived: true });

  await writeEachChat(threads, ({ id }) =>
    updateStoredChatThread(id, { archived: false }, { ifDeleted: chatDeleted() }),
  );

  notifyChatHistoryUpdated();
}

export async function deleteChatItems(
  items: SidebarItem[],
  activeId: string | undefined,
  onSelect: (view: { mode: "single"; newThreadNonce: string }) => void,
  args: { deleteFiles?: boolean; archivedOnly?: boolean } = {},
) {
  const threadIds = (await collectItemThreads(items)).map(({ id }) => id);

  const stopReplies = () => {
    requestPromptQueueStop(threadIds);
    for (const id of threadIds) cancelIfRunning(id);
  };
  // A restored chat is kept, so its reply must go on too.
  if (!args.archivedOnly) stopReplies();

  const draftIds = [...threadIds, ...items.filter((i) => i.type !== "single").map((i) => i.id)];
  for (const id of draftIds) closeComposerDraft(id);

  // Quiet until the delete lands: a failed one restores the chats, browser tabs and all.
  markChatThreadsDeleted(threadIds, { quiet: true });
  notifyChatHistoryUpdated();

  if (activeId !== undefined && items.some((item) => item.id === activeId)) {
    useChatRuntimeStore.getState().setActiveThreadId(null);
    applyTemporaryChatDefault();
    onSelect({ mode: "single", newThreadNonce: crypto.randomUUID() });
  }

  try {
    const kept = await deleteStoredChatThreads(threadIds, args);
    if (args.archivedOnly) stopReplies();
    notifyChatThreadsDeleted(
      threadIds,
      items.filter((item) => item.type === "compare").map((item) => item.id),
    );
    // retain the head until deletion succeeds so a restored chat reopens on the same branch.
    for (const id of threadIds) clearBranchHead(id);
    useBookmarkedTurnsStore.getState().forgetThreads(threadIds);
    for (const id of draftIds) clearComposerDraft(id);
    // offer recovery for sandbox files that outlive a deleted chat and lose their sidebar entry.
    offerToDeleteKeptSandboxes(kept);
  } catch (error) {
    removeChatThreadTombstones(threadIds);
    for (const id of draftIds) reopenComposerDraft(id);
    notifyChatHistoryUpdated();
    throw error;
  }
}

export async function deleteChatItem(
  item: SidebarItem,
  activeId: string | undefined,
  onSelect: (view: { mode: "single"; newThreadNonce: string }) => void,
  args: { deleteFiles?: boolean } = {},
) {
  return deleteChatItems([item], activeId, onSelect, args);
}

const ARCHIVED_DELETE_GROUP = 50;

export async function deleteArchivedChatItems(
  items: SidebarItem[],
  activeId: string | undefined,
  onSelect: (view: { mode: "single"; newThreadNonce: string }) => void,
  args: { deleteFiles?: boolean } = {},
): Promise<{ done: SidebarItem[]; error?: Error }> {
  const done: SidebarItem[] = [];
  const remove = async (group: SidebarItem[]) => {
    try {
      await deleteChatItems(group, activeId, onSelect, { ...args, archivedOnly: true });
      done.push(...group);
    } catch (error) {
      if (!isChatNotArchived(error)) throw error;
      if (group.length > 1) for (const item of group) await remove([item]);
    }
  };
  const groups: { title: string; chats: SidebarItem[] }[] = [];
  for (let i = 0; i < items.length; i += ARCHIVED_DELETE_GROUP) {
    const chats = items.slice(i, i + ARCHIVED_DELETE_GROUP);
    groups.push({ title: firstFew(chats.map(({ title }) => title)), chats });
  }
  const { error } = await eachChat(groups, ({ chats }) => remove(chats), 1);
  return { done, error };
}
