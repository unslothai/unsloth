// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_MARK_KEY,
  AUTH_TOKEN_KEY,
  getAuthSessionEpoch,
} from "@/features/auth";
import { useEffect, useRef, useState } from "react";
import {
  CHAT_HISTORY_REVISION_KEY,
  CHAT_HISTORY_UPDATED_EVENT,
  type ChatSearchMessages,
  batchListChatSearchMessages,
} from "../api/chat-api";
import { foldSearchText } from "../../../lib/search-match.ts";
import { splitMcpImages } from "../api/mcp-images";
import { isMcpUiToolResult } from "../mcp-apps/mcp-ui";
import type { MessageRecord } from "../types";
import { isCoalescedHistoryEvent } from "../utils/chat-history-revision";
import {
  listStoredChatMessages,
  listStoredChatThreads,
} from "../utils/chat-history-storage";
import {
  chatSearchHadRows,
  forgetChatSearchHasRows,
  rememberChatSearchHasRows,
} from "../utils/chat-search-history-hint";
import {
  collapseWhitespace,
  stripBase64Runs,
} from "../utils/chat-search-text.ts";
import {
  formatMcpToolName,
  mcpServerFromProvenance,
  mcpToolFromProvenance,
} from "../utils/mcp-tool-name";
import { attachmentsPastedText } from "../utils/pasted-text.ts";

export interface ChatSearchItem {
  type: "single" | "compare";
  id: string;
  title: string;
  userSearchText: string;
  searchText: string;
  createdAt: number;
  updatedAt?: number;
  projectId?: string | null;
  isFork?: boolean;
  /** Chats whose text is not in here: the server searches them. */
  unloadedThreadIds?: string[];
}

const THREAD_LIMIT = 200;
const THREADS_PER_BATCH = 20;
const SEARCH_REBUILD_DEBOUNCE_MS = 300;
const ROW_RELEASE_DELAY_MS = 300;

const BINARY_KEY = /b64|base64|^(images?|audio|video)$/i;

function searchableText(value: unknown, depth = 0, toolName?: string): string {
  if (typeof value === "string") {
    let text = splitMcpImages(value).text;
    const cut = text.indexOf("\n__IMAGES__:");
    if (cut !== -1) text = text.slice(0, cut);
    return stripBase64Runs(
      text.replace(/data:[^;,\s]+;base64,[A-Za-z0-9+/=]+/g, " "),
    );
  }
  if (value == null || depth > 4) return "";
  if (Array.isArray(value)) {
    return value.map((v) => searchableText(v, depth + 1)).join(" ");
  }
  if (typeof value === "object") {
    // Index what a widget result showed, not its up-to-1MB UI seed.
    if (depth === 0 && isMcpUiToolResult(value, toolName ?? "")) {
      return searchableText(value.text, 1);
    }
    const out: string[] = [];
    for (const [k, v] of Object.entries(value)) {
      if (!BINARY_KEY.test(k)) out.push(searchableText(v, depth + 1));
    }
    return out.join(" ");
  }
  return "";
}

// Mirrored in routes/chat_history.py by _search_view_message and _searchable_strings.
function extractText(message: MessageRecord): string {
  const content = message.content;
  const pasted = attachmentsPastedText(message.attachments);
  if (!Array.isArray(content)) return pasted;
  const parts: string[] = [];
  if (pasted) parts.push(pasted);
  for (const part of content) {
    if (!part || typeof part !== "object") continue;
    const p = part as Record<string, unknown>;
    if (
      (p.type === "text" || p.type === "reasoning") &&
      typeof p.text === "string"
    ) {
      parts.push(p.text);
    } else if (p.type === "thinking") {
      const t = typeof p.thinking === "string" ? p.thinking : p.text;
      if (typeof t === "string") parts.push(t);
    } else if (p.type === "tool-call") {
      if (typeof p.toolName === "string") parts.push(p.toolName);
      const mcpServer = mcpServerFromProvenance(p.provenance);
      if (mcpServer) {
        parts.push(mcpServer);
        const label =
          typeof p.toolName === "string"
            ? formatMcpToolName(
                p.toolName,
                mcpServer,
                mcpToolFromProvenance(p.provenance),
              )
            : null;
        if (label) parts.push(label);
      }
      const args = searchableText(
        typeof p.argsText === "string" ? p.argsText : p.args,
      );
      if (args) parts.push(args);
      const result = searchableText(
        p.result,
        0,
        typeof p.toolName === "string" ? p.toolName : undefined,
      );
      if (result) parts.push(result);
    } else if (p.type === "source") {
      for (const v of [p.title, p.url])
        if (typeof v === "string") parts.push(v);
    }
  }
  return collapseWhitespace(parts.join(" ")).trim();
}

interface ItemText {
  title: string;
  threadIds: string[];
  revisions: string[];
  empty: boolean;
  searchText: string;
  userSearchText: string;
}

const MAX_RECENT_ITEM_TEXT_CHARS = 16_000_000;
const RECENT_ITEM_TEXTS_MS = 10 * 60_000;

let itemTexts = new Map<string, ItemText>();
let itemTextsEpoch = -1;

function forgetItemTexts(): void {
  itemTexts = new Map();
}

// A new map per auth session, so an older session's build cannot store into it.
function readItemTexts(): Map<string, ItemText> {
  if (itemTextsEpoch !== getAuthSessionEpoch()) {
    itemTextsEpoch = getAuthSessionEpoch();
    forgetItemTexts();
  }
  return itemTexts;
}

export function trimItemTexts(maxChars = MAX_RECENT_ITEM_TEXT_CHARS): void {
  let total = 0;
  for (const [key, text] of itemTexts) {
    const chars =
      text.searchText.length +
      (text.userSearchText === text.searchText
        ? 0
        : text.userSearchText.length);
    if (total + chars > maxChars) itemTexts.delete(key);
    else total += chars;
  }
}

let itemTextsTimer: ReturnType<typeof setTimeout> | undefined;

function onItemTextsUsed(): void {
  clearTimeout(itemTextsTimer);
}

function onItemTextsUnused(): void {
  trimItemTexts();
  clearTimeout(itemTextsTimer);
  itemTextsTimer = setTimeout(
    () => trimItemTexts(MAX_CACHED_SEARCH_TEXT_CHARS),
    RECENT_ITEM_TEXTS_MS,
  );
}

function sameIds(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((id, i) => id === b[i]);
}

async function listSearchMessages(
  threadIds: string[],
  known: ReadonlyMap<string, string>,
  obsolete: () => boolean,
): Promise<ChatSearchMessages> {
  // One response for every thread can exceed V8's string cap and fail whole.
  const chunks: string[][] = [];
  for (let i = 0; i < threadIds.length; i += THREADS_PER_BATCH) {
    chunks.push(threadIds.slice(i, i + THREADS_PER_BATCH));
  }
  const messages: ChatSearchMessages["messages"] = new Map();
  const revisions: ChatSearchMessages["revisions"] = new Map();
  for (const batch of await Promise.all(
    chunks.map((ids) => batchListChatSearchMessages(ids, known, obsolete).catch(() => null)),
  )) {
    for (const [id, list] of batch?.messages ?? []) messages.set(id, list);
    for (const [id, revision] of batch?.revisions ?? []) {
      revisions.set(id, revision);
    }
  }
  return { messages, revisions };
}

const WORK_SLICE_MS = 8;

/** Nothing to wait for until a slice of work is over; then the page gets its turn. */
function workSlices(): () => Promise<void> | undefined {
  let start = performance.now();
  return () => {
    if (performance.now() - start <= WORK_SLICE_MS) return undefined;
    return new Promise((resolve) => {
      setTimeout(() => {
        start = performance.now();
        resolve();
      }, 0);
    });
  };
}

async function buildItemText(
  title: string,
  threadIds: string[],
  messagesByThread: ReadonlyMap<string, MessageRecord[]>,
  pause: () => Promise<void> | undefined,
  obsolete: () => boolean,
): Promise<Pick<ItemText, "empty" | "searchText" | "userSearchText">> {
  const merged: MessageRecord[] = [];
  for (const tid of threadIds) {
    const arr = messagesByThread.get(tid);
    if (arr) merged.push(...arr);
  }
  merged.sort((a, b) => b.createdAt - a.createdAt);

  const folded = foldSearchText(title);
  const userParts: string[] = [folded];
  const allParts: string[] = [folded];
  for (const m of merged) {
    const turn = pause();
    if (turn) await turn;
    if (obsolete()) break;
    const raw = extractText(m);
    if (!raw) continue;
    const text = foldSearchText(raw);
    allParts.push(text);
    if (m.role === "user") userParts.push(text);
  }
  const searchText = allParts.join(" ");
  return {
    empty: merged.length === 0,
    searchText,
    userSearchText:
      userParts.length === allParts.length ? searchText : userParts.join(" "),
  };
}

interface ChatSearchIndexBuild {
  items: ChatSearchItem[];
  complete: boolean;
}

export async function buildChatSearchIndex(
  obsolete = () => false,
): Promise<ChatSearchIndexBuild> {
  const listed = await listStoredChatThreads({ includeArchived: true });
  const active = listed.filter((thread) => !thread.archived);

  const itemThreadIds = new Map<
    string,
    {
      item: Omit<ChatSearchItem, "searchText" | "userSearchText">;
      threadIds: string[];
    }
  >();
  const seenPairs = new Set<string>();

  for (const t of active) {
    if (t.pairId) {
      if (seenPairs.has(t.pairId)) {
        const existing = itemThreadIds.get(t.pairId);
        if (existing) {
          existing.threadIds.push(t.id);
          existing.item.updatedAt = Math.max(
            existing.item.updatedAt ?? 0,
            t.updatedAt ?? t.createdAt,
          );
        }
        continue;
      }
      seenPairs.add(t.pairId);
      itemThreadIds.set(t.pairId, {
        item: {
          type: "compare",
          id: t.pairId,
          title: t.title,
          createdAt: t.createdAt,
          updatedAt: t.updatedAt ?? t.createdAt,
          projectId: t.projectId ?? null,
        },
        threadIds: [t.id],
      });
    } else {
      itemThreadIds.set(t.id, {
        item: {
          type: "single",
          id: t.id,
          title: t.title,
          createdAt: t.createdAt,
          updatedAt: t.updatedAt ?? t.createdAt,
          projectId: t.projectId ?? null,
          isFork: Boolean(t.forkedFromThreadId),
        },
        threadIds: [t.id],
      });
    }
  }

  const loadedThreadIds = active.slice(0, THREAD_LIMIT).map((t) => t.id);
  if (obsolete()) return { items: [], complete: false };

  const keptTexts = readItemTexts();
  const known = new Map<string, string>();
  const reusable = new Map<string, ItemText>();
  const loadedIds = new Set(loadedThreadIds);
  for (const [key, { item, threadIds }] of itemThreadIds) {
    const text = keptTexts.get(key);
    if (
      text === undefined ||
      text.title !== item.title ||
      !sameIds(
        text.threadIds,
        threadIds.filter((id) => loadedIds.has(id)),
      )
    ) {
      continue;
    }
    reusable.set(key, text);
    text.threadIds.forEach((id, i) => known.set(id, text.revisions[i]));
  }
  const { messages: messagesByThread, revisions } = await listSearchMessages(
    loadedThreadIds,
    known,
    obsolete,
  );
  const unchanged = (id: string) =>
    !messagesByThread.has(id) &&
    revisions.has(id) &&
    revisions.get(id) === known.get(id);
  // A changed compare side means refetching the unchanged side's messages too.
  const otherSides: string[] = [];
  for (const [key, text] of reusable) {
    if (text.threadIds.every(unchanged)) continue;
    reusable.delete(key);
    otherSides.push(...text.threadIds.filter(unchanged));
  }
  if (otherSides.length > 0 && !obsolete()) {
    const sides = await listSearchMessages(otherSides, new Map(), obsolete);
    for (const id of otherSides) revisions.delete(id);
    for (const [id, list] of sides.messages) messagesByThread.set(id, list);
    for (const [id, revision] of sides.revisions) revisions.set(id, revision);
  }
  const reusedIds = new Set(
    [...reusable.values()].flatMap((text) => text.threadIds),
  );
  let complete = true;

  const missingThreadIds = loadedThreadIds.filter(
    (threadId) => !messagesByThread.has(threadId) && !reusedIds.has(threadId),
  );
  for (let i = 0; i < missingThreadIds.length; i += THREADS_PER_BATCH) {
    if (obsolete()) return { items: [], complete: false };
    await Promise.all(
      missingThreadIds.slice(i, i + THREADS_PER_BATCH).map(async (id) => {
        const messages = await listStoredChatMessages(id).catch(() => {
          complete = false;
          return [];
        });
        messagesByThread.set(id, messages);
      }),
    );
  }

  const results: ChatSearchItem[] = [];
  const nextTexts = new Map<string, ItemText>();
  const pause = workSlices();
  for (const [key, { item, threadIds }] of itemThreadIds) {
    const turn = pause();
    if (turn) await turn;
    if (obsolete()) return { items: [], complete: false };
    const loaded = threadIds.filter((id) => loadedIds.has(id));
    const kept = reusable.get(key);
    const text = kept ?? (await buildItemText(item.title, loaded, messagesByThread, pause, obsolete));
    if (obsolete()) return { items: [], complete: false };
    for (const id of loaded) messagesByThread.delete(id);
    if (kept) {
      nextTexts.set(key, kept);
    } else if (loaded.length > 0 && loaded.every((id) => revisions.has(id))) {
      nextTexts.set(key, {
        ...text,
        title: item.title,
        threadIds: loaded,
        revisions: loaded.map((id) => revisions.get(id) ?? ""),
      });
    }
    if (text.empty && loaded.length === threadIds.length) continue;
    results.push({
      ...item,
      userSearchText: text.userSearchText,
      searchText: text.searchText,
      ...(loaded.length < threadIds.length && {
        unloadedThreadIds: threadIds.filter((id) => !loadedIds.has(id)),
      }),
    });
  }
  if (!obsolete() && readItemTexts() === keptTexts) itemTexts = nextTexts;

  results.sort((a, b) => b.createdAt - a.createdAt);
  return { items: results, complete };
}

const MAX_CACHED_SEARCH_TEXT_CHARS = 4_000_000;

let cachedIndex: ChatSearchItem[] | null = null;
let cachedIndexEpoch = -1;

// A second account must never see the previous user's chats.
function readCachedIndex(): ChatSearchItem[] | null {
  if (cachedIndexEpoch !== getAuthSessionEpoch()) {
    if (cachedIndexEpoch !== -1) forgetChatSearchHasRows();
    cachedIndex = null;
    cachedIndexEpoch = getAuthSessionEpoch();
  }
  return cachedIndex;
}

function cachedSearchTextChars(items: ChatSearchItem[]): number {
  let total = 0;
  for (const item of items) total += item.searchText.length;
  return total;
}

export function writeCachedIndex(next: ChatSearchItem[] | null): void {
  cachedIndexEpoch = getAuthSessionEpoch();
  cachedIndex =
    next !== null && cachedSearchTextChars(next) > MAX_CACHED_SEARCH_TEXT_CHARS
      ? null
      : next;
  // An invalidation keeps a "has rows" hint but forgets an "empty" one.
  if (next !== null) rememberChatSearchHasRows(next.length > 0);
  else if (chatSearchHadRows() === false) forgetChatSearchHasRows();
}

export function publishChatSearchBuild(
  build: ChatSearchIndexBuild,
): ChatSearchItem[] {
  if (build.complete) {
    writeCachedIndex(build.items);
  } else {
    cachedIndexEpoch = getAuthSessionEpoch();
    cachedIndex = null;
    if (build.items.length > 0) rememberChatSearchHasRows(true);
    else forgetChatSearchHasRows();
  }
  return build.items;
}

// Stream chunks must not keep postponing a pending structural refresh.
export function shouldPostponeSearchRebuild(
  structuralRebuildPending: boolean,
  event: Event,
): boolean {
  return !(structuralRebuildPending && isCoalescedHistoryEvent(event));
}

const SEARCH_SESSION_CHANGED_EVENT = "unsloth-chat-search-session-changed";

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    // An account switch elsewhere arrives only as a storage write.
    if (
      event.key === AUTH_SESSION_MARK_KEY ||
      (event.key === AUTH_TOKEN_KEY && event.newValue === null)
    ) {
      writeCachedIndex(null);
      forgetItemTexts();
      forgetChatSearchHasRows();
      window.dispatchEvent(new Event(CHAT_HISTORY_UPDATED_EVENT));
      window.dispatchEvent(new Event(SEARCH_SESSION_CHANGED_EVENT));
      return;
    }
    if (event.key !== CHAT_HISTORY_REVISION_KEY) return;
    writeCachedIndex(null);
    window.dispatchEvent(new Event(CHAT_HISTORY_UPDATED_EVENT));
  });
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    forgetItemTexts();
    forgetChatSearchHasRows();
  });
}

export function chatSearchIndexHasRows(): boolean | null {
  const cached = readCachedIndex();
  if (cached !== null) return cached.length > 0;
  return chatSearchHadRows();
}

export function useChatSearchIndex(enabled: boolean): {
  items: ChatSearchItem[];
  loading: boolean;
} {
  const [items, setItems] = useState<ChatSearchItem[]>(
    () => readCachedIndex() ?? [],
  );
  const [loading, setLoading] = useState(false);
  const requestSeqRef = useRef(0);

  // Discard during render: an effect runs after commit and would paint stale rows.
  const [wasEnabled, setWasEnabled] = useState(enabled);
  if (enabled !== wasEnabled) {
    setWasEnabled(enabled);
    if (enabled && readCachedIndex() === null) {
      if (items.length > 0) setItems([]);
      if (!loading) setLoading(true);
    }
  }

  useEffect(() => {
    if (!enabled) {
      setLoading(false);
      let release: ReturnType<typeof setTimeout> | null = null;
      const scheduleRelease = () => {
        // Never postponed: a stream invalidates per chunk.
        if (release !== null) return;
        release = setTimeout(() => {
          release = null;
          if (readCachedIndex() !== null) return;
          setItems((prev) => (prev.length > 0 ? [] : prev));
        }, ROW_RELEASE_DELAY_MS);
      };
      scheduleRelease();
      // Drop only the cache: clearing state re-renders per streaming chunk.
      const invalidate = () => {
        writeCachedIndex(null);
        scheduleRelease();
      };
      window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, invalidate);
      return () => {
        if (release !== null) clearTimeout(release);
        window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, invalidate);
      };
    }
    let cancelled = false;
    let debounceTimer: ReturnType<typeof setTimeout> | null = null;
    let rebuildPending = false;
    let structuralRebuildPending = false;

    const run = () => {
      const seq = ++requestSeqRef.current;
      const epoch = getAuthSessionEpoch();
      if (readCachedIndex() === null) setLoading(true);
      buildChatSearchIndex(
        () =>
          cancelled ||
          seq !== requestSeqRef.current ||
          epoch !== getAuthSessionEpoch(),
      )
        .then((build) => {
          if (cancelled || seq !== requestSeqRef.current) return;
          if (epoch !== getAuthSessionEpoch()) return;
          const result = publishChatSearchBuild(build);
          if (debounceTimer === null) {
            rebuildPending = false;
            structuralRebuildPending = false;
          }
          setItems(result);
        })
        .catch(() => {
          if (cancelled || seq !== requestSeqRef.current) return;
          // A failed rebuild must not keep a snapshot listing deleted chats.
          if (rebuildPending) writeCachedIndex(null);
          setItems(readCachedIndex() ?? []);
        })
        .finally(() => {
          if (cancelled || seq !== requestSeqRef.current) return;
          setLoading(false);
        });
    };

    const scheduleRebuild = (event: Event) => {
      rebuildPending = true;
      const structural = !isCoalescedHistoryEvent(event);
      if (structural) {
        structuralRebuildPending = true;
        requestSeqRef.current += 1;
      }
      if (
        debounceTimer !== null &&
        !shouldPostponeSearchRebuild(structuralRebuildPending, event)
      ) {
        return;
      }
      if (debounceTimer !== null) clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => {
        debounceTimer = null;
        structuralRebuildPending = false;
        if (!cancelled) run();
      }, SEARCH_REBUILD_DEBOUNCE_MS);
    };

    const onSessionChanged = () => {
      if (cancelled) return;
      if (debounceTimer !== null) {
        clearTimeout(debounceTimer);
        debounceTimer = null;
      }
      setItems([]);
      run();
    };

    onItemTextsUsed();
    run();
    window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, scheduleRebuild);
    window.addEventListener(SEARCH_SESSION_CHANGED_EVENT, onSessionChanged);
    return () => {
      cancelled = true;
      if (debounceTimer !== null) clearTimeout(debounceTimer);
      // Closing cancels a queued rebuild: drop the cache, keep rows for exit.
      if (rebuildPending) writeCachedIndex(null);
      onItemTextsUnused();
      window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, scheduleRebuild);
      window.removeEventListener(
        SEARCH_SESSION_CHANGED_EVENT,
        onSessionChanged,
      );
    };
  }, [enabled]);

  return { items, loading };
}
