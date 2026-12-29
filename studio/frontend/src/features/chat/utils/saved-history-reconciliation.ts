// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ExportedMessageRepository, ThreadMessage } from "@assistant-ui/react";

import { withoutClaudeSteps } from "../claude-steps";
import { withoutGeminiContinuationReplay } from "../gemini-thought-replay";
import type { MessageRecord } from "../types";
import {
  readIncompleteInfo,
  restoredAssistantStatus,
} from "./continuation";
import {
  compareStoredMessages,
  createParentResolver,
  orderParentsFirst,
  resolveSavedBranchHead,
} from "./message-order";
import { revisionOf, withMessageRevision } from "./saved-context-usage";
import {
  generationNeedsRecovery,
  generationRawContent,
  isLiveGenerationRun,
  recoveredContentToImport,
} from "./chat-generation-recovery";

const refreshGenerations = new Map<string, number>();

export function beginSavedHistoryReconciliation(threadId: string): number {
  const generation = (refreshGenerations.get(threadId) ?? 0) + 1;
  refreshGenerations.set(threadId, generation);
  return generation;
}

export function isSavedHistoryReconciliationSuperseded(
  threadId: string,
  generation: number,
): boolean {
  return refreshGenerations.get(threadId) !== generation;
}

// Written together when a reply ends; checkpoints of a running one have no timing.
const REPLY_STATISTICS = ["timing", "serverTimings", "contextUsage", "responseDetails", "stopReason"];

function savedReplyStatistics(metadata: Record<string, unknown> | undefined): Record<string, unknown> {
  if (!metadata?.timing || readIncompleteInfo({ custom: metadata })?.reason === "cancelled") return {};
  return Object.fromEntries(
    REPLY_STATISTICS.flatMap((key) => (metadata[key] === undefined ? [] : [[key, metadata[key]]])),
  );
}

function contentProjectionKey(content: unknown): string {
  const { raw, carried } = generationRawContent(content);
  return `${raw}\0${JSON.stringify(carried)}`;
}

function runtimeCustom(
  message: ThreadMessage,
): Record<string, unknown> {
  const metadata = message.metadata as { custom?: Record<string, unknown> } | undefined;
  return metadata?.custom ?? {};
}

export function shouldReconcileOrdinaryStoredAssistant(options: {
  stored: MessageRecord;
  runtime: ThreadMessage;
  editingMessageId: string | null;
}): boolean {
  const { stored, runtime, editingMessageId } = options;
  if (stored.role !== "assistant" || runtime.role !== "assistant") {
    return false;
  }
  if (editingMessageId === stored.id) {
    return false;
  }
  if (runtime.status?.type === "running") {
    return false;
  }

  const storedMeta = (stored.metadata ?? {}) as Record<string, unknown>;
  const storedRunId = storedMeta.generationRunId;
  if (typeof storedRunId === "string") {
    if (isLiveGenerationRun(storedRunId)) {
      return false;
    }
    if (generationNeedsRecovery(storedMeta)) {
      return false;
    }
  }

  const runtimeMeta = runtimeCustom(runtime);
  const storedRevision = revisionOf(storedMeta);
  const runtimeRevision = revisionOf(runtimeMeta);
  if (storedRevision < runtimeRevision) return false;
  const runtimeRunId = runtimeMeta.generationRunId;
  if (typeof runtimeRunId === "string") {
    if (isLiveGenerationRun(runtimeRunId)) {
      return false;
    }
    if (generationNeedsRecovery(runtimeMeta)) {
      return false;
    }
  }

  if (storedRevision > runtimeRevision) return true;
  const storedKey = contentProjectionKey(stored.content);
  const runtimeKey = contentProjectionKey(runtime.content);
  return (
    storedKey !== runtimeKey ||
    readIncompleteInfo({ custom: storedMeta })?.reason !==
      readIncompleteInfo({ custom: runtimeMeta })?.reason
  );
}

export function reconcileOrdinarySavedMessagesInExport(
  exported: ExportedMessageRepository,
  storedMessages: readonly MessageRecord[],
  options: { editingMessageId: string | null },
): { messages: ExportedMessageRepository["messages"]; changed: boolean } {
  const storedById = new Map(storedMessages.map((message) => [message.id, message]));
  let changed = false;
  const messages = exported.messages.map((item) => {
    const stored = storedById.get(item.message.id);
    if (!stored) {
      return item;
    }
    if (
      !shouldReconcileOrdinaryStoredAssistant({
        stored,
        runtime: item.message,
        editingMessageId: options.editingMessageId,
      })
    ) {
      return item;
    }

    const custom = runtimeCustom(item.message);
    const storedRevision = revisionOf(stored.metadata);
    const edited = storedRevision > revisionOf(custom);
    const imported = edited
      ? stored.content
      : recoveredContentToImport(item.message.content, stored.content);
    const runtimeKey = contentProjectionKey(item.message.content);
    if (
      imported === item.message.content &&
      contentProjectionKey(stored.content) !== runtimeKey
    ) {
      // The stored snapshot is behind the view; keep the newer reply and status.
      return item;
    }

    const incomplete = readIncompleteInfo({ custom: stored.metadata });
    const statusChanged = incomplete?.reason !== readIncompleteInfo({ custom })?.reason;
    if (!edited && !statusChanged && contentProjectionKey(imported) === runtimeKey) {
      return item;
    }

    changed = true;
    const savedReplay = stored.metadata?.geminiContinuationReplay;
    const savedSteps = stored.metadata?.claudeSteps;
    const statistics = savedReplyStatistics(stored.metadata);
    const nextCustom = {
      ...custom,
      ...statistics,
      ...(statusChanged && { incomplete: incomplete ?? undefined }),
      ...(edited && { revision: storedRevision }),
      ...(edited && savedSteps !== undefined && { claudeSteps: savedSteps }),
      ...(edited && savedReplay !== undefined && { geminiContinuationReplay: savedReplay }),
    };
    const status = restoredAssistantStatus({ custom: nextCustom });
    const nextMetadata = {
      ...item.message.metadata,
      custom: nextCustom,
      ...(statistics.timing ? { timing: statistics.timing } : {}),
    };
    const metadata = edited && savedSteps === undefined ? withoutClaudeSteps(nextMetadata) : nextMetadata;
    return {
      ...item,
      message: {
        ...item.message,
        content: imported as ThreadMessage["content"],
        status,
        metadata: edited && savedReplay === undefined
          ? withoutGeminiContinuationReplay(metadata)
          : metadata,
      } as ThreadMessage,
    };
  });

  return { messages, changed };
}

export function appendExternalStoredTurns(
  exported: ExportedMessageRepository,
  storedMessages: readonly MessageRecord[],
  toThreadMessage: (record: MessageRecord) => ThreadMessage,
  idsAtRead?: ReadonlySet<string>,
  includeRoots = false,
  followNewest = false,
): ExportedMessageRepository | null {
  if (exported.messages.some((item) => item.message.status?.type === "running")) {
    return null;
  }
  const known = new Set(exported.messages.map((item) => item.message.id));
  // A local delete raced the read, so the snapshot still holds the removed rows.
  if (idsAtRead && [...idsAtRead].some((id) => !known.has(id))) return null;
  // Generation recovery streams the in-flight runs added here.
  const pending = storedMessages
    .filter((message) => !known.has(message.id))
    .sort((a, b) => a.createdAt - b.createdAt);
  const resolveParent = createParentResolver();
  const roots = new Set(
    [...storedMessages]
      .sort(compareStoredMessages)
      .filter((message) => resolveParent(message) === null && message.parentId === null)
      .map(({ id }) => id),
  );
  const appended: ExportedMessageRepository["messages"][number][] = [];
  let progressed = true;
  while (progressed) {
    progressed = false;
    for (const message of pending) {
      if (known.has(message.id)) continue;
      if (message.parentId ? !known.has(message.parentId) : !includeRoots && !roots.has(message.id)) continue;
      known.add(message.id);
      appended.push({ parentId: message.parentId ?? null, message: toThreadMessage(message) });
      progressed = true;
    }
  }
  if (appended.length === 0) return null;

  // Same leaf policy as the history loader; a head on another branch stays put.
  const newest = followNewest ? pending.filter(({ id }) => known.has(id)).at(-1)?.id : undefined;
  const leaf = resolveSavedBranchHead(
    [...storedMessages],
    newest ?? exported.headId ?? appended.at(-1)?.message.id,
    { explicitParents: includeRoots },
  );
  const headId = leaf && known.has(leaf) ? leaf : (exported.headId ?? null);
  return { ...exported, headId, messages: [...exported.messages, ...appended] };
}

function reconcileStoredTopology(
  exported: ExportedMessageRepository,
  storedMessages: readonly MessageRecord[],
  confirmedAtRead: ReadonlySet<string>,
): ExportedMessageRepository | null {
  const stored = new Map(storedMessages.map((message) => [message.id, message]));
  const oldParents = new Map(exported.messages.map((item) => [item.message.id, item.parentId]));
  const removed = new Set(
    [...oldParents.keys()].filter((id) => confirmedAtRead.has(id) && !stored.has(id)),
  );
  const survivingParent = (id: string | null | undefined) => {
    const seen = new Set<string>();
    while (id && removed.has(id) && !seen.has(id)) {
      seen.add(id);
      id = oldParents.get(id);
    }
    return id && !removed.has(id) ? id : null;
  };
  let changed = removed.size > 0;
  const remaining = exported.messages.filter(({ message }) => !removed.has(message.id));
  const messages = remaining.map((item) => {
    const parentId = survivingParent(item.parentId);
    if (item.parentId === parentId) return item;
    changed = true;
    const saved = stored.get(item.message.id);
    const savedRevision = saved?.parentId === parentId ? revisionOf(saved.metadata) : 0;
    const { metadata } = item.message;
    const revision = Math.max(savedRevision, revisionOf(metadata?.custom));
    return {
      parentId,
      message: {
        ...item.message,
        metadata: savedRevision
          ? { ...metadata, custom: { ...metadata?.custom, revision } }
          : withMessageRevision(metadata),
      } as ThreadMessage,
    };
  });
  if (!changed) return null;
  const ordered = orderParentsFirst(
    messages.map((item) => ({ id: item.message.id, parentId: item.parentId, item })),
  ).map(({ item }) => item);

  let headId = exported.headId;
  if (headId && removed.has(headId)) {
    const head = survivingParent(headId) ?? messages.at(-1)?.message.id;
    headId = resolveSavedBranchHead(
      messages.map(({ message, parentId }) => ({
        id: message.id, parentId, role: message.role, createdAt: message.createdAt.getTime(),
      })),
      head,
      { explicitParents: true },
    ) ?? null;
  }
  return { ...exported, headId, messages: ordered };
}

type ThreadImportExport = {
  export: () => ExportedMessageRepository;
  import: (data: ExportedMessageRepository) => void;
  getState?: () => {
    isRunning?: boolean;
    isLoading?: boolean;
    messages: readonly { composer?: { isEditing?: boolean } }[];
  };
};

type ReconcileView = {
  threadListItem: () => { getState: () => { remoteId?: string | null } };
  thread: () => ThreadImportExport;
};

export function reconcileOrdinarySavedMessagesInView(
  view: ReconcileView,
  threadId: string,
  storedMessages: readonly MessageRecord[],
  options: {
    editingMessageId: string | null;
    toThreadMessage: (record: MessageRecord) => ThreadMessage;
    idsAtRead?: ReadonlySet<string>;
    topology?: {
      messages: readonly MessageRecord[];
      confirmedAtRead: ReadonlySet<string>;
    };
    // A read begun mid-run predates its final save; the idle-gated watcher re-reads after.
    runningAtRead?: boolean;
    followNewest?: boolean;
  },
): boolean | undefined {
  if (options.runningAtRead || view.threadListItem().getState().remoteId !== threadId) {
    return false;
  }
  try {
    const thread = view.thread();
    // Import replaces the whole repository, including the live run or open prompt edit.
    const state = thread.getState?.();
    if (
      state?.isRunning ||
      state?.isLoading ||
      state?.messages.some((message) => message.composer?.isEditing)
    ) {
      return false;
    }
    const exported = thread.export();
    const { messages, changed } = reconcileOrdinarySavedMessagesInExport(
      exported,
      storedMessages,
      options,
    );
    const patched = { ...exported, messages };
    const extended =
      options.editingMessageId === null
        ? appendExternalStoredTurns(
            patched,
            storedMessages,
            options.toThreadMessage,
            options.idsAtRead,
            false,
            options.followNewest,
          )
        : null;
    const topology = options.editingMessageId === null && options.topology
      ? reconcileStoredTopology(
          extended ?? patched,
          options.topology.messages,
          options.topology.confirmedAtRead,
        )
      : null;
    if (!changed && !extended && !topology) {
      return false;
    }
    // Deleting the old root leaves the server's surviving turns as new roots.
    const regrown = topology
      ? appendExternalStoredTurns(topology, storedMessages, options.toThreadMessage, undefined, true)
      : null;
    thread.import(regrown ?? topology ?? extended ?? patched);
    return true;
  } catch {
    return undefined;
  }
}

/** Only the active thread reconciles; other mounted views stay idle. */
export function subscribeThreadSwitchRecovery(
  store: {
    subscribe: (
      listener: (
        state: { activeThreadId: string | null },
        prev: { activeThreadId: string | null },
      ) => void,
    ) => () => void;
  },
  ownsThread: (threadId: string) => boolean,
  recover: () => void,
  isLoading: () => boolean,
): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const unsubscribe = store.subscribe((state, prev) => {
    const next = state.activeThreadId;
    if (!next || next === prev.activeThreadId || !ownsThread(next)) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      // Initial history load already reads messages after checking for active runs.
      if (!isLoading()) recover();
    }, 0);
  });
  return () => {
    clearTimeout(timer);
    unsubscribe();
  };
}
