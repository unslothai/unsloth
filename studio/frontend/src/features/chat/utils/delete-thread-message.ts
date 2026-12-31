// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Internal assistant-ui import, like lib/assistant-ui-message-wake.ts; re-test delete on upgrades. */
import { MessageRepository } from "@assistant-ui/core/internal";
import type {
  CompleteAttachment,
  ExportedMessageRepository,
  ThreadMessage,
} from "@assistant-ui/react";
import { ChatMessagesMissingError, getChatMessage, isLongChat, listChatMessages } from "../api/chat-api";
import type { MessageRecord } from "../types";
import {
  ensureStoredChatThread,
  isThreadIncognito,
  saveStoredChatMessage,
  syncStoredChatMessages,
} from "./chat-history-storage";
import {
  hasResearchMetadata,
  reconcileServerManagedMessages,
} from "./research-message-sync";
import { withMessageRevision } from "./saved-context-usage";

function snapshotContent(
  content: ThreadMessage["content"],
): ThreadMessage["content"] {
  if (typeof content === "string") {
    return content;
  }
  return Array.isArray(content)
    ? ([...content] as ThreadMessage["content"])
    : [];
}

// Epoch millis pass through; `getTime?.()` alone re-dated them to now.
function toEpochMillis(value: unknown): number {
  if (value instanceof Date) return value.getTime();
  return typeof value === "number" && Number.isFinite(value) ? value : Date.now();
}

function snapshotAttachments(
  attachments: readonly CompleteAttachment[] | undefined,
): readonly CompleteAttachment[] {
  return Array.isArray(attachments) ? [...attachments] : [];
}

export function exportedItemToRecord(
  threadId: string,
  parentId: string | null,
  message: ThreadMessage,
): MessageRecord {
  const content = snapshotContent(message.content);
  if (message.role === "user") {
    const attachments = snapshotAttachments(message.attachments);
    const custom = message.metadata?.custom;
    return {
      id: message.id,
      threadId,
      parentId: parentId ?? null,
      role: "user",
      content: content as Extract<ThreadMessage, { role: "user" }>["content"],
      ...(attachments.length > 0 && { attachments }),
      ...(custom && Object.keys(custom).length > 0 && { metadata: custom }),
      createdAt: toEpochMillis(message.createdAt),
    };
  }
  if (message.role === "system") {
    const custom = message.metadata?.custom;
    return {
      id: message.id,
      threadId,
      parentId: parentId ?? null,
      role: "system",
      content: content as Extract<
        ThreadMessage,
        { role: "system" }
      >["content"],
      ...(custom && Object.keys(custom).length > 0 && { metadata: custom }),
      createdAt: toEpochMillis(message.createdAt),
    };
  }
  const custom = (message.metadata?.custom ?? {}) as Record<string, unknown>;
  return {
    id: message.id,
    threadId,
    parentId: parentId ?? null,
    role: "assistant",
    content: content as Extract<
      ThreadMessage,
      { role: "assistant" }
    >["content"],
    ...(Object.keys(custom).length > 0 && { metadata: custom }),
    createdAt: toEpochMillis(message.createdAt),
  };
}

const SINGLE_READS = 8;

async function withStoredResearchMessages(
  remoteId: string,
  records: MessageRecord[],
  all: ExportedMessageRepository["messages"],
): Promise<MessageRecord[]> {
  const sent = new Set(records.map(({ id }) => id));
  const managed = new Set<string>();
  for (const { message, parentId } of all) {
    if (!hasResearchMetadata(message.metadata?.custom)) continue;
    if (!sent.has(message.id) && !(parentId && sent.has(parentId))) continue;
    managed.add(message.id);
    if (parentId) managed.add(parentId);
  }
  if (managed.size === 0) return records;
  await ensureStoredChatThread(remoteId);
  const read = async (): Promise<MessageRecord[]> => {
    if (records.length === all.length || managed.size > SINGLE_READS) return listChatMessages(remoteId);
    const rows = await Promise.all([...managed].map((id) => getChatMessage(remoteId, id)));
    return rows.filter((row) => row !== null);
  };
  // Use the backend copy and surface read failures; an unreconciled payload is rejected wholesale.
  const stored = await read().catch((error: unknown) => {
    throw new Error(
      `Could not read the stored research messages for thread ${remoteId} before syncing`,
      { cause: error },
    );
  });
  return reconcileServerManagedMessages(records, stored);
}

/** Chat and parent each message was last saved under. Messages are replaced, never mutated, so a hit needs no upload. */
const savedUnder = new WeakMap<ThreadMessage, string>();
const saveWhole = new Set<string>();

const place = (remoteId: string, parentId: string | null) => JSON.stringify([remoteId, parentId]);

export function noteMessagesStored(
  remoteId: string,
  items: ExportedMessageRepository["messages"],
): void {
  for (const { message, parentId } of items) savedUnder.set(message, place(remoteId, parentId));
}

export async function syncExportedRepositoryToBackend(
  remoteId: string,
  exp: ExportedMessageRepository,
  options: {
    pruneMissing?: boolean;
    deletedMessageIds?: string[];
    replyOnly?: boolean;
  } = {},
): Promise<void> {
  const reply = options.replyOnly
    ? exp.messages.find(
        ({ message }) => message.id === exp.headId && message.role === "assistant",
      )
    : undefined;
  if (reply) {
    await saveStoredChatMessage(
      exportedItemToRecord(remoteId, reply.parentId, reply.message),
    );
    return;
  }
  const deletes =
    options.pruneMissing === true || (options.deletedMessageIds?.length ?? 0) > 0;
  const save = async (items: ExportedMessageRepository["messages"]): Promise<void> => {
    const records = items.map(({ message, parentId }) =>
      exportedItemToRecord(remoteId, parentId, message),
    );
    const sent = new Set(items);
    const reconciled = await withStoredResearchMessages(remoteId, records, exp.messages);
    const written = !isThreadIncognito(remoteId);
    await syncStoredChatMessages(
      remoteId,
      reconciled,
      {
        pruneMissing: options.pruneMissing,
        deletedMessageIds: options.deletedMessageIds,
        echo: deletes,
        storedMessageIds: exp.messages
          .filter((item) => !sent.has(item))
          .map(({ message }) => message.id),
      },
    );
    if (written) noteMessagesStored(remoteId, items);
  };
  // Messages left out of a delete stay when the deleted ones are named; older servers drop them.
  const leavesOut = !deletes || (Boolean(options.deletedMessageIds?.length) && isLongChat(remoteId));
  if (!leavesOut || saveWhole.has(remoteId)) return save(exp.messages);
  try {
    await save(
      exp.messages.filter(
        ({ message, parentId }) => savedUnder.get(message) !== place(remoteId, parentId),
      ),
    );
  } catch (error) {
    if (!(error instanceof ChatMessagesMissingError)) throw error;
    saveWhole.add(remoteId);
    await save(exp.messages);
  }
}

type ThreadImportExport = {
  export: () => ExportedMessageRepository;
  import: (data: ExportedMessageRepository) => void;
};

function messageIdsToDelete(
  messages: ExportedMessageRepository["messages"],
  messageId: string,
): string[] {
  const ids = [messageId];
  const target = messages.find(({ message }) => message.id === messageId);
  if (target?.message.role !== "user") return ids;

  const replies = new Map<string, ThreadMessage[]>();
  for (const { parentId, message } of messages) {
    if (parentId === null || message.role !== "assistant") continue;
    const siblings = replies.get(parentId);
    if (siblings) siblings.push(message);
    else replies.set(parentId, [message]);
  }

  // Imports can split a reply into tool steps and a final answer. Follow
  // each branch only while its last part is a call awaiting a continuation.
  const pending = [messageId];
  while (pending.length) {
    const parentId = pending.pop()!;
    for (const reply of replies.get(parentId) ?? []) {
      ids.push(reply.id);
      if (reply.content.at(-1)?.type === "tool-call") pending.push(reply.id);
    }
  }
  return ids;
}

export async function deleteThreadMessage(args: {
  thread: ThreadImportExport;
  messageId: string;
  remoteId: string | undefined;
  speech?: { messageId: string; stop: () => void };
}): Promise<void> {
  const { thread, messageId, remoteId, speech } = args;
  const exported = thread.export();
  const repo = new MessageRepository();
  repo.import(exported);

  const deletedMessageIds = messageIdsToDelete(exported.messages, messageId);
  for (const id of deletedMessageIds) repo.deleteMessage(id);

  // Deleting unmounts the only Stop reading control.
  if (speech && deletedMessageIds.includes(speech.messageId)) {
    try {
      speech.stop();
    } catch {
      // Playback already ended.
    }
  }

  const next = repo.export();
  const previousParents = new Map(
    exported.messages.map(({ message, parentId }) => [message.id, parentId]),
  );
  next.messages = next.messages.map((item) => {
    if (previousParents.get(item.message.id) === item.parentId) return item;
    return {
      ...item,
      message: {
        ...item.message,
        metadata: withMessageRevision(item.message.metadata),
      } as ThreadMessage,
    };
  });
  if (remoteId) {
    await syncExportedRepositoryToBackend(remoteId, next, {
      pruneMissing: true,
      deletedMessageIds,
    });
  }
  thread.import(next);
}
