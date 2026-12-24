// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Stable ids, so a newer export of a chat adds to it. */

import type { MessageRecord, ParsedConversation } from "../types";
import { isLlamaCppChat } from "./llamacpp-import";
import {
  isChatGPTExportRecord,
  isClaudeExportRecord,
} from "./service-export-import";

const SAFE_ID = /^[\w-]{8,100}$/;

export function importedThreadId(record: unknown): string | null {
  let app = "";
  let id: unknown;
  if (isLlamaCppChat(record)) [app, id] = ["llamacpp", record.conv.id];
  else if (isChatGPTExportRecord(record))
    [app, id] = ["chatgpt", record.conversation_id ?? record.id];
  else if (isClaudeExportRecord(record)) [app, id] = ["claude", record.uuid];
  else if (typeof record === "object" && record !== null && "chat" in record)
    [app, id] = ["openwebui", (record as { id?: unknown }).id];
  return typeof id === "string" && SAFE_ID.test(id)
    ? `import-${app}-${id}`
    : null;
}

export function withImportedIds(
  conversation: ParsedConversation,
  threadId: string,
): ParsedConversation {
  const { messages, sourceIds } = conversation;
  // Without the source's own ids, a message is known by who wrote it and when.
  const ids = new Map(
    messages.map(({ id, role, createdAt }) => [
      id,
      `${threadId}-${sourceIds?.get(id) ?? `${role[0]}${createdAt}`}`,
    ]),
  );
  return {
    ...conversation,
    threadId,
    messages: messages.map((message) => ({
      ...message,
      id: ids.get(message.id) as string,
      threadId,
      parentId: message.parentId ? (ids.get(message.parentId) ?? null) : null,
    })),
  };
}

/** A message missing before the last one kept was deleted here, so it stays out. */
export function newImportedMessages(
  messages: MessageRecord[],
  storedIds: ReadonlySet<string>,
): MessageRecord[] {
  let last = messages.length - 1;
  while (last >= 0 && !storedIds.has(messages[last].id)) last--;
  if (last < 0) return [];
  const fresh = messages.slice(last + 1);
  const present = new Set([...storedIds, ...fresh.map(({ id }) => id)]);
  const parents = new Map(messages.map(({ id, parentId }) => [id, parentId]));
  return fresh.map((message) => {
    let parentId = message.parentId ?? null;
    while (parentId && !present.has(parentId)) {
      parentId = parents.get(parentId) ?? null;
    }
    return { ...message, parentId };
  });
}
