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

/** A missing message that a kept one descends from was deleted here, so it stays out. */
export function newImportedMessages(
  messages: MessageRecord[],
  storedIds: ReadonlySet<string>,
): MessageRecord[] {
  const parents = new Map(messages.map(({ id, parentId }) => [id, parentId]));
  const settled = new Set<string>();
  for (const { id } of messages) {
    if (!storedIds.has(id)) continue;
    let at: string | null = id;
    while (at && !settled.has(at)) {
      settled.add(at);
      at = parents.get(at) ?? null;
    }
  }
  if (settled.size === 0) {
    // An edited first message starts a new root; otherwise every imported message was deleted here.
    const imported = `${messages[0]?.threadId}-`;
    if (![...storedIds].some((id) => id.startsWith(imported))) return [];
  }
  const fresh = messages.filter(({ id }) => !settled.has(id));
  const present = new Set([...storedIds, ...fresh.map(({ id }) => id)]);
  return fresh.map((message) => {
    let parentId = message.parentId ?? null;
    while (parentId && !present.has(parentId)) {
      parentId = parents.get(parentId) ?? null;
    }
    return { ...message, parentId };
  });
}

type Part = { type?: string; toolCallId?: string; result?: unknown };

/** Stored messages whose tool calls were still running when they were first exported. */
export function withFinishedToolCalls(
  messages: MessageRecord[],
  stored: MessageRecord[],
): MessageRecord[] {
  const results = new Map<string, unknown>();
  for (const { id, content } of messages) {
    for (const part of content as unknown as Part[]) {
      if (part.type === "tool-call" && part.result !== undefined) {
        results.set(`${id} ${part.toolCallId}`, part.result);
      }
    }
  }
  return stored.flatMap((message) => {
    let changed = false;
    const content = (message.content as unknown as Part[]).map((part) => {
      const key = `${message.id} ${part.toolCallId}`;
      if (
        part.type !== "tool-call" ||
        part.result !== undefined ||
        !results.has(key)
      ) {
        return part;
      }
      changed = true;
      return { ...part, result: results.get(key) };
    });
    return changed
      ? [
          {
            ...message,
            content: content as unknown as MessageRecord["content"],
          },
        ]
      : [];
  });
}
