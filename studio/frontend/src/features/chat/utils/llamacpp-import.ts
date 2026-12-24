// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** llama.cpp's web UI keeps chats in the browser, so its Settings > Data export is the way out: a JSONL
 * per chat (a `session` line, then `message` lines), a ZIP of those, or older `{conv, messages}` JSON. */

import type { MessageRecord, ParsedConversation } from "../types";
import { orderedMessageTree } from "./openwebui-import";

type Json = Record<string, unknown>;

export type LlamaCppChat = { conv: Json; group?: unknown; messages: unknown[] };

const isObject = (value: unknown): value is Json =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const str = (value: unknown): string =>
  typeof value === "string" ? value : "";

const objects = (value: unknown): Json[] =>
  Array.isArray(value) ? value.filter(isObject) : [];

export function isLlamaCppChat(value: unknown): value is LlamaCppChat {
  return (
    isObject(value) && isObject(value.conv) && Array.isArray(value.messages)
  );
}

/** Rebuilds chats from JSONL lines. `read` answers undefined for a line that is not llama.cpp's, null
 * while a chat is still being read, and the finished chat once the next one starts. */
export function llamaCppReader() {
  let open: LlamaCppChat | null = null;
  const finish = () => {
    const done = open;
    open = null;
    return done;
  };
  return {
    read(record: unknown): LlamaCppChat | null | undefined {
      if (!isObject(record)) return undefined;
      if (
        record.type === "session" &&
        (record.harness === "llama.app" || "currNode" in record)
      ) {
        const done = finish();
        open = { conv: record, group: record.group, messages: [] };
        return done;
      }
      if (record.type !== "message" || !open || !isObject(record.message)) {
        return undefined;
      }
      open.messages.push(record.message);
      return null;
    },
    end: finish,
  };
}

// Builds before the separate field wrote reasoning into the text.
const INLINE_REASONING =
  /<<<reasoning_content_start>>>([\s\S]*?)(?:<<<reasoning_content_end>>>|$)/g;

function toolCalls(raw: unknown): Json[] {
  if (typeof raw !== "string") return objects(raw);
  try {
    return objects(JSON.parse(raw));
  } catch {
    return [];
  }
}

function parsedArguments(raw: unknown): Json {
  if (isObject(raw)) return raw;
  try {
    const parsed: unknown = JSON.parse(str(raw) || "{}");
    if (isObject(parsed)) return parsed;
  } catch {
    // Kept as written below.
  }
  return { _raw: str(raw) };
}

function assistantParts(message: Json, results: Map<string, string>): Json[] {
  const parts: Json[] = [];
  const inline: string[] = [];
  const text = str(message.content).replace(INLINE_REASONING, (_, thought) => {
    inline.push(thought);
    return "";
  });
  const reasoning =
    str(message.reasoningContent) ||
    str(message.thinking) ||
    inline.join("\n\n");
  if (reasoning.trim()) {
    parts.push({ type: "reasoning", text: reasoning.trim() });
  }
  if (text.trim()) parts.push({ type: "text", text: text.trim() });
  for (const [index, call] of toolCalls(message.toolCalls).entries()) {
    const fn = isObject(call.function) ? call.function : call;
    const id = str(call.id) || `${str(message.id)}-${index}`;
    const result = results.get(id);
    parts.push({
      type: "tool-call",
      toolCallId: id,
      toolName: str(fn.name) || "unknown",
      args: parsedArguments(fn.arguments),
      ...(result === undefined ? {} : { result }),
    });
  }
  return parts;
}

/** Pictures stay pictures; what llama.cpp read out of a file stays text, as the model saw it. */
function userParts(message: Json): Json[] {
  const images: string[] = [];
  const texts = [str(message.content)];
  for (const extra of objects(message.extra)) {
    const pages = Array.isArray(extra.images) ? extra.images : [];
    images.push(...[extra.base64Url, ...pages].map(str).filter(Boolean));
    if (str(extra.base64Url)) continue;
    const name = str(extra.name) || "Attachment";
    const content = str(extra.content) || str(extra.transcript);
    texts.push(content.trim() ? `${name}:\n\n${content}` : name);
  }
  const text = texts.filter((part) => part.trim()).join("\n\n");
  return [
    ...images
      .filter((url) => url.startsWith("data:image/"))
      .map((image) => ({ type: "image", image })),
    ...(text ? [{ type: "text", text }] : []),
  ];
}

const ROLES = new Set(["system", "user", "assistant"]);

export function llamaCppToConversation(
  { conv, group, messages: raw }: LlamaCppChat,
  fallbackTitle: string,
): ParsedConversation | null {
  const rows = objects(raw);
  const nodes = orderedMessageTree({
    history: {
      messages: Object.fromEntries(
        rows.map((row) => [str(row.id), { ...row, parentId: row.parent }]),
      ),
      currentId: conv.currNode,
    },
  });
  const results = new Map(
    nodes
      .filter(({ raw: row }) => row.role === "tool")
      .map(({ raw: row }) => [str(row.toolCallId), str(row.content)]),
  );
  const threadId = crypto.randomUUID();
  const messages: MessageRecord[] = [];
  const sourceIds = new Map<string, string>();
  // The nearest kept message at or above each node: skipped ones hand their children up.
  const kept = new Map<string, string | null>();
  let previous = 0;
  for (const { id: sourceId, parentId, raw: row } of nodes) {
    const parent = parentId ? (kept.get(parentId) ?? null) : null;
    kept.set(sourceId, parent);
    // The tree's root, summaries the model wrote for itself and notes the page wrote are not turns.
    if (row.type === "root" || row.type === "compaction" || row.isSynthetic) {
      continue;
    }
    if (!ROLES.has(str(row.role))) continue;
    const content =
      row.role === "assistant" ? assistantParts(row, results) : userParts(row);
    if (content.length === 0) continue;
    const sent = typeof row.timestamp === "number" ? row.timestamp : 0;
    // Stored messages sort by createdAt, so times must strictly increase.
    previous = Math.max(previous + 1, sent);
    const id = crypto.randomUUID();
    messages.push({
      id,
      threadId,
      parentId: parent,
      role: row.role as MessageRecord["role"],
      content: content as unknown as MessageRecord["content"],
      createdAt: previous,
      ...(previous !== sent && { metadata: { createdAtEstimated: true } }),
    });
    kept.set(sourceId, id);
    sourceIds.set(id, sourceId);
  }
  if (messages.length === 0) return null;
  const project = isObject(group)
    ? { id: str(group.id), name: str(group.name) }
    : null;
  return {
    title: str(conv.name).trim() || fallbackTitle,
    threadId,
    messages,
    sourceIds,
    archived: conv.archived === true,
    createdAt: messages[0].createdAt,
    ...(project?.id && project.name
      ? { project: { id: `import-llamacpp-${project.id}`, name: project.name } }
      : {}),
  };
}
