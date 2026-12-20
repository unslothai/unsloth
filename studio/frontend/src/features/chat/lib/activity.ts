// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatMcpToolName } from "../utils/mcp-tool-name.ts";
import { TASK_LIST_TOOL } from "./task-list.ts";

export type ActivityState = "running" | "done" | "failed";

export type ToolActivity = {
  id: string;
  messageId: string;
  tool: string;
  detail: string;
  state: ActivityState;
};

type PartLike = {
  type?: string;
  toolName?: unknown;
  toolCallId?: unknown;
  args?: unknown;
  result?: unknown;
  isError?: unknown;
};
type MessageLike = { id: string; content: readonly unknown[] };

const DETAIL_KEYS = [
  "query",
  "url",
  "path",
  "title",
  "command",
  "code",
  "step",
  "name",
] as const;
const MAX_DETAIL_CHARS = 120;

function detailOf(args: unknown): string {
  if (!args || typeof args !== "object") return "";
  for (const key of DETAIL_KEYS) {
    const value = (args as Record<string, unknown>)[key];
    if (typeof value === "string" && value.trim())
      return value.trim().split("\n")[0].slice(0, MAX_DETAIL_CHARS);
  }
  return "";
}

function failed(part: PartLike): boolean {
  return (
    part.isError === true ||
    (typeof part.result === "string" && part.result.startsWith("Error"))
  );
}

const settled = new WeakMap<object, ToolActivity[]>();

function messageActivity(message: MessageLike, live: boolean): ToolActivity[] {
  const items: ToolActivity[] = [];
  message.content.forEach((raw, index) => {
    const part = raw as PartLike;
    // The checklist has its own view; listing each update would bury the work it tracks.
    if (
      part?.type !== "tool-call" ||
      typeof part.toolName !== "string" ||
      part.toolName === TASK_LIST_TOOL
    )
      return;
    const pending = part.result === undefined;
    // A call left without a result once its turn ended was stopped or lost: not still running.
    if (pending && !live) return;
    items.push({
      // Local tool ids ("call_0") restart each turn: only with the message do they name one call.
      id: `${message.id}:${typeof part.toolCallId === "string" ? part.toolCallId : index}`,
      messageId: message.id,
      tool: part.toolName,
      detail: detailOf(part.args),
      state: pending ? "running" : failed(part) ? "failed" : "done",
    });
  });
  return items;
}

/** Every tool call of the chat, oldest first; `live` is the message still streaming. */
export function chatToolActivity(
  messages: readonly MessageLike[],
  live?: MessageLike,
): ToolActivity[] {
  return messages.flatMap((message) => {
    if (message === live) return messageActivity(message, true);
    let items = settled.get(message);
    if (!items) {
      items = messageActivity(message, false);
      settled.set(message, items);
    }
    return items;
  });
}

export function arrangeActivity<T extends { id: string; state: ActivityState }>(
  items: readonly T[],
  cleared: ReadonlySet<string>,
) {
  const newestFirst = [...items].reverse();
  return {
    running: newestFirst.filter((item) => item.state === "running"),
    finished: newestFirst.filter(
      (item) => item.state !== "running" && !cleared.has(item.id),
    ),
  };
}

// The names the chat's tool cards use; product terms, like those cards, so not translated.
const TOOL_LABELS: Record<string, string> = {
  web_search: "Search",
  web_fetch: "Fetch",
  python: "Python",
  terminal: "Terminal",
  edit_file: "Edit",
  view_image: "View image",
  render_html: "Canvas",
  search_knowledge_base: "Docs",
  search_conversation: "Recall",
  update_memory: "Memory",
  read_skill: "Skill",
  create_skill: "Skill",
  deep_research: "Research",
  background_task: "Background task",
  generate_image: "Images",
  generate_video: "Video",
};

export function toolLabel(tool: string): string {
  if (tool.startsWith("browser_")) return "Browser";
  return TOOL_LABELS[tool] ?? formatMcpToolName(tool) ?? tool;
}
