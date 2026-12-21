// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatMcpToolName } from "../utils/mcp-tool-name.ts";
import { lineCounts } from "./chat-edits.ts";
import { TASK_LIST_TOOL } from "./task-list.ts";

export type ActivityState = "running" | "done" | "failed";

export type ActivityKind =
  | "search"
  | "read"
  | "browse"
  | "edit"
  | "create"
  | "python"
  | "terminal"
  | "image"
  | "video"
  | "canvas"
  | "look"
  | "docs"
  | "research"
  | "skill"
  | "remember"
  | "forget"
  | "ask"
  | "browser"
  | "background"
  | "tool";

export type ToolActivity = {
  id: string;
  messageId: string;
  tool: string;
  kind: ActivityKind;
  /** What the call acted on, in the user's terms: a query, a host, a file name. */
  subject: string;
  /** browser: which step; background: "stop"; python: "chart" while it runs. */
  action?: string;
  /** Files a code run made. */
  files?: string[];
  /** Lines an edit added and removed. */
  delta?: [number, number];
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
type Args = Record<string, unknown>;

// Bookkeeping the user never asked for; the checklist has its own view.
const HIDDEN_TOOLS = new Set([
  TASK_LIST_TOOL,
  "read_skill",
  "search_conversation",
]);
const MEMORY_READ = /^(read|view|get|recall|search|list)_memor(y|ies)$/;

export function isHiddenTool(tool: string): boolean {
  return HIDDEN_TOOLS.has(tool) || MEMORY_READ.test(tool);
}

// Keep in step with TOOL_ERROR_PREFIXES in studio/backend/core/inference/tool_call_parser.py.
const ERROR_PREFIXES = [
  "Error:",
  "Error ",
  "Search failed",
  "Execution error",
  "Blocked:",
  "Exit code",
  "Failed to fetch",
  "Failed to resolve",
  "No query provided",
];

function resultText(result: unknown): string {
  if (typeof result === "string") return result;
  if (result && typeof result === "object") {
    const text = (result as { text?: unknown }).text;
    if (typeof text === "string") return text;
  }
  return "";
}

function failed(part: PartLike): boolean {
  if (part.isError === true) return true;
  const text = resultText(part.result).trimStart();
  return ERROR_PREFIXES.some((prefix) => text.startsWith(prefix));
}

function str(args: Args, key: string): string {
  const value = args[key];
  return typeof value === "string" ? value.trim() : "";
}

export function clip(text: string, max = 80): string {
  const line = text.split("\n")[0]?.trim() ?? "";
  return line.length > max ? `${line.slice(0, max - 1).trimEnd()}…` : line;
}

export function hostOf(url: string): string {
  try {
    return new URL(
      url.includes("://") ? url : `https://${url}`,
    ).hostname.replace(/^www\./, "");
  } catch {
    return clip(url, 60);
  }
}

function baseName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).at(-1) ?? path;
}

/** Lines an edit added and removed, the way a diff counts them. */
export function editDelta(edits: unknown): [number, number] | undefined {
  if (!Array.isArray(edits)) return undefined;
  let added = 0;
  let removed = 0;
  for (const edit of edits) {
    if (!edit || typeof edit !== "object") continue;
    const [more, fewer] = lineCounts(String((edit as Args).old_string ?? ""), String((edit as Args).new_string ?? ""));
    added += more;
    removed += fewer;
  }
  return [added, removed];
}

function madeFiles(result: unknown): string[] | undefined {
  if (!result || typeof result !== "object") return undefined;
  const files = (result as { files?: unknown }).files;
  if (!Array.isArray(files)) return undefined;
  const names = files
    .map((file) =>
      file && typeof file === "object"
        ? (file as { name?: unknown }).name
        : undefined,
    )
    .filter(
      (name): name is string => typeof name === "string" && name.length > 0,
    )
    .map(baseName);
  return names.length ? names : undefined;
}

const CHART_CODE =
  /\b(matplotlib|pyplot|seaborn|plotly|altair|bokeh)\b|\bplt\.|\.plot\(/;

const BROWSER_ACTIONS: Record<string, string> = {
  browser_click: "click",
  browser_drag: "click",
  browser_move_mouse: "click",
  browser_select: "click",
  browser_type: "type",
  browser_scroll: "scroll",
  browser_press_key: "key",
  browser_snapshot: "look",
  browser_screenshot: "look",
  browser_find: "look",
  browser_read_file: "look",
  browser_evaluate: "script",
  browser_tabs: "tabs",
};

type Described = Omit<ToolActivity, "id" | "messageId" | "tool" | "state">;

function humanToolName(tool: string): string {
  return formatMcpToolName(tool) ?? tool.replace(/_/g, " ");
}

export function describeCall(
  tool: string,
  rawArgs: unknown,
  result?: unknown,
): Described {
  const args = (rawArgs && typeof rawArgs === "object" ? rawArgs : {}) as Args;
  switch (tool) {
    case "web_search": {
      const url = str(args, "url");
      if (url) return { kind: "read", subject: hostOf(url) };
      return { kind: "search", subject: clip(str(args, "query")) };
    }
    case "web_fetch":
      return { kind: "read", subject: hostOf(str(args, "url")) };
    case "browser_navigate":
      return { kind: "browse", subject: hostOf(str(args, "url")) };
    case "edit_file": {
      const path = baseName(str(args, "path"));
      const edits = args.edits;
      const creates =
        Array.isArray(edits) &&
        edits.length === 1 &&
        !String((edits[0] as Args | undefined)?.old_string ?? "");
      return {
        kind: creates ? "create" : "edit",
        subject: path,
        delta: creates ? undefined : editDelta(edits),
      };
    }
    case "python":
    case "code_execution":
      return {
        kind: "python",
        subject: "",
        action: CHART_CODE.test(str(args, "code")) ? "chart" : undefined,
        files: madeFiles(result),
      };
    case "terminal":
      return {
        kind: "terminal",
        subject: clip(str(args, "command"), 60),
        files: madeFiles(result),
      };
    case "generate_image":
      return { kind: "image", subject: clip(str(args, "prompt"), 60) };
    case "generate_video":
      return { kind: "video", subject: clip(str(args, "prompt"), 60) };
    case "render_html":
      return { kind: "canvas", subject: clip(str(args, "title"), 60) };
    case "view_image":
      return { kind: "look", subject: baseName(str(args, "path")) };
    case "search_knowledge_base":
      return { kind: "docs", subject: clip(str(args, "query")) };
    case "deep_research":
      return { kind: "research", subject: clip(str(args, "question")) };
    case "create_skill":
      return { kind: "skill", subject: str(args, "name") };
    case "update_memory":
      return args.value === null
        ? { kind: "forget", subject: str(args, "key").replace(/_/g, " ") }
        : { kind: "remember", subject: clip(str(args, "value")) };
    case "ask_user":
      return { kind: "ask", subject: clip(str(args, "question")) };
    case "background_task":
      return {
        kind: "background",
        subject: "",
        action: str(args, "action") === "stop" ? "stop" : undefined,
      };
  }
  if (tool.startsWith("browser_"))
    return { kind: "browser", subject: "", action: BROWSER_ACTIONS[tool] };
  return { kind: "tool", subject: humanToolName(tool) };
}

const settled = new WeakMap<object, ToolActivity[]>();

function messageActivity(message: MessageLike, live: boolean): ToolActivity[] {
  const items: ToolActivity[] = [];
  message.content.forEach((raw, index) => {
    const part = raw as PartLike;
    if (
      part?.type !== "tool-call" ||
      typeof part.toolName !== "string" ||
      isHiddenTool(part.toolName)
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
      ...describeCall(part.toolName, part.args, part.result),
      state: pending ? "running" : failed(part) ? "failed" : "done",
    });
  });
  return items;
}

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

/** Looks up a key under chatExtras.activity, e.g. "search.done". */
export type ActivityTranslate = (
  key: string,
  values?: Record<string, string | number>,
) => string;

type Line = Pick<
  ToolActivity,
  "kind" | "subject" | "action" | "files" | "delta" | "state"
>;

function failure(item: Line, tr: ActivityTranslate): string {
  const subject = item.subject;
  switch (item.kind) {
    case "read":
    case "browse":
    case "look":
      return tr("failed.open", { subject });
    case "search":
    case "docs":
      return tr("failed.search", { subject });
    case "edit":
    case "create":
      return tr("failed.edit", { subject });
    case "python":
      return tr("failed.run", { subject: "Python" });
    case "terminal":
      return tr("failed.run", { subject: subject || tr("aCommand") });
    case "image":
      return tr("failed.make", { subject: tr("anImage") });
    case "video":
      return tr("failed.make", { subject: tr("aVideo") });
    case "canvas":
      return tr("failed.make", { subject: subject || tr("aCanvas") });
    case "research":
      return tr("failed.research", { subject });
    case "browser":
      return tr("failed.browser");
    case "remember":
    case "forget":
      return tr("failed.memory");
    case "background":
      return tr("failed.background");
    default:
      return tr("failed.generic", { subject: subject || item.kind });
  }
}

function sentence(item: Line, tr: ActivityTranslate): string {
  const { kind, subject, action, state } = item;
  if (state === "failed") return failure(item, tr);
  if (state === "running") {
    if (kind === "python" && action === "chart") return tr("python.chart");
    return tr(`${kind}.running`, { subject });
  }
  if (kind === "browser") return tr(`browser.${action ?? "done"}`);
  if (kind === "background") return tr(`background.${action ?? "done"}`);
  return tr(`${kind}.done`, { subject });
}

/** One plain sentence for a call: "Searched the web for X", "Edited app.py (+12 −3)". */
export function describeActivity(item: Line, tr: ActivityTranslate): string {
  let text = sentence(item, tr);
  if (item.state !== "done") return text;
  if (item.delta && (item.delta[0] || item.delta[1]))
    text += ` (+${item.delta[0]} −${item.delta[1]})`;
  if (item.kind === "canvas" && item.subject) text += ` · ${item.subject}`;
  if (item.files?.length)
    text += ` · ${tr("made", { files: item.files.join(", ") })}`;
  return text;
}

export type ActivityGroup<T> = { id: string; items: T[] };

function groupKey(item: Line): string | null {
  if (item.state !== "done") return null;
  return item.kind === "tool" ? `tool:${item.subject}` : item.kind;
}

/** Runs of finished calls of the same kind collapse into one line; failures always stand alone. */
export function groupActivity<T extends Line & { id: string }>(
  items: readonly T[],
): ActivityGroup<T>[] {
  const groups: ActivityGroup<T>[] = [];
  for (const item of items) {
    const key = groupKey(item);
    const last = groups.at(-1);
    if (key && last && groupKey(last.items[0] as T) === key)
      last.items.push(item);
    else groups.push({ id: item.id, items: [item] });
  }
  return groups;
}

const MAX_SUBJECTS = 3;

function subjectsOf(items: readonly Line[]): string[] {
  const seen = new Set<string>();
  for (const item of items) {
    if (item.kind === "tool") continue;
    const names = item.kind === "python" ? (item.files ?? []) : [item.subject];
    for (const name of names) if (name) seen.add(name);
  }
  return [...seen];
}

/** "Searched the web 3 times · Qwen4 pricing, DeepSeek pricing and Kimi pricing". */
export function describeGroup(
  items: readonly Line[],
  tr: ActivityTranslate,
  locale = "en",
): string {
  const first = items[0];
  if (!first) return "";
  if (items.length === 1) return describeActivity(first, tr);
  const head = tr(`${first.kind}.group`, {
    count: items.length,
    subject: first.subject,
  });
  const subjects = subjectsOf(items);
  if (!subjects.length) return head;
  const shown = subjects.slice(0, MAX_SUBJECTS);
  if (subjects.length > MAX_SUBJECTS)
    shown.push(tr("more", { count: subjects.length - MAX_SUBJECTS }));
  let list: string;
  try {
    list = new Intl.ListFormat(locale, { type: "conjunction" }).format(shown);
  } catch {
    list = shown.join(", ");
  }
  return `${head} · ${list}`;
}
