// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { approvalOutcomeOf } from "../../../components/assistant-ui/tool-arg-text.ts";
import { backgroundTaskLabel } from "../background-task-text.ts";
import { formatMcpToolName } from "../utils/mcp-tool-name.ts";
import { lineCounts } from "./chat-edits.ts";
import { TASK_LIST_TOOL } from "./task-list.ts";

export type ActivityState =
  | "running"
  | "done"
  | "failed"
  | "denied"
  | "stopped";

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
  callId?: string;
  part: number;
  tool: string;
  kind: ActivityKind;
  subject: string;
  path?: string;
  action?: string;
  files?: string[];
  delta?: [number, number];
  task?: string;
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

const HIDDEN_TOOLS = new Set([
  TASK_LIST_TOOL,
  "read_skill",
  "search_conversation",
]);
const MEMORY_READ = /^(read|view|get|recall|search|list)_memor(y|ies)$/;

export function isHiddenTool(tool: string): boolean {
  return HIDDEN_TOOLS.has(tool) || MEMORY_READ.test(tool);
}

// tool_call_parser.py's TOOL_ERROR_PREFIXES, less two a program's own output can start with.
const ERROR_PREFIXES = [
  "Error:",
  "Search failed",
  "Execution error:",
  "Blocked:",
  "Failed to fetch",
  "Failed to resolve",
  "No query provided",
];

// A run that worked returns what it printed, "Error: 0.02" included, so only the app's own wordings count.
const RUN_FAILED =
  /^(?:Exit code -?\d+:|Execution error:|Blocked command\(s\) for safety:|Error: (?:unsafe code detected|the (?:code|command)\b))|(?:^|\n)Execution timed out after \d+ seconds\.\s*$/;
const RUN_TOOLS = new Set(["python", "code_execution", "terminal"]);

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
  if (RUN_TOOLS.has(part.toolName as string)) return RUN_FAILED.test(text);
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

function movedToTask(result: unknown): { task?: string } {
  const task = backgroundTaskLabel(resultText(result));
  return task ? { task } : {};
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

type Described = Omit<
  ToolActivity,
  "id" | "messageId" | "callId" | "part" | "tool" | "state"
>;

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
        edits.length > 0 &&
        !String((edits[0] as Args | undefined)?.old_string ?? "");
      return {
        kind: creates ? "create" : "edit",
        subject: path,
        path: str(args, "path").replace(/\\/g, "/").replace(/^\.\//, ""),
        // Shown once the call is done; while its arguments stream in, every piece would compare all lines again.
        delta: creates || result === undefined ? undefined : editDelta(edits),
      };
    }
    case "python":
    case "code_execution":
      return {
        kind: "python",
        subject: "",
        action: CHART_CODE.test(str(args, "code")) ? "chart" : undefined,
        files: madeFiles(result),
        ...movedToTask(result),
      };
    case "terminal":
      return {
        kind: "terminal",
        subject: clip(str(args, "command"), 60),
        files: madeFiles(result),
        ...movedToTask(result),
      };
    case "generate_image":
    case "edit_picture":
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
    case "connect_app":
      return { kind: "tool", subject: clip(str(args, "name")) };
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

// A streamed token makes a new message out of the same parts, so each part is read once.
const known = new WeakMap<object, ToolActivity>();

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
    // Local tool ids ("call_0") restart each turn.
    const id = `${message.id}:${typeof part.toolCallId === "string" ? part.toolCallId : index}`;
    const waiting = live ? "running" : "stopped";
    const pending = part.result === undefined;
    const last = known.get(part);
    if (
      last?.id === id &&
      last.part === index &&
      (!pending || last.state === waiting)
    ) {
      items.push(last);
      return;
    }
    const item: ToolActivity = {
      id,
      messageId: message.id,
      ...(typeof part.toolCallId === "string"
        ? { callId: part.toolCallId }
        : {}),
      part: index,
      tool: part.toolName,
      ...describeCall(part.toolName, part.args, part.result),
      state: approvalOutcomeOf(part)
        ? "denied"
        : pending
          ? waiting
          : failed(part)
            ? "failed"
            : "done",
    };
    known.set(part, item);
    items.push(item);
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
  const finished = newestFirst.filter(
    (item) => item.state !== "running" && !cleared.has(item.id),
  );
  return {
    running: newestFirst.filter((item) => item.state === "running"),
    finished,
    failed: finished.filter((item) => item.state === "failed").length,
  };
}

type TaskLike = {
  label: string;
  kind: string;
  command: string;
  state: "running" | "finished" | "stopped";
  exitCode: number | null;
  note: string;
};

export function taskActivityState(task: TaskLike): ActivityState {
  if (task.state === "running") return "running";
  if (task.state === "stopped") return "stopped";
  return task.exitCode || task.note ? "failed" : "done";
}

export function tasksWithoutCall<T extends TaskLike>(
  tasks: readonly T[],
  calls: readonly Pick<ToolActivity, "task">[],
): T[] {
  const listed = new Set(calls.map((call) => call.task));
  return tasks.filter((task) => task.state === "running" && !listed.has(task.label));
}

export function formatElapsed(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  if (total < 60) return `${total}s`;
  const pad = (value: number) => String(value).padStart(2, "0");
  const minutes = Math.floor(total / 60);
  if (minutes < 60) return `${minutes}m ${pad(total % 60)}s`;
  return `${Math.floor(minutes / 60)}h ${pad(minutes % 60)}m`;
}

export type ActivityTranslate = (
  key: string,
  values?: Record<string, string | number>,
) => string;

type Line = Pick<
  ToolActivity,
  "kind" | "subject" | "path" | "action" | "files" | "delta" | "state"
> & { tool?: string };

const NEEDS_SUBJECT: ReadonlySet<ActivityKind> = new Set([
  "search",
  "read",
  "browse",
  "edit",
  "create",
  "terminal",
  "image",
  "video",
  "look",
  "docs",
  "research",
  "skill",
  "forget",
]);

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
  if (state === "denied")
    return tr("denied", {
      subject:
        subject ||
        (kind === "python" ? "Python" : humanToolName(item.tool ?? kind)),
    });
  if (!subject && item.tool && NEEDS_SUBJECT.has(kind))
    return tr(state === "running" ? "tool.running" : "tool.done", {
      subject: humanToolName(item.tool),
    });
  if (state === "running") {
    if (kind === "python" && action === "chart") return tr("python.chart");
    return tr(`${kind}.running`, { subject });
  }
  if (kind === "browser") return tr(`browser.${action ?? "done"}`);
  if (kind === "background") return tr(`background.${action ?? "done"}`);
  return tr(`${kind}.done`, { subject });
}

function deltaText(delta: [number, number] | undefined): string {
  const counts = delta
    ? [delta[0] && `+${delta[0]}`, delta[1] && `−${delta[1]}`].filter(Boolean)
    : [];
  return counts.length ? ` (${counts.join(" ")})` : "";
}

export function describeActivity(item: Line, tr: ActivityTranslate): string {
  let text = sentence(item, tr);
  if (item.state === "stopped") return `${text} · ${tr("stopped")}`;
  if (item.state !== "done") return text;
  text += deltaText(item.delta);
  if (item.kind === "canvas" && item.subject) text += ` · ${item.subject}`;
  if (item.files?.length)
    text += ` · ${tr("made", { files: item.files.join(", ") })}`;
  return text;
}

export function researchState(status: string): ActivityState {
  if (status === "completed") return "done";
  if (status === "cancelled") return "stopped";
  return status === "failed" ? "failed" : "running";
}

export function withoutResearchCall<
  T extends Pick<ToolActivity, "kind" | "state" | "messageId">,
>(items: readonly T[], runMessageId: string | null | undefined): T[] {
  return items.filter(
    (item) =>
      item.kind !== "research" ||
      item.state !== "done" ||
      item.messageId !== runMessageId,
  );
}

export type ActivityGroup<T> = { id: string; items: T[] };

function groupKey(item: Line): string | null {
  if (item.state !== "done") return null;
  return item.kind === "tool" ? `tool:${item.subject}` : item.kind;
}

export function groupActivity<T extends Line & { id: string }>(
  items: readonly T[],
): ActivityGroup<T>[] {
  const groups: ActivityGroup<T>[] = [];
  for (const item of items) {
    const key = groupKey(item);
    const last = groups.at(-1);
    if (key && last && groupKey(last.items[0] as T) === key) {
      last.items.push(item);
      last.id = item.id;
    } else groups.push({ id: item.id, items: [item] });
  }
  return groups;
}

export const sameGroups = <T>(a: readonly ActivityGroup<T>[], b: readonly ActivityGroup<T>[]): boolean =>
  a.length === b.length &&
  a.every(({ items }, at) => {
    const next = b[at]?.items ?? [];
    return items.length === next.length && items.every((item, index) => item === next[index]);
  });

/** Newest first, but counted from the oldest: a new row changes only the first chunk. */
export function chunkFromOldest<T>(items: readonly T[], size: number): T[][] {
  const first = items.length % size;
  const chunks = first ? [items.slice(0, first)] : [];
  for (let at = first; at < items.length; at += size) chunks.push(items.slice(at, at + size));
  return chunks;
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

export function describeGroup(
  items: readonly Line[],
  tr: ActivityTranslate,
  locale = "en",
): string {
  const first = items[0];
  if (!first) return "";
  if (items.length === 1) return describeActivity(first, tr);
  let count = items.length;
  let counts = "";
  if (first.kind === "edit" || first.kind === "create") {
    count = new Set(items.map((item) => item.path ?? item.subject)).size;
    counts = deltaText([
      items.reduce((sum, item) => sum + (item.delta?.[0] ?? 0), 0),
      items.reduce((sum, item) => sum + (item.delta?.[1] ?? 0), 0),
    ]);
    if (count === 1)
      return `${tr(`${first.kind}.done`, { subject: first.subject })}${counts}`;
  }
  const head = `${tr(`${first.kind}.group`, { count, subject: first.subject })}${counts}`;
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

export type ToolDetail = {
  input: { text: string; language: string } | null;
  output: string;
};

const MAX_DETAIL_CHARS = 20_000;
// biome-ignore lint/suspicious/noControlCharactersInRegex: terminal colour codes start with ESC.
const ANSI = /\u001b\[[0-9;?]*[ -/]*[@-~]/g;

function detailText(text: string): string {
  const plain = text.replace(ANSI, "").replace(/\r\n?/g, "\n").trim();
  return plain.length > MAX_DETAIL_CHARS
    ? `${plain.slice(0, MAX_DETAIL_CHARS)}\n…`
    : plain;
}

export function toolDetail(raw: unknown): ToolDetail | null {
  const part = raw as PartLike | null;
  if (part?.type !== "tool-call" || typeof part.toolName !== "string")
    return null;
  const args = (
    part.args && typeof part.args === "object" ? part.args : {}
  ) as Args;
  const command = str(args, "command");
  const code = str(args, "code");
  const input = command
    ? { text: detailText(command), language: "bash" }
    : code
      ? { text: detailText(code), language: "python" }
      : Object.keys(args).length
        ? {
            text: detailText(JSON.stringify(args, null, 2)),
            language: "json",
          }
        : null;
  return { input, output: detailText(resultText(part.result)) };
}
