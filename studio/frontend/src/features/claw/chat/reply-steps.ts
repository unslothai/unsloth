// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ReplyStepId =
  | "web"
  | "browser"
  | "code"
  | "files"
  | "memory"
  | "image"
  | "video"
  | "jobs"
  | "skills"
  | "knowledge"
  | "past"
  | "unsloth"
  | "research"
  | "app"
  | "other";

export interface ReplyStep {
  id: ReplyStepId;
  server?: string;
  name?: string;
}

interface PartLike {
  readonly type: string;
  readonly text?: unknown;
  readonly toolName?: unknown;
  readonly args?: unknown;
  readonly result?: unknown;
  readonly provenance?: unknown;
}

const TOOLS: Record<string, ReplyStepId> = {
  web_search: "web",
  python: "code",
  terminal: "code",
  code_execution: "code",
  edit_file: "files",
  send_file: "files",
  view_image: "image",
  generate_image: "image",
  image_generation: "image",
  generate_video: "video",
  job: "jobs",
  heartbeat: "jobs",
  read_skill: "skills",
  create_skill: "skills",
  search_knowledge_base: "knowledge",
  search_conversation: "past",
  search_past_conversations: "past",
  studio: "unsloth",
  start_research: "research",
};

const QUIET = new Set(["job_done", "claw_status"]);

const MEMORY_FILE = /^(?:\.\/)?(?:USER|MEMORY|IDENTITY|SOUL|AGENTS|TOOLS|HEARTBEAT)\.md$/;

export function replyStep(part: PartLike): ReplyStep | null {
  if (part.type !== "tool-call") return null;
  const tool = typeof part.toolName === "string" ? part.toolName : "";
  if (QUIET.has(tool)) return null;
  const app = /^mcp__(.+?)__/.exec(tool);
  if (app) {
    const name = (part.provenance as { mcp_server?: unknown } | null | undefined)?.mcp_server;
    return { id: "app", server: app[1], name: typeof name === "string" && name ? name : app[1] };
  }
  if (tool.startsWith("browser_")) return { id: "browser" };
  const path = (part.args as { path?: unknown } | null | undefined)?.path;
  if (tool === "edit_file" && typeof path === "string" && MEMORY_FILE.test(path)) return { id: "memory" };
  return { id: TOOLS[tool] ?? "other" };
}

const sameStep = (a: ReplyStep, b: ReplyStep) => a.id === b.id && a.server === b.server;

const hasText = (part: PartLike | undefined) =>
  typeof part?.text === "string" && part.text.trim() !== "";

export function lastTextPart(parts: readonly PartLike[]): number {
  for (let index = parts.length - 1; index >= 0; index -= 1) {
    if (parts[index].type === "text" && hasText(parts[index])) return index;
  }
  return -1;
}

export interface ReplyWork {
  steps: ReplyStep[];
  details: boolean;
  direct: boolean;
  busy: boolean;
  now: ReplyStep | null;
}

export function replyWork(parts: readonly PartLike[], running: boolean): ReplyWork {
  const steps: ReplyStep[] = [];
  let tools = 0;
  let thoughts = 0;
  for (const part of parts) {
    if (part.type === "tool-call") tools += 1;
    else if (part.type === "reasoning" && hasText(part)) thoughts += 1;
    const step = replyStep(part);
    if (step && !steps.some((seen) => sameStep(seen, step))) steps.push(step);
  }
  // A search adds its sources after the text being written.
  let end = parts.length - 1;
  while (parts[end]?.type === "source") end -= 1;
  const last = parts[end];
  const busy = running && !(last?.type === "text" && hasText(last));
  const now = busy && last?.type === "tool-call" && last.result === undefined ? replyStep(last) : null;
  return { steps, details: tools + thoughts > 0, direct: tools === 0 || tools + thoughts === 1, busy, now };
}

export function sameWork(a: ReplyWork, b: ReplyWork): boolean {
  return (
    a.details === b.details &&
    a.direct === b.direct &&
    a.busy === b.busy &&
    (a.now === b.now || Boolean(a.now && b.now && sameStep(a.now, b.now))) &&
    a.steps.length === b.steps.length &&
    a.steps.every((step, index) => sameStep(step, b.steps[index]))
  );
}

export const TIME_GAP_MS = 30 * 60_000;

export function startsNewTime(at: number | undefined, previous: number | undefined, now: number): boolean {
  if (at === undefined) return false;
  return at - (previous ?? 0) >= TIME_GAP_MS && (previous !== undefined || now - at >= TIME_GAP_MS);
}

export function madeMedia(
  toolName: string,
  result: unknown,
  sent: readonly string[],
): { session: string; kind: "image" | "video"; files: string[] } | null {
  const made = result as { sessionId?: unknown; images?: unknown; files?: unknown } | null;
  if (typeof made !== "object" || made === null || typeof made.sessionId !== "string") return null;
  const kind = toolName === "generate_video" ? "video" : "image";
  const list: unknown[] =
    kind === "video"
      ? (Array.isArray(made.files) ? made.files : []).map((file: { name?: unknown } | null) => file?.name)
      : Array.isArray(made.images)
        ? made.images
        : [];
  const files = list.filter(
    (name): name is string => typeof name === "string" && !sent.includes(name.split("/").pop() ?? name),
  );
  return files.length ? { session: made.sessionId, kind, files } : null;
}
