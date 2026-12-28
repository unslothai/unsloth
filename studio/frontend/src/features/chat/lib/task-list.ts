// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const TASK_LIST_TOOL = "update_todos";

export function taskListTools(multiStep: boolean): string[] {
  return multiStep ? [TASK_LIST_TOOL] : [];
}

export type TaskStatus = "pending" | "in_progress" | "completed";

export type TaskItem = { step: string; status: TaskStatus };

const STATUSES = new Set<TaskStatus>(["pending", "in_progress", "completed"]);

type PartLike = {
  type?: string;
  toolName?: string;
  args?: unknown;
  result?: unknown;
  provenance?: { approval_outcome?: unknown };
};
type MessageLike = { content: readonly unknown[] };

export function parseTaskList(args: unknown): TaskItem[] | null {
  const todos = (args as { todos?: unknown } | null)?.todos;
  if (!Array.isArray(todos)) return null;
  const items: TaskItem[] = [];
  for (const todo of todos) {
    const { step, status } = (todo ?? {}) as {
      step?: unknown;
      status?: unknown;
    };
    if (
      typeof step === "string" &&
      step.trim() &&
      STATUSES.has(status as TaskStatus)
    ) {
      items.push({ step: step.trim(), status: status as TaskStatus });
    }
  }
  return items.length > 0 ? items : null;
}

function rejected(part: PartLike): boolean {
  // Only a refused call carries an outcome (a tool rule or the user), so its list was never accepted.
  if (typeof part.provenance?.approval_outcome === "string") return true;
  const text = (part.result as { text?: unknown } | null)?.text ?? part.result;
  return typeof text === "string" && text.startsWith("Error:");
}

const settledLists = new WeakMap<object, TaskItem[] | null>();

function messageTaskList(message: MessageLike): TaskItem[] | null {
  for (let index = message.content.length - 1; index >= 0; index--) {
    const part = message.content[index] as PartLike;
    if (
      part?.type !== "tool-call" ||
      part.toolName !== TASK_LIST_TOOL ||
      rejected(part)
    )
      continue;
    const items = parseTaskList(part.args);
    if (items) return items;
  }
  return null;
}

export function updatesTaskList(message: MessageLike | undefined): boolean {
  return message !== undefined && messageTaskList(message) !== null;
}

export function latestTaskList(
  messages: readonly MessageLike[],
  live?: MessageLike,
): TaskItem[] | null {
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index];
    let items: TaskItem[] | null | undefined;
    if (message === live) items = messageTaskList(message);
    else {
      items = settledLists.get(message);
      if (items === undefined) {
        items = messageTaskList(message);
        settledLists.set(message, items);
      }
    }
    if (items) return items;
  }
  return null;
}

export function taskProgress(items: readonly TaskItem[]) {
  const done = items.filter((item) => item.status === "completed").length;
  const current = items.find((item) => item.status === "in_progress") ?? null;
  return {
    done,
    total: items.length,
    current,
    finished: done === items.length,
  };
}

export function taskListMarkdown(items: readonly TaskItem[], title: string): string {
  const lines = items.map((item) => {
    const mark = item.status === "completed" ? "x" : " ";
    const step = item.step.replace(/\s*\n\s*/g, " ");
    return `- [${mark}] ${step}`;
  });
  return `# ${title}\n\n${lines.join("\n")}\n`;
}
