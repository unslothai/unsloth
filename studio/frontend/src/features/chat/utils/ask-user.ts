// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const ASK_USER_TOOL_NAME = "ask_user";
export const ASK_USER_SHOWN_PREFIX = "Asked the user:";
const MAX_OPTIONS = 4;
// Older chats saved an answer cut at this length.
const OLD_ANSWER_CHARS = 120;
const LIST_MARKER = /^\s*(?:[-*•]|\d+[.)]|[A-Da-d][.)])\s+/;
const LONE_SURROGATE =
  /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g;

export function askUserOptions(raw: unknown): string[] {
  let value = raw;
  if (typeof value === "string") {
    const text = value.trim();
    try {
      value = JSON.parse(text);
    } catch {
      value = text.split(/\s*(?:\n|\|)\s*/);
    }
  }
  if (!Array.isArray(value)) return [];
  const options: string[] = [];
  const seen = new Set<string>();
  for (let item of value) {
    if (item && typeof item === "object") {
      const entry = item as Record<string, unknown>;
      item = entry.label || entry.text || entry.value || "";
    }
    if (typeof item !== "string" && typeof item !== "number") continue;
    const option = String(item)
      .replace(LONE_SURROGATE, "\uFFFD")
      .replace(LIST_MARKER, "")
      .split(/\s+/)
      .filter(Boolean)
      .join(" ");
    const key = option.toLocaleLowerCase();
    if (option && !seen.has(key)) {
      seen.add(key);
      options.push(option);
    }
  }
  return options.slice(0, MAX_OPTIONS);
}

export const askUserDrafts = new WeakMap<HTMLFormElement, {
  threadId: string;
  option: string;
  draft: string;
}>();

let literalReply: (() => void) | null = null;

export function markAskUserLiteralReply(cancel: () => void): void {
  literalReply = cancel;
}

export function takeAskUserLiteralReply(): (() => void) | null {
  const literal = literalReply;
  literalReply = null;
  return literal;
}

export function askUserShown(result: unknown): boolean {
  return typeof result === "string" && result.startsWith(ASK_USER_SHOWN_PREFIX);
}

export function awaitsUserAnswer(message?: { role: string; content: unknown }): boolean {
  return message?.role === "assistant" && Array.isArray(message.content) &&
    message.content.some((part) =>
      part?.type === "tool-call" && part.toolName === ASK_USER_TOOL_NAME && askUserShown(part.result),
    );
}

export function askUserChosen(
  options: string[],
  answer: string | null,
): number {
  if (!answer) return -1;
  const said = answer.trim().split(/\s+/).join(" ").toLocaleLowerCase();
  return options.findIndex((option) => {
    const old = Array.from(option).slice(0, OLD_ANSWER_CHARS).join("").trimEnd();
    return [option, old].some((text) => text.toLocaleLowerCase() === said);
  });
}

export function askUserSkipped(
  lastUserText: string | undefined,
  skipMessage: string,
): boolean {
  const said = (lastUserText ?? "").trim();
  return said === skipMessage || said.startsWith(`${skipMessage}\n`);
}
