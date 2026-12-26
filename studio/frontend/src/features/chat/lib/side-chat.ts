// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toolDetail } from "./activity.ts";

type MessageLike = {
  role: string;
  content: readonly unknown[];
  attachments?: readonly unknown[];
};
type ChatMessage = { role: "user" | "assistant"; content: string };

export const SIDE_CHAT_HISTORY_CHARS = 48_000;
const MIN_PIECE_CHARS = 200;
const MAX_TOOL_INPUT_CHARS = 500;
const MAX_TOOL_OUTPUT_CHARS = 1_500;
const MAX_ATTACHMENT_CHARS = 12_000;
const CUT = "\n[…]\n";

export function cutMiddle(text: string, max: number): string {
  if (text.length <= max) return text;
  const room = max - CUT.length;
  if (room < 2) return text.slice(0, max);
  const head = Math.ceil(room * 0.6);
  return text.slice(0, head) + CUT + text.slice(text.length - (room - head));
}

function textOf(content: unknown): string[] {
  return (Array.isArray(content) ? content : []).flatMap((part) => {
    const { type, text } = (part ?? {}) as { type?: string; text?: unknown };
    return type === "text" && typeof text === "string" && text ? [text] : [];
  });
}

function toolText(part: unknown): string {
  const detail = toolDetail(part);
  if (!detail) return "";
  const { toolName } = part as { toolName: string };
  const input = detail.input
    ? ` ${cutMiddle(detail.input.text, MAX_TOOL_INPUT_CHARS)}`
    : "";
  const output = detail.output
    ? `\nOutput: ${cutMiddle(detail.output, MAX_TOOL_OUTPUT_CHARS)}`
    : "";
  return `(Used ${toolName}:${input}${output})`;
}

const fileText = (raw: unknown) =>
  textOf((raw as { content?: unknown } | null)?.content).join("\n");

function attachmentText(raw: unknown, max: number): string {
  const { name } = (raw ?? {}) as { name?: unknown };
  const body = cutMiddle(fileText(raw), max);
  if (typeof name !== "string" || !name) return body;
  return `(Attached file ${name}${body ? `:\n${body}` : ""})`;
}

const joined = (texts: string[]) => texts.filter(Boolean).join("\n\n");

const filesText = ({ attachments = [] }: MessageLike, fileChars = MAX_ATTACHMENT_CHARS) =>
  joined(attachments.map((file) => attachmentText(file, fileChars)));

const typedText = ({ content }: MessageLike) =>
  joined(content.map((part) => textOf([part])[0] ?? toolText(part))).trimEnd();

const messageText = (message: MessageLike) =>
  joined([filesText(message), typedText(message)]).trim();

/** What `usual`, a cut `messageText`, still has of the typed text. */
function typedLeft(message: MessageLike, usual: string): string {
  const files = filesText(message);
  const typed = typedText(message);
  if (usual.endsWith(typed)) return typed;
  if (usual.startsWith(files)) return usual.slice(files.length).trimStart();
  // The typed text can have such a mark of its own, so the first one with only typed text behind it counts.
  return usual.split(CUT).map((_, index, parts) => parts.slice(index + 1).join(CUT)).find((left) => typed.endsWith(left)) ?? "";
}

const speaks = ({ role }: MessageLike) =>
  role === "user" || role === "assistant";

/** Errs high: short words cost a token per four letters and at least one, long ones, those with no vowel but a (codes, sequences) and Cyrillic one per two, spaces one per sixteen, rarer scripts, maths and emoji two a character, anything else (tabs too) one. */
export function tokensAtMost(text: string): number {
  let tokens = text.length;
  for (const [run, latin = "", cyrillic = "", rare = "", spaces = ""] of text.matchAll(
    / ?([a-z]+)| ?([\u0400-\u04ff]+)|([\u0530-\u058f\u0700-\u08ff\u0980-\u0dff\u0e80-\u1dff\u2070-\u22ff\ud800-\udfff]+)|( +)/g,
  ))
    tokens += Math.max(1, latin.length / (latin.length < 10 && /[eiouy]/.test(latin) ? 4 : 2), cyrillic.length / 2, rare.length * 2, spaces.length / 16) - run.length;
  return tokens;
}

// A 12-megapixel photo at 28 x 28 pixels a token. Most models take far less, but which one does is not known here.
const PICTURE_TOKENS = 16_512;

/** Tokens of messages, sent or saved. How long a clip or video is cannot be told, so one leaves no room. */
export function sentTokens(value: unknown): number {
  if (typeof value === "string") return tokensAtMost(value);
  if (!value || typeof value !== "object") return 0;
  const { type } = value as { type?: unknown };
  if (type === "image" || type === "image_url") return PICTURE_TOKENS;
  if (type === "audio" || type === "input_audio" || type === "file" || type === "video_url") return Infinity;
  return Object.values(value).reduce<number>((sum, part) => sum + sentTokens(part), 0);
}

/** The same context with its cut files as long as `tokens` allow: whole, or all cut to the same length. */
export function withLongerFiles(
  context: ChatMessage[],
  messages: readonly MessageLike[],
  tokens: number,
): ChatMessage[] {
  if (tokens <= 0) return context;
  let best = context;
  let low = 0;
  const longest = Math.max(low, ...messages.flatMap(({ attachments = [] }) => attachments.map((file) => fileText(file).length)));
  // No real text has over eight characters a token, and counting a huge file freezes the page.
  let high = Math.min(longest, tokens * 8);
  let chars = high;
  do {
    const history = sideChatHistory(messages, undefined, chars);
    if (sentTokens(history) <= tokens) [best, low] = [history, chars];
    else high = chars;
    chars = Math.floor((low + high) / 2);
  } while (high - low > 200);
  return best;
}

/** With `fileChars`, a message whose files are cut gets that many characters of each, whatever the budget. */
export function sideChatHistory(
  messages: readonly MessageLike[],
  budget = SIDE_CHAT_HISTORY_CHARS,
  fileChars?: number,
): ChatMessage[] {
  const kept: ChatMessage[] = [];
  const lengthened = (message: MessageLike, usual: string) =>
    // Shorter than that, a cut could lose text that is there now.
    fileChars && fileChars >= Math.min(usual.length, MAX_ATTACHMENT_CHARS) && message.attachments?.some((file) => !usual.includes(fileText(file)))
      ? joined([filesText(message, fileChars), typedLeft(message, usual)])
      : usual;
  const most = Math.floor(budget / 2);
  let left = budget;
  let index = messages.length - 1;
  for (; index >= 0; index--) {
    const message = messages[index];
    if (!speaks(message)) continue;
    const whole = cutMiddle(messageText(message), most);
    if (!whole) continue;
    const fits = whole.length <= left;
    if (!fits && left < MIN_PIECE_CHARS) break;
    const usual = cutMiddle(whole, left);
    left -= usual.length;
    const text = lengthened(message, usual);
    const next = kept[0];
    // Strict chat templates want user and assistant to alternate.
    if (next?.role === message.role)
      next.content = `${text}\n\n${next.content}`;
    else
      kept.unshift({
        role: message.role as ChatMessage["role"],
        content: text,
      });
    if (!fits) break;
  }
  if (kept[0]?.role === "assistant") {
    const asked = messages
      .slice(0, Math.max(index, 0) + 1)
      .reverse()
      .find((message) => message.role === "user" && messageText(message));
    if (asked)
      kept.unshift({
        role: "user",
        content: lengthened(asked, cutMiddle(messageText(asked), MIN_PIECE_CHARS)),
      });
    else kept.shift();
  }
  return kept;
}

type Repo = {
  headId?: string | null;
  messages: { parentId?: string | null; message: Record<string, unknown> }[];
};

const isRunning = ({ message }: Repo["messages"][number]) =>
  (message.status as { type?: string } | undefined)?.type === "running";

export function repoWhileRunning<T>(given: T, partial = false): T {
  const repo = given as Repo;
  const running = repo.messages.find(isRunning);
  if (!running) return given;
  if (partial)
    return {
      ...repo,
      messages: repo.messages.map((item) =>
        item === running
          ? {
              ...item,
              message: {
                ...item.message,
                status: { type: "incomplete", reason: "cancelled" },
              },
            }
          : item,
      ),
    } as T;
  return {
    ...repo,
    headId: running.parentId ?? null,
    messages: repo.messages.filter((item) => item !== running),
  } as T;
}

/** The thread replaces a changed message, never edits it, so the same objects mean nothing to save. */
export function sameRepo(repo: unknown, before: unknown): boolean {
  const now = repo as Repo;
  const then = before as Repo;
  return (
    now.headId === then.headId &&
    now.messages.length === then.messages.length &&
    now.messages.every(
      ({ message, parentId }, index) =>
        message === then.messages[index].message &&
        parentId === then.messages[index].parentId,
    )
  );
}

export function repoWithDates<T>(given: unknown): T {
  const repo = given as Repo;
  return {
    ...repo,
    messages: repo.messages.map((item) => ({
      ...item,
      message: {
        ...item.message,
        createdAt: new Date(item.message.createdAt as string | Date),
      },
    })),
  } as T;
}

export function sideChatFileSessions(given: unknown): string[] {
  const found = new Set<string>();
  for (const { message } of (given as Repo | null)?.messages ?? []) {
    const { content } = message;
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      const result = (part as { result?: unknown } | null)?.result;
      const { sessionId } = (result ?? {}) as { sessionId?: unknown };
      // A project's folder holds every chat's files, and Files lists the chat's own project already.
      if (typeof sessionId === "string" && sessionId && !sessionId.startsWith("project-")) found.add(sessionId);
    }
  }
  return [...found];
}
