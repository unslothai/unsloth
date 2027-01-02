// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isMcpToolOnly } from "../api/mcp-image.ts";
import { toolDetail } from "./activity.ts";

type MessageLike = {
  role: string;
  content: readonly unknown[];
  attachments?: readonly unknown[];
};
type Picture = { name: string; url: string };
export type SideChatMessage = {
  role: "user" | "assistant";
  content: string;
  pictures?: Picture[];
  /** its picture is the only file of the turn. */
  lone?: boolean;
};

export const SIDE_CHAT_HISTORY_CHARS = 48_000;
const MAX_PICTURES = 8;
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

function toolText(part: unknown, outputChars = MAX_TOOL_OUTPUT_CHARS): string {
  const detail = toolDetail(part);
  if (!detail) return "";
  const { toolName } = part as { toolName: string };
  const input = detail.input
    ? ` ${cutMiddle(detail.input.text, MAX_TOOL_INPUT_CHARS)}`
    : "";
  const output = detail.output
    ? `\nOutput: ${cutMiddle(detail.output, outputChars)}`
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

function picturesIn(source: unknown): Picture[] {
  const { name, content } = source as { name?: string; content?: unknown[] };
  if (isMcpToolOnly(source)) return [];
  return (content ?? []).flatMap((part) => {
    const { type, image } = part as { type: string; image?: string };
    return type === "image" && !isMcpToolOnly(part) && /^(?:data:|https?:)/i.test(image ?? "")
      ? [{ name: name || "image", url: image as string }]
      : [];
  });
}

const pictureNames = (pictures: readonly Picture[]) =>
  pictures.map(({ name }) => `(Attached file ${name})`);

function picturesOf({ role, content, attachments = [] }: MessageLike): Picture[] {
  return role === "user" ? [{ content }, ...attachments].flatMap(picturesIn) : [];
}

const joined = (texts: string[]) => texts.filter(Boolean).join("\n\n");

const filesText = ({ attachments = [] }: MessageLike, fileChars = MAX_ATTACHMENT_CHARS) =>
  joined(attachments.filter((file) => !picturesIn(file).length).map((file) => attachmentText(file, fileChars)));

const typedText = ({ content }: MessageLike, outputChars?: number) =>
  joined(content.map((part) => textOf([part])[0] ?? toolText(part, outputChars))).trimEnd();

const messageText = (message: MessageLike) =>
  joined([filesText(message), typedText(message)]).trim();

function typedLeft(message: MessageLike, usual: string): string {
  const files = filesText(message);
  const typed = typedText(message);
  if (usual.endsWith(typed)) return typed;
  if (usual.startsWith(files)) return usual.slice(files.length).trimStart();
  for (let at = usual.indexOf(CUT); at !== -1; at = usual.indexOf(CUT, at + CUT.length)) {
    const suffix = usual.slice(at + CUT.length);
    if (typed.endsWith(suffix)) return suffix;
  }
  return "";
}

function sideMessage(message: MessageLike, content: string): SideChatMessage {
  const pictures = picturesOf(message);
  const lone =
    pictures.length === 1 &&
    (message.attachments ?? []).every((attachment) => picturesIn(attachment).length > 0);
  return {
    role: message.role as SideChatMessage["role"],
    content,
    ...(pictures.length > 0 ? { pictures } : {}),
    ...(lone ? { lone } : {}),
  };
}

const speaks = ({ role }: MessageLike) =>
  role === "user" || role === "assistant";

export function tokensAtMost(text: string): number {
  let tokens = text.length;
  for (const [run, latin = "", cyrillic = "", rare = "", spaces = ""] of text.matchAll(
    / ?([a-z]+)| ?([\u0400-\u04ff]+)|([\u0530-\u058f\u0700-\u08ff\u0980-\u0dff\u0e80-\u1dff\u2070-\u22ff\u2581-\u2587\u2800-\u28ff\ud800-\udfff]+)|( +)/g,
  ))
    tokens += Math.max(1, latin.length / (latin.length < 10 && /[eiouy]/.test(latin) ? 4 : 2), cyrillic.length / 2, rare.length * 2, spaces.length / 16) - run.length;
  return tokens;
}

const PICTURE_TOKENS = 16_512;

export function sentTokens(value: unknown): number {
  if (typeof value === "string") return tokensAtMost(value);
  if (!value || typeof value !== "object") return 0;
  const { type } = value as { type?: unknown };
  if (type === "image" || type === "image_url") return PICTURE_TOKENS;
  if (type === "audio" || type === "input_audio" || type === "file" || type === "video_url") return Infinity;
  return Object.values(value).reduce<number>((sum, part) => sum + sentTokens(part), 0);
}

export function withLongerFiles(
  context: SideChatMessage[],
  messages: readonly MessageLike[],
  tokens: number,
  seesPictures = false,
): SideChatMessage[] {
  if (tokens <= 0) return context;
  let best = context;
  let low = 0;
  const longest = Math.max(low, ...messages.flatMap(({ attachments = [] }) => attachments.map((file) => fileText(file).length)));
  let high = Math.floor(Math.min(longest, tokens * 8));
  let chars = high;
  do {
    const history = sideChatHistory(messages, undefined, chars);
    if (sentTokens(sideChatTurns(history, seesPictures)) <= tokens) [best, low] = [history, chars];
    else high = chars;
    chars = Math.floor((low + high) / 2);
  } while (high - low > 200);
  const length = (history: SideChatMessage[]) => history.reduce((sum, { content }) => sum + content.length, 0);
  const most = length(best) + SIDE_CHAT_HISTORY_CHARS;
  // Coarse steps: a cut that moves with every side question makes the model read everything after it again.
  for (let output = SIDE_CHAT_HISTORY_CHARS / 2; output > MAX_TOOL_OUTPUT_CHARS; output = Math.floor(output * 0.8)) {
    const history = sideChatHistory(messages, undefined, low, output);
    if (length(history) <= most && sentTokens(sideChatTurns(history, seesPictures)) <= tokens) return history;
  }
  return best;
}

export function sideChatHistory(
  messages: readonly MessageLike[],
  budget = SIDE_CHAT_HISTORY_CHARS,
  fileChars?: number,
  outputChars?: number,
): SideChatMessage[] {
  const kept: SideChatMessage[] = [];
  const lengthened = (message: MessageLike, usual: string) =>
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
    // Any picture may end up as its name.
    const names = pictureNames(picturesOf(message)).join("\n\n").length;
    if (!whole && !names) continue;
    const fits = whole.length + names <= left;
    if (!fits && left < MIN_PIECE_CHARS) break;
    const usual = cutMiddle(whole, Math.max(left - names, 0));
    left -= usual.length + names;
    // Once a turn itself was cut, its results stay short.
    const longerResults = outputChars && !message.attachments?.length && usual === messageText(message);
    const text = longerResults ? typedText(message, outputChars).trim() : lengthened(message, usual);
    const turn = sideMessage(message, text);
    const next = kept[0];
    // Strict chat templates want user and assistant to alternate.
    if (next?.role === message.role) {
      next.content = [text, next.content].filter(Boolean).join("\n\n");
      if (turn.pictures) next.pictures = [...turn.pictures, ...(next.pictures ?? [])];
      next.lone = false;
    } else kept.unshift(turn);
    if (!fits) break;
  }
  if (kept[0]?.role === "assistant") {
    const asked = messages
      .slice(0, Math.max(index, 0) + 1)
      .reverse()
      .find(
        (message) =>
          message.role === "user" &&
          (messageText(message) || picturesOf(message).length > 0),
      );
    if (asked)
      kept.unshift(sideMessage(asked, lengthened(asked, cutMiddle(messageText(asked), MIN_PIECE_CHARS))));
    else kept.shift();
  }
  return kept;
}

export function sideChatTurns(
  history: readonly SideChatMessage[],
  seesPictures: boolean,
  firstPictureLeads = false,
) {
  let room = seesPictures ? MAX_PICTURES : 0;
  const turns = [...history]
    .reverse()
    .map(({ role, content, pictures = [], lone }) => {
      const named = pictures.slice(0, Math.max(0, pictures.length - room));
      const shown = pictures.slice(named.length);
      room -= shown.length;
      const text = [...pictureNames(named), content]
        .filter(Boolean)
        .join("\n\n");
      return { role, text, shown, lone };
    })
    .reverse();
  const first = turns.find(({ shown }) => shown.length > 0);
  return turns.map((turn) => {
    const { role, text, shown, lone } = turn;
    if (shown.length === 0) return { role, content: text };
    const words = text ? [{ type: "text" as const, text }] : [];
    const images = shown.map(({ url }) => ({ type: "image_url" as const, image_url: { url } }));
    const leads = firstPictureLeads && lone && turn === first;
    return { role, content: leads ? [...images, ...words] : [...words, ...images] };
  });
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

/** New ids, so no two messages on the page share one. */
export function repoCopy<T>(given: T, id: string): T {
  const repo = repoWhileRunning(given, true) as Repo;
  const ids = new Map(repo.messages.map(({ message }, index) => [message.id, `${id}-${index}`]));
  const renamed = (old: string | null | undefined) => (old ? (ids.get(old) ?? null) : null);
  return {
    headId: renamed(repo.headId),
    messages: repo.messages.map(({ parentId, message }) => ({
      parentId: renamed(parentId),
      message: { ...message, id: renamed(message.id as string) },
    })),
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
