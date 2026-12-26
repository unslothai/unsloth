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

function attachmentText(raw: unknown): string {
  const { name, content } = (raw ?? {}) as {
    name?: unknown;
    content?: unknown;
  };
  const body = cutMiddle(textOf(content).join("\n"), MAX_ATTACHMENT_CHARS);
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

function messageText(message: MessageLike): string {
  return [
    ...(message.attachments ?? [])
      .filter((attachment) => picturesIn(attachment).length === 0)
      .map(attachmentText),
    ...message.content.map((part) => textOf([part])[0] ?? toolText(part)),
  ]
    .filter(Boolean)
    .join("\n\n")
    .trim();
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

export function sideChatHistory(
  messages: readonly MessageLike[],
  budget = SIDE_CHAT_HISTORY_CHARS,
): SideChatMessage[] {
  const kept: SideChatMessage[] = [];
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
    const text = cutMiddle(whole, Math.max(left - names, 0));
    left -= text.length + names;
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
      kept.unshift(sideMessage(asked, cutMiddle(messageText(asked), MIN_PIECE_CHARS)));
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

/** A repo read back from storage has its dates as text, which the thread cannot show. */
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
