// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { decodeEntities } from "../../../lib/decode-entities.ts";
import type { LiveFence } from "../artifacts/html-fences.ts";
import { findLiveFences } from "./live-fences.ts";
import { liveMarkOf } from "./live-replies.ts";
import { mayHoldLive } from "./live-word.ts";

export type LiveNames = { drawing: string; page: string };

const TITLE_RE = /<title[^>]*>([^<]*)<\/title>/i;

/** The path in a block that only names a page, or null when it holds the page itself. */
export function pageFileName(source: string): string | null {
  const path = source.trim();
  if (!/^[^\r\n<]+\.html?$/i.test(path)) return null;
  return /^(?:https?:)?\/\/|^www\./i.test(path) ? null : path;
}

/** The last part of a path, with either slash. */
export function fileNameOf(path: string): string {
  return path.split(/[\\/]/).at(-1) ?? path;
}

/** What a live block is called: its title, the page file it names, or "Drawing" or "Page". */
export function liveTitle(fence: LiveFence, names: LiveNames): string {
  const title = decodeEntities(TITLE_RE.exec(fence.source)?.[1] ?? "").replace(/\s+/g, " ").trim();
  // In JSX, braces hold code instead of words.
  if (title && !(fence.lang.endsWith("sx") && title.includes("{"))) return title;
  const path = fence.kind === "page" ? pageFileName(fence.source) : null;
  return path ? fileNameOf(path) : names[fence.kind];
}

/** Whether a message starts pages by itself, so the saved rows of its chat are needed. */
export function startsPages(
  message: { role: string; content: unknown; metadata?: unknown },
  pages?: boolean,
): boolean {
  if (message.role !== "assistant" || liveMarkOf(message.metadata) !== "pages") return false;
  const parts = Array.isArray(message.content) ? message.content : [];
  return parts.some(
    (part) => part?.type === "text" && findLiveFences(part.text, pages).some(({ kind }) => kind === "page"),
  );
}

/** The text with each live block replaced by its title. */
export function withLiveTitles(text: string, names: LiveNames, pages?: boolean): string {
  let out = "";
  let at = 0;
  for (const fence of findLiveFences(text, pages)) {
    out += text.slice(at, fence.start) + liveTitle(fence, names);
    at = fence.end;
  }
  return out + text.slice(at);
}

/** The same for the text parts of the assistant's messages. Everything else stays as it is. */
export function messagesWithLiveTitles<M extends { role: string; content: unknown }>(
  messages: readonly M[],
  names: LiveNames,
  pages?: boolean,
): M[] {
  const titled = (value: unknown): unknown =>
    typeof value === "string" && mayHoldLive(value) ? withLiveTitles(value, names, pages) : value;
  return messages.map((message) => {
    if (message.role !== "assistant") return message;
    const content = Array.isArray(message.content)
      ? message.content.map((part) =>
          part?.type === "text" ? { ...part, text: titled(part.text) } : part,
        )
      : titled(message.content);
    return { ...message, content };
  });
}
