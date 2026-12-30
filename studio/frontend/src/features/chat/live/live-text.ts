// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { decodeEntities } from "../../../lib/decode-entities.ts";
import type { LiveFence } from "../artifacts/html-fences.ts";
import { closeLiveBlocks } from "./live-closing.ts";
import { findLiveFences } from "./live-fences.ts";
import { liveMarkOf } from "./live-replies.ts";
import { mayHoldLive } from "./live-word.ts";

export type LiveNames = { drawing: string; page: string };

const TITLE_RE = /<title[^<>]*>([^<]*)<\/title>/i;

export function pageFileName(source: string): string | null {
  const path = source.trim();
  if (!/^[^\r\n<]+\.html?$/i.test(path)) return null;
  return /^(?:https?:)?\/\/|^www\./i.test(path) ? null : path;
}

export function fileNameOf(path: string): string {
  return path.split(/[\\/]/).at(-1) ?? path;
}

export function liveTitle(fence: LiveFence, names: LiveNames): string {
  const title = decodeEntities(TITLE_RE.exec(fence.source)?.[1] ?? "").replace(/\s+/g, " ").trim();
  if (title && !(fence.lang.endsWith("sx") && title.includes("{"))) return title;
  const path = fence.kind === "page" ? pageFileName(fence.source) : null;
  return path ? fileNameOf(path) : names[fence.kind];
}

export function startsPages(message: { role: string; content: unknown; metadata?: unknown }): boolean {
  if (message.role !== "assistant" || liveMarkOf(message.metadata) !== "pages") return false;
  const parts = Array.isArray(message.content) ? message.content : [];
  return parts.some(
    (part) => part?.type === "text" && findLiveFences(part.text).some(({ kind }) => kind === "page"),
  );
}

export function withLiveTitles(reply: string, names: LiveNames, pages?: boolean): string {
  const text = closeLiveBlocks(reply);
  let out = "";
  let at = 0;
  for (const fence of findLiveFences(text, pages)) {
    out += text.slice(at, fence.start) + liveTitle(fence, names);
    at = fence.end;
  }
  return out + text.slice(at);
}

export function messagesWithLiveTitles<M extends { role: string; content: unknown }>(
  messages: readonly M[],
  names: LiveNames,
): M[] {
  const titled = (value: unknown): unknown =>
    typeof value === "string" && mayHoldLive(value) ? withLiveTitles(value, names) : value;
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
