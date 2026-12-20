// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ChatFile } from "./chat-files";

export type SummarySource =
  | {
      kind: "attachment";
      id: string;
      messageId: string;
      name: string;
      /** First image part, for a thumbnail. */
      image: string | null;
    }
  | {
      kind: "link";
      id: string;
      messageId: string;
      url: string;
      title: string;
    };

type MessageLike = {
  id: string;
  role: string;
  content: readonly unknown[];
  attachments?: readonly unknown[];
};

type AttachmentLike = { id?: unknown; name?: unknown; content?: unknown };
type PartLike = {
  type?: unknown;
  sourceType?: unknown;
  url?: unknown;
  title?: unknown;
  image?: unknown;
};

// Where the server copies attachments for tools (core/inference/tools.py _ATTACHMENTS_DIR).
const ATTACHMENTS_DIR = ".unsloth_attachments/";

function firstImage(content: unknown): string | null {
  if (!Array.isArray(content)) return null;
  for (const raw of content) {
    const part = raw as PartLike | null;
    if (part?.type === "image" && typeof part.image === "string") return part.image;
  }
  return null;
}

/** What the chat read: the user's attachments and the web pages its answers cite, newest first. */
export function threadSources(messages: readonly MessageLike[]): SummarySource[] {
  const sources: SummarySource[] = [];
  const seen = new Set<string>();
  for (const message of messages) {
    if (message.role === "user" && Array.isArray(message.attachments)) {
      message.attachments.forEach((raw, index) => {
        const attachment = raw as AttachmentLike | null;
        const name = typeof attachment?.name === "string" ? attachment.name : "";
        if (!name) return;
        const id = `attachment:${typeof attachment?.id === "string" ? attachment.id : `${message.id}:${index}`}`;
        if (seen.has(id)) return;
        seen.add(id);
        sources.push({
          kind: "attachment",
          id,
          messageId: message.id,
          name,
          image: firstImage(attachment?.content),
        });
      });
    }
    for (const raw of message.content) {
      const part = raw as PartLike | null;
      if (part?.type !== "source" || part.sourceType !== "url") continue;
      if (typeof part.url !== "string" || !part.url) continue;
      const id = `link:${part.url}`;
      if (seen.has(id)) continue;
      seen.add(id);
      sources.push({
        kind: "link",
        id,
        messageId: message.id,
        url: part.url,
        title: typeof part.title === "string" ? part.title : "",
      });
    }
  }
  return sources.reverse();
}

/** The server's copy of a user's attachment, which Sources already lists. */
export function isAttachmentCopy(file: ChatFile): boolean {
  return Boolean(file.sandbox?.name.startsWith(ATTACHMENTS_DIR));
}

/** What the chat made, newest first; snippets after files, and the user's own uploads left to Sources. */
export function summaryOutputs(files: readonly ChatFile[]): ChatFile[] {
  const kept = files.filter((file) => !isAttachmentCopy(file));
  const named = kept.filter((file) => file.messageId !== null).reverse();
  const loose = kept.filter((file) => file.messageId === null);
  return [...named, ...loose].sort(
    (a, b) => Number(a.kind === "code") - Number(b.kind === "code"),
  );
}

export function linkDomain(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}
