// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { EditedFile } from "./chat-edits";
import type { ChatFile } from "./chat-files";

export type SummarySource =
  | {
      kind: "attachment";
      id: string;
      messageId: string;
      name: string;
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

export const SUMMARY_SECTIONS = [
  "environment",
  "changes",
  "activity",
  "tasks",
  "outputs",
  "sources",
  "connectors",
] as const;
export type SummarySectionId = (typeof SUMMARY_SECTIONS)[number];

export function summaryOrder(saved: unknown): SummarySectionId[] {
  const order = SUMMARY_SECTIONS.filter(
    (id) => Array.isArray(saved) && saved.includes(id),
  ).sort((a, b) => (saved as string[]).indexOf(a) - (saved as string[]).indexOf(b));
  SUMMARY_SECTIONS.forEach((id, at) => {
    if (!order.includes(id))
      order.splice(at ? order.indexOf(SUMMARY_SECTIONS[at - 1]) + 1 : 0, 0, id);
  });
  return order;
}

export function moveSection(
  order: SummarySectionId[],
  shown: readonly string[],
  id: SummarySectionId,
  key: string,
): SummarySectionId[] {
  const from = shown.indexOf(id);
  const places: Record<string, number> = {
    ArrowUp: from - 1,
    ArrowDown: from + 1,
    Home: 0,
    End: shown.length - 1,
  };
  const to = places[key] ?? from;
  const target = shown[to] as SummarySectionId | undefined;
  if (!target || target === id) return order;
  const next = order.filter((other) => other !== id);
  next.splice(next.indexOf(target) + (to > from ? 1 : 0), 0, id);
  return next;
}

const ATTACHMENTS_DIR = ".unsloth_attachments/";

function firstImage(content: unknown): string | null {
  if (!Array.isArray(content)) return null;
  for (const raw of content) {
    const part = raw as PartLike | null;
    if (part?.type === "image" && typeof part.image === "string") return part.image;
  }
  return null;
}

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

export function isAttachmentCopy(file: ChatFile): boolean {
  return Boolean(file.sandbox?.name.startsWith(ATTACHMENTS_DIR));
}

/** Each file with its net diff where that is known, or no edits when it is empty. */
export function withNetEdits(
  files: ChatFile[],
  edited: readonly EditedFile[],
  sessionOf: (madeIn?: number) => string,
): ChatFile[] {
  const nets = new Map(
    edited.map(({ path, madeIn, net }) => [`${sessionOf(madeIn)}\0${path}`, net]),
  );
  return files.map((file) => {
    const net =
      file.edits &&
      file.sandbox &&
      nets.get(`${file.sandbox.sessionId}\0${file.sandbox.name}`);
    // An empty diff still marks the file as edited.
    return net ? { ...file, edits: net.status === "unchanged" ? [] : [net.diff ?? ""] } : file;
  });
}

export function withoutFolderFiles(
  files: ChatFile[],
  folderSession: string,
  changed: ReadonlySet<string>,
): ChatFile[] {
  return files.filter(
    ({ messageId, sandbox }) =>
      messageId !== null ||
      sandbox?.sessionId !== folderSession ||
      changed.has(sandbox.name),
  );
}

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
