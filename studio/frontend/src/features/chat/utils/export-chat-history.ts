// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { downloadBlobStreaming } from "@/lib/native-files";

import { backupAttachmentOriginals } from "../attachment-originals";
import { livePages } from "../live/live-pages";
import {
  type ChatExportData,
  filterArchivedChatExport,
} from "./archived-chat-export";
import { readBranchHead } from "./branch-head";
import { buildStoredChatExport } from "./chat-history-storage";

export async function buildChatExport(archived = false) {
  const failed = await livePages.settleForExport();
  const data = await buildStoredChatExport(archived);
  if (failed.size && data.threads.some((entry) => {
    const thread = entry as { id: string; archived?: boolean };
    return (!archived || thread.archived) && failed.has(thread.id);
  })) {
    throw new Error("Could not save page changes before exporting chats");
  }
  return data;
}

function dateStamp(): string {
  return new Date().toISOString().slice(0, 10);
}

const STRING_SLICE = 1 << 24;

// Firefox's JSON.stringify throws past ~2^28 chars, so long strings go in slices.
function pushJson(parts: string[], value: unknown): void {
  const long: string[] = [];
  const mark = `__unsloth_slice_${Math.random().toString(36).slice(2)}_`;
  const text = JSON.stringify(value, (_key, v: unknown) =>
    typeof v === "string" && v.length > STRING_SLICE
      ? `${mark}${long.push(v) - 1}`
      : v,
  );
  let at = 0;
  long.forEach((s, i) => {
    const token = `"${mark}${i}"`;
    const hit = text.indexOf(token, at);
    parts.push(text.slice(at, hit), '"');
    for (let j = 0; j < s.length; j += STRING_SLICE) {
      parts.push(JSON.stringify(s.slice(j, j + STRING_SLICE)).slice(1, -1));
    }
    parts.push('"');
    at = hit + token.length;
  });
  parts.push(text.slice(at));
}

// Per message: a backup with videos can outgrow the browser's longest string.
export function chatExportBlob({
  messages,
  threads,
  ...rest
}: ChatExportData): Blob {
  const selectedThreads = (threads as Array<{ id?: unknown }>).map((thread) => {
    const branchHeadId =
      typeof thread?.id === "string" ? readBranchHead(thread.id) : null;
    return branchHeadId ? { ...thread, branchHeadId } : thread;
  });
  const parts = [
    JSON.stringify({ ...rest, threads: selectedThreads }, null, 2).slice(0, -2),
    ',\n  "messages": [',
  ];
  messages.forEach((message, i) => {
    parts.push(i ? ",\n    " : "\n    ");
    pushJson(parts, message);
  });
  parts.push("\n  ]\n}");
  return new Blob(parts, { type: "application/json" });
}

async function chatBackupBlob(data: ChatExportData): Promise<Blob> {
  const backup = chatExportBlob(data);
  const prefix = ',\n  "attachmentOriginals":{';
  const close = "\n}";
  const suffix = `}${close}`;
  const entries = Object.entries(await backupAttachmentOriginals(data.messages));
  if (entries.length === 0) return backup;
  const parts: BlobPart[] = [backup.slice(0, -close.length), prefix];
  entries.forEach(([sha256, base64], index) => {
    parts.push(index ? ',"' : '"', sha256, '":"', base64, '"');
  });
  parts.push(suffix);
  return new Blob(parts, { type: backup.type });
}

export async function downloadChatExport(): Promise<void> {
  const data = await buildChatExport();
  await downloadBlobStreaming(
    await chatBackupBlob(data),
    `unsloth-chats-${dateStamp()}.json`,
  );
}

export async function buildArchivedChatExport() {
  return filterArchivedChatExport(await buildChatExport(true));
}

export async function downloadArchivedChatExport(): Promise<number> {
  const { data, archivedCount } = await buildArchivedChatExport();
  if (archivedCount === 0) {
    return 0;
  }
  await downloadBlobStreaming(
    await chatBackupBlob(data),
    `unsloth-archived-chats-${dateStamp()}.json`,
  );
  return archivedCount;
}
