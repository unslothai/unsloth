// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  CompleteAttachment,
  ExportedMessageRepository,
  PendingAttachment,
} from "@assistant-ui/react";
import { fileToBase64 } from "@/lib/audio-utils";
import { decodeBase64Bytes } from "@/lib/base64-bytes";
import { fetchChatAttachmentBlob, uploadChatAttachmentOriginal } from "./api/chat-api";

export interface ChatAttachmentOriginal {
  sha256: string;
  sizeBytes: number;
}

const SHA256_RE = /^[0-9a-f]{64}$/;
const ORIGINAL_EXTENSIONS = /\.(pdf|docx|xlsx|xlsm|pptx|ipynb)$/i;
const ORIGINAL_TYPES: Record<string, string> = {
  "application/pdf": "pdf",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
  "application/vnd.ms-excel.sheet.macroenabled.12": "xlsm",
  "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
  "application/x-ipynb+json": "ipynb",
};

function originalUpload(file: File): File | null {
  if (ORIGINAL_EXTENSIONS.test(file.name)) return file;
  const type = file.type.split(";", 1)[0]!.trim().toLowerCase();
  const extension = Object.hasOwn(ORIGINAL_TYPES, type) ? ORIGINAL_TYPES[type] : undefined;
  return extension ? new File([file], `${file.name || "document"}.${extension}`, { type: file.type }) : null;
}

export function attachmentOriginal(attachment: unknown): ChatAttachmentOriginal | null {
  const original = (attachment as { original?: unknown } | null)?.original;
  if (!original || typeof original !== "object") return null;
  const { sha256, sizeBytes } = original as Partial<ChatAttachmentOriginal>;
  return typeof sha256 === "string" && typeof sizeBytes === "number" ? { sha256, sizeBytes } : null;
}

function isMcpToolOnlyAttachment(value: unknown): boolean {
  return (value as { mcpToolOnly?: unknown } | null)?.mcpToolOnly === true;
}

function imageUploadFile(file: File, complete: CompleteAttachment): File | null {
  const part = complete.content?.find(
    (entry): entry is { type: "image"; image: string } =>
      entry.type === "image" && typeof (entry as { image?: unknown }).image === "string",
  );
  if (!part) return null;
  if (
    complete.name === file.name &&
    (!complete.contentType || complete.contentType === file.type)
  ) {
    return file;
  }
  const match = /^data:([^;,]+)(?:;[^,]*)?;base64,(.+)$/i.exec(part.image);
  if (!match) return null;
  try {
    return new File([decodeBase64Bytes(match[2]!)], complete.name || file.name, {
      type: complete.contentType || match[1]!,
    });
  } catch {
    return null;
  }
}

export async function withAttachmentOriginal(
  pending: Pick<PendingAttachment, "file">,
  complete: CompleteAttachment,
  temporary: boolean,
  epoch: number,
  forPythonTool: boolean,
  forPythonImages = forPythonTool,
): Promise<CompleteAttachment> {
  // Other documents, and non-MCP images, are uploaded only for the python tool's sandbox.
  const upload =
    attachmentOriginal(complete) ||
    isMcpToolOnlyAttachment(complete) ||
    isMcpToolOnlyAttachment(pending)
      ? null
      : complete.type === "document"
        ? (originalUpload(pending.file) ?? (forPythonTool ? pending.file : null))
        : complete.type === "image" && forPythonImages
          ? imageUploadFile(pending.file, complete)
          : null;
  if (!upload) return complete;
  // A temporary chat keeps its files in memory, python tool or not: it promises nothing is saved.
  if (temporary) return { ...complete, file: upload } as CompleteAttachment;
  try {
    const original: ChatAttachmentOriginal = await uploadChatAttachmentOriginal(upload, epoch);
    return { ...complete, original } as CompleteAttachment;
  } catch {
    return complete;
  }
}

export async function persistAttachmentOriginals(
  attachments: readonly CompleteAttachment[] | undefined,
  epoch: number,
): Promise<CompleteAttachment[]> {
  return Promise.all(
    (attachments ?? []).map(async (attachment) => {
      const { file, ...rest } = attachment as CompleteAttachment & { file?: unknown };
      if (file === undefined) return attachment;
      // A file was kept only because a send wanted it stored (a python turn keeps documents and non-MCP images).
      const upload =
        file instanceof File && !attachmentOriginal(rest) && !isMcpToolOnlyAttachment(rest)
          ? (originalUpload(file) ?? file)
          : null;
      if (!upload) return rest as CompleteAttachment;
      try {
        const original: ChatAttachmentOriginal = await uploadChatAttachmentOriginal(upload, epoch);
        return { ...rest, original } as CompleteAttachment;
      } catch {
        return rest as CompleteAttachment;
      }
    }),
  );
}

/** Originals a save wrote, keyed by message id, then attachment id. */
export type SavedAttachmentOriginals = Map<string, Map<string, ChatAttachmentOriginal>>;

export function savedAttachmentOriginals(
  records: readonly { id: string; attachments?: readonly unknown[] }[],
): SavedAttachmentOriginals {
  const saved: SavedAttachmentOriginals = new Map();
  for (const { id, attachments } of records) {
    for (const attachment of attachments ?? []) {
      const original = attachmentOriginal(attachment);
      const attachmentId = (attachment as { id?: unknown }).id;
      if (!original || typeof attachmentId !== "string") continue;
      if (!saved.has(id)) saved.set(id, new Map());
      saved.get(id)!.set(attachmentId, original);
    }
  }
  return saved;
}

/** The open thread with the saved originals added, or null when none is missing; the next autosave would drop them. */
export function withSavedAttachmentOriginals(
  exported: ExportedMessageRepository,
  saved: SavedAttachmentOriginals,
): ExportedMessageRepository | null {
  let changed = false;
  const messages = exported.messages.map((item) => {
    const originals = saved.get(item.message.id);
    if (!originals || item.message.role !== "user") return item;
    let messageChanged = false;
    const attachments = (item.message.attachments ?? []).map((attachment) => {
      const original = originals.get(attachment.id);
      if (!original || attachmentOriginal(attachment)) return attachment;
      messageChanged = true;
      // The original replaces the in-memory file, as in persistAttachmentOriginals.
      const kept = { ...attachment, original } as CompleteAttachment & { file?: unknown };
      delete kept.file;
      return kept;
    });
    if (!messageChanged) return item;
    changed = true;
    return { ...item, message: { ...item.message, attachments } };
  });
  return changed ? { ...exported, messages } : null;
}

function backupAttachments(messages: readonly unknown[]) {
  return messages.flatMap((message) => {
    const { id: messageId, attachments } = (message ?? {}) as { id?: unknown; attachments?: unknown };
    if (typeof messageId !== "string" || !Array.isArray(attachments)) return [];
    return attachments.flatMap((attachment: { id?: unknown; name?: unknown; type?: unknown }) => {
      const original = attachmentOriginal(attachment);
      return original && SHA256_RE.test(original.sha256) && typeof attachment.id === "string"
        ? [{ messageId, attachmentId: attachment.id, name: String(attachment.name ?? ""), type: attachment.type, original }]
        : [];
    });
  });
}

const BACKUP_ORIGINALS_MAX_BYTES = 256 * 1024 * 1024;

export async function backupAttachmentOriginals(
  messages: readonly unknown[],
): Promise<Record<string, string>> {
  const originals: Record<string, string> = {};
  let remaining = BACKUP_ORIGINALS_MAX_BYTES;
  for (const { messageId, attachmentId, name, type, original } of backupAttachments(messages)) {
    if (Object.hasOwn(originals, original.sha256)) continue;
    const entryBytes = 4 * Math.ceil(original.sizeBytes / 3) + original.sha256.length + ',"":""'.length;
    if (entryBytes > remaining) continue;
    const blob = await fetchChatAttachmentBlob(messageId, attachmentId, true);
    const isOriginal =
      blob !== null &&
      blob.size === original.sizeBytes &&
      (blob.type === "application/octet-stream" ||
        (type === "image" && blob.type.startsWith("image/")));
    if (isOriginal) {
      originals[original.sha256] = await fileToBase64(new File([blob], name));
      remaining -= entryBytes;
    }
  }
  return originals;
}

export async function restoreAttachmentOriginals(backup: Record<string, unknown>): Promise<void> {
  const originals = backup.attachmentOriginals as Record<string, unknown> | undefined;
  if (!originals || typeof originals !== "object" || !Array.isArray(backup.messages)) return;
  const restored = new Set<string>();
  for (const { name, original } of backupAttachments(backup.messages)) {
    const data = originals[original.sha256];
    if (typeof data !== "string" || restored.has(original.sha256)) continue;
    await uploadChatAttachmentOriginal(new File([decodeBase64Bytes(data)], name));
    restored.add(original.sha256);
  }
}

// Unreferenced originals are swept after an hour; re-upload at half that to restart the clock.
const STAGED_UPLOAD_MAX_AGE_MS = 30 * 60 * 1000;

export function reuseStagedUpload(stagedAt: number | undefined, now = Date.now()): boolean {
  return stagedAt !== undefined && now - stagedAt < STAGED_UPLOAD_MAX_AGE_MS;
}
