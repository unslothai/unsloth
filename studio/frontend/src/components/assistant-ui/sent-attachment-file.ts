// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { AttachmentSource } from "@/components/assistant-ui/use-attachment-source";
import { documentKind, sheetDelimiter } from "@/components/file-viewer/kind";
import {
  attachmentBodyText,
  fetchChatAttachmentBlob,
  isServerDocumentAttachmentName,
  isToolOnlyAttachmentName,
  parseAttachmentText,
} from "@/features/chat";

export const isSentText = ({ kind, file }: AttachmentSource) => !file && (kind === "text" || kind === "document");
export const keepsOriginal = (source: AttachmentSource) => source.hasOriginal && isSentText(source);

// Graphviz .dot and gettext .pot files share their endings with old Word and PowerPoint templates.
const TEMPLATE_NAMESAKES: [name: RegExp, text: RegExp][] = [
  [/\.dot$/i, /\b(?:di)?graph\b[^{}]{0,200}\{/i],
  [/\.pot$/i, /^msgid\b/m],
];

/** Whether a sent file's text was read out of it, rather than being the file itself. */
export function isExtracted({ name, contentType, text = "" }: AttachmentSource): boolean {
  const namesake = TEMPLATE_NAMESAKES.find(([ending]) => ending.test(name));
  if (namesake) return !namesake[1].test(text);
  if (parseAttachmentText(text).label || isServerDocumentAttachmentName(name) || isToolOnlyAttachmentName(name)) return true;
  const kind = documentKind(name, contentType);
  if (kind === "notebook") return !attachmentBodyText(text).trimStart().startsWith("{");
  return kind !== null && !sheetDelimiter(name, contentType);
}

export const textName = (name: string) => `${name.replace(/\.[^.]+$/, "")}.txt`;

export function sentText(source: AttachmentSource): File {
  const name = source.name || "attachment";
  const extracted = isExtracted(source);
  return new File([attachmentBodyText(source.text ?? "")], extracted ? textName(name) : name, {
    type: extracted ? "text/plain" : source.contentType || "text/plain",
  });
}

export async function storedOriginal(
  source: AttachmentSource,
  messageId: string,
  attachmentId: string,
): Promise<File | null> {
  const blob =
    source.text === undefined
      ? await fetchChatAttachmentBlob(messageId, attachmentId)
      : await fetchChatAttachmentBlob(messageId, attachmentId, true);
  // The server answers with the text when the original is gone, or 404 once the attachment was deleted.
  if (!blob || blob.type.startsWith("text/")) return null;
  return new File([blob], source.name || "attachment", { type: source.contentType || blob.type });
}

export async function sentFile(source: AttachmentSource, messageId: string, attachmentId: string): Promise<File> {
  return (await storedOriginal(source, messageId, attachmentId)) ?? sentText(source);
}
