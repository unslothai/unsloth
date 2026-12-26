// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { documentKind, isMarkdown } from "@/components/file-viewer";
import { isTextAttachment } from "@/features/chat";
import { getDocumentFileUrl } from "../api/rag-api";
import type { RagDocument } from "../types/rag";

/** maxBytes 0 means no cap. */
export async function fetchSourceFile(
  doc: Pick<RagDocument, "id" | "filename">,
  maxBytes: number,
): Promise<File | null> {
  const response = await fetch(await getDocumentFileUrl(doc.id));
  if (!response.ok) return null;
  if (maxBytes && Number(response.headers.get("content-length")) > maxBytes) {
    void response.body?.cancel();
    return null;
  }
  const blob = await response.blob();
  if (blob.size === 0 || (maxBytes && blob.size > maxBytes)) return null;
  const name = doc.filename.split("/").pop() ?? doc.filename;
  // Empty type: judge by extension.
  const type = blob.type === "application/octet-stream" ? "" : blob.type;
  return new File([blob], name, { type });
}

export function isViewableSource(name: string): boolean {
  return (
    documentKind(name) !== null ||
    isMarkdown(name) ||
    isTextAttachment(name, undefined)
  );
}

export function asViewerFile(file: File): File {
  const textual =
    documentKind(file.name, file.type) === null &&
    !isMarkdown(file.name, file.type);
  return textual ? new File([file], file.name, { type: "text/plain" }) : file;
}
