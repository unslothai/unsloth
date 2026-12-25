// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getAuthSessionEpoch } from "@/features/auth";
import { extractDocumentText } from "@/features/rag/api/rag-api";
import { toast } from "@/lib/toast";
import { MAX_SERVER_DOCUMENT_BYTES } from "./open-document-accept";
import { MAX_TEXT_ATTACHMENT_BYTES } from "./text-attachment-accept";

export class NoDocumentTextError extends Error {
  // Matched by name: runtime-provider loads this module lazily, so it cannot use instanceof.
  override name = "NoDocumentTextError";
}

// Per File, so the chip's preview reuses the upload the adapter already made.
const extracted = new WeakMap<File, Promise<string>>();

async function extract(file: File): Promise<string> {
  if (file.size > MAX_SERVER_DOCUMENT_BYTES) {
    throw new Error(`File is too large: ${file.name}`);
  }
  // As uploadChatAttachmentOriginal: one account's file must not settle into another's composer.
  const epoch = getAuthSessionEpoch();
  const sameAccount = () => {
    if (getAuthSessionEpoch() !== epoch) {
      throw new Error("The account changed while reading the file.");
    }
  };
  let result: Awaited<ReturnType<typeof extractDocumentText>>;
  try {
    result = await extractDocumentText(file, sameAccount, undefined, false, true, true);
    sameAccount();
  } catch (cause) {
    throw new Error(
      (cause as Error | undefined)?.message ||
        `File could not be read: ${file.name}`,
    );
  }
  if (!result.text.trim()) {
    throw new NoDocumentTextError(`${file.name} has no text to read.`);
  }
  if (result.warning) toast.warning(result.warning);
  const notes = [result.text];
  if (result.unread_pages?.length) {
    notes.push(`[Scanned pages that could not be read, so their text is missing here: ${result.unread_pages.join(", ")}.]`);
  }
  if (result.truncated) {
    notes.push(`[Truncated: the text stops after ${MAX_TEXT_ATTACHMENT_BYTES.toLocaleString("en-US")} bytes.]`);
  }
  return notes.join("\n\n");
}

/** *named* is the same file under a name the server knows, when its own has no extension to go by. */
export function extractServerDocumentText(file: File, named = file): Promise<string> {
  let pending = extracted.get(file);
  if (!pending) {
    pending = extract(named);
    extracted.set(file, pending);
    // A failed read (offline, signed out) may succeed when attached again.
    pending.catch(() => extracted.delete(file));
  }
  return pending;
}
