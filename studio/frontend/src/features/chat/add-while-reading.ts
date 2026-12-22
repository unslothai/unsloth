// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PendingAttachment } from "@assistant-ui/react";
import { toast } from "sonner";
import { type AttachmentFailure, failedAttachment } from "./attachment-failure";
import { noteAttachmentLength } from "./attachment-length";

export type ReadingTexts = Map<string, Promise<string>>;

/** Shows the file while it is read, so Send waits for it. `read` throws the message the user sees. */
export async function* addWhileReading(file: File, texts: ReadingTexts, read: () => Promise<string>): AsyncGenerator<PendingAttachment, void> {
  const attachment = {
    id: crypto.randomUUID(),
    type: "document",
    name: file.name,
    contentType: file.type,
    file,
    status: { type: "running", reason: "uploading", progress: 0 },
  } satisfies PendingAttachment;
  const reading = read();
  reading.catch(() => undefined);
  texts.set(attachment.id, reading);
  yield attachment;
  let failure: AttachmentFailure | null = null;
  try {
    noteAttachmentLength(file, await reading);
  } catch (cause) {
    failure = { message: (cause as Error).message };
  }
  // Removed while reading: yielding again would put the card back.
  if (texts.get(attachment.id) !== reading) return;
  if (failure) {
    texts.delete(attachment.id);
    toast.error(failure.message);
    yield failedAttachment(attachment, failure);
    return;
  }
  yield { ...attachment, status: { type: "requires-action", reason: "composer-send" } };
}
