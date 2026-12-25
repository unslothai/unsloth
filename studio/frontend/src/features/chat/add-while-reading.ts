// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PendingAttachment } from "@assistant-ui/react";
import { toast } from "sonner";
import { type AttachmentFailure, failedAttachment } from "./attachment-failure";
import { noteAttachmentLength } from "./attachment-length";

export type Readings<T = string> = Map<string, Promise<T>>;

const stops = new WeakMap<Promise<unknown>, AbortController>();

/** Forgets a removed attachment's reading, and ends it if it still runs. */
export function dropReading<T>(readings: Readings<T>, id: string): void {
  const reading = readings.get(id);
  readings.delete(id);
  if (reading) stops.get(reading)?.abort();
}

type Read = { text: string | null; refused?: string | null; warning?: string };

export async function* addWhileReading<T>(
  file: File,
  readings: Readings<T>,
  read: (signal: AbortSignal) => Promise<T>,
  check: (value: T) => Read = (value) => ({ text: value as string | null }),
): AsyncGenerator<PendingAttachment, void> {
  const attachment = {
    id: crypto.randomUUID(),
    type: "document",
    name: file.name,
    contentType: file.type,
    file,
    status: { type: "running", reason: "uploading", progress: 0 },
  } satisfies PendingAttachment;
  const stop = new AbortController();
  const reading = read(stop.signal);
  stops.set(reading, stop);
  reading.catch(() => undefined);
  readings.set(attachment.id, reading);
  yield attachment;
  let failure: AttachmentFailure | null = null;
  let warning: string | undefined;
  try {
    const { text, refused, ...rest } = check(await reading);
    noteAttachmentLength(file, text);
    if (refused) failure = { message: refused };
    warning = rest.warning;
  } catch (cause) {
    const { message, password } = cause as AttachmentFailure;
    failure = { message, ...(password && { password }) };
  }
  if (readings.get(attachment.id) !== reading) return;
  if (failure) {
    readings.delete(attachment.id);
    if (!failure.password) toast.error(failure.message);
    yield failedAttachment(attachment, failure);
    return;
  }
  if (warning) toast.warning(warning);
  yield { ...attachment, status: { type: "requires-action", reason: "composer-send" } };
}
