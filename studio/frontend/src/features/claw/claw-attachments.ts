// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import type {
  AttachmentAdapter,
  CompleteAttachment,
  PendingAttachment,
} from "@assistant-ui/react";
import { toast } from "sonner";
import { translate } from "@/i18n";

/** What a window message may carry, as the claw's API accepts it. */
export const CLAW_MAX_FILES = 10;
export const CLAW_MAX_FILE_BYTES = 50 * 1024 * 1024;

/** The claw threads the Claw window shows now (ClawStage marks them). */
const shown = new Set<string>();

export function showClawThread(threadId: string): () => void {
  shown.add(threadId);
  return () => {
    shown.delete(threadId);
  };
}

export function isShownClawThread(threadId: string | null | undefined): boolean {
  return Boolean(threadId) && shown.has(threadId as string);
}

/** A file for the claw kept as it is: the claw saves it in its inbox when the message is sent and
 * tells its model about it, whatever Chat's own model could read. */
class ClawAttachmentAdapter implements AttachmentAdapter {
  readonly accept = "*";

  async add({ file }: { file: File }): Promise<PendingAttachment> {
    if (file.size > CLAW_MAX_FILE_BYTES) {
      const reason = translate("claw.composer.fileTooLarge", { name: file.name });
      toast.error(reason);
      throw new Error(reason);
    }
    return {
      id: crypto.randomUUID(),
      type: file.type.startsWith("image/") ? "image" : "document",
      name: file.name,
      contentType: file.type || "application/octet-stream",
      file,
      status: { type: "requires-action", reason: "composer-send" },
    };
  }

  async send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    return { ...attachment, content: [], status: { type: "complete" } };
  }

  async remove(): Promise<void> {}
}

/** Chat's adapter, or the claw's while the composer belongs to a claw thread. */
export class ClawAwareAttachmentAdapter implements AttachmentAdapter {
  readonly accept = "*";
  private readonly claw = new ClawAttachmentAdapter();
  private readonly clawIds = new Set<string>();
  private readonly chat: AttachmentAdapter;
  private readonly inClawThread: () => boolean;

  constructor(chat: AttachmentAdapter, inClawThread: () => boolean) {
    this.chat = chat;
    this.inClawThread = inClawThread;
  }

  add(state: { file: File }) {
    if (!this.inClawThread()) return this.chat.add(state);
    return this.claw.add(state).then((attachment) => {
      this.clawIds.add(attachment.id);
      return attachment;
    });
  }

  send(attachment: PendingAttachment): Promise<CompleteAttachment> {
    return this.clawIds.has(attachment.id)
      ? this.claw.send(attachment)
      : this.chat.send(attachment);
  }

  remove(attachment: Parameters<AttachmentAdapter["remove"]>[0]): Promise<void> {
    if (this.clawIds.delete(attachment.id)) return this.claw.remove();
    return this.chat.remove(attachment);
  }
}
