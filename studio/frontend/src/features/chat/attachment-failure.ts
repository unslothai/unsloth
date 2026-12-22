// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Attachment, PendingAttachment } from "@assistant-ui/react";

/** Why a file in the composer can't be sent. The runtime's status has no room for a reason. */
export type AttachmentFailure = {
  message: string;
  /** The file is a locked PDF: ask for its password, again when the last one was wrong. */
  password?: "needed" | "wrong";
};

export function failedAttachment(
  attachment: PendingAttachment,
  failure: AttachmentFailure,
): PendingAttachment & { failure: AttachmentFailure } {
  return { ...attachment, status: { type: "incomplete", reason: "error" }, failure };
}

/** Null unless the file failed. A failure the runtime recorded itself has no message. */
export function attachmentFailure(attachment: Attachment): AttachmentFailure | null {
  if (attachment.status.type !== "incomplete" || attachment.status.reason !== "error") return null;
  return (attachment as { failure?: AttachmentFailure }).failure ?? { message: "" };
}

/** Images leave the composer when they fail; other files stay, marked, until removed or retried. */
export function firstFailedFile(attachments: readonly Attachment[]): Attachment | undefined {
  return attachments.find((attachment) => attachment.type !== "image" && attachmentFailure(attachment));
}

const OLE_FILE = [0xd0, 0xcf, 0x11, 0xe0];

/** Office wraps a locked .docx, .xlsx or .pptx in an old-style container that names its encrypted part. */
export async function isLockedOfficeFile(file: File): Promise<boolean> {
  const header = new DataView(await file.slice(0, 512).arrayBuffer());
  if (header.byteLength < 512 || OLE_FILE.some((byte, at) => header.getUint8(at) !== byte)) return false;
  const sector = 1 << header.getUint16(30, true);
  const directory = (header.getUint32(48, true) + 1) * sector;
  const names = new TextDecoder("utf-16le").decode(await file.slice(directory, directory + 4096).arrayBuffer());
  return names.includes("EncryptedPackage");
}
