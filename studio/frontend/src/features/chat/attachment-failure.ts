// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Attachment, PendingAttachment } from "@assistant-ui/react";

export type AttachmentFailure = {
  message: string;
  password?: "needed" | "wrong";
};

export function failedAttachment(
  attachment: PendingAttachment,
  failure: AttachmentFailure,
): PendingAttachment & { failure: AttachmentFailure } {
  return { ...attachment, status: { type: "incomplete", reason: "error" }, failure };
}

// One object: store selectors compare what they read by identity, so a new one each time renders forever.
const NO_REASON: AttachmentFailure = { message: "" };

export function attachmentFailure(attachment: Attachment): AttachmentFailure | null {
  if (attachment.status.type !== "incomplete" || attachment.status.reason !== "error") return null;
  return (attachment as { failure?: AttachmentFailure }).failure ?? NO_REASON;
}

export function firstFailedFile(attachments: readonly Attachment[]): Attachment | undefined {
  return attachments.find((attachment) => attachment.type !== "image" && attachmentFailure(attachment));
}

const OLE_FILE = [0xd0, 0xcf, 0x11, 0xe0];

export async function isLockedOfficeFile(file: File): Promise<boolean> {
  const header = new DataView(await file.slice(0, 512).arrayBuffer());
  if (header.byteLength < 512 || OLE_FILE.some((byte, at) => header.getUint8(at) !== byte)) return false;
  const sector = 1 << header.getUint16(30, true);
  const directory = (header.getUint32(48, true) + 1) * sector;
  const names = new TextDecoder("utf-16le").decode(await file.slice(directory, directory + 4096).arrayBuffer());
  return names.includes("EncryptedPackage");
}
