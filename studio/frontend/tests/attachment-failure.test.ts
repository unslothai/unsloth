// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  attachmentFailure,
  failedAttachment,
  firstFailedFile,
  isLockedOfficeFile,
} from "../src/features/chat/attachment-failure.ts";
import { pdfPassword, pdfPasswordNeeded, rememberPdfPassword } from "../src/lib/pdf-passwords.ts";

type Pending = Parameters<typeof failedAttachment>[0];
const pending = (id: string, type: "image" | "document"): Pending => ({
  id,
  type,
  name: `${id}.bin`,
  contentType: "",
  file: new File(["x"], `${id}.bin`),
  status: { type: "requires-action", reason: "composer-send" },
});

test("a failed file is found with its reason; a failed image is not, since it leaves by itself", () => {
  const ready = pending("ready", "document");
  const image = failedAttachment(pending("photo", "image"), { message: "bad photo" });
  const file = failedAttachment(pending("notes", "document"), { message: "bad notes" });
  assert.equal(firstFailedFile([ready, image]), undefined);
  assert.equal(firstFailedFile([ready, image, file]), file);
  assert.equal(attachmentFailure(ready), null);
  assert.deepEqual(attachmentFailure(file), { message: "bad notes" });
  // The runtime marks an adapter that threw, with no reason of its own.
  assert.deepEqual(attachmentFailure({ ...ready, status: { type: "incomplete", reason: "error" } }), { message: "" });
});

function oleFile(entry: string): File {
  const bytes = new Uint8Array(512 * 3);
  const view = new DataView(bytes.buffer);
  bytes.set([0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1]);
  view.setUint16(30, 9, true);
  view.setUint32(48, 1, true);
  [...entry].forEach((char, at) => view.setUint16(1024 + at * 2, char.charCodeAt(0), true));
  return new File([bytes], "plan.docx");
}

test("a locked Office file is told apart from a damaged or older one", async () => {
  assert.equal(await isLockedOfficeFile(oleFile("EncryptedPackage")), true);
  assert.equal(await isLockedOfficeFile(oleFile("WordDocument")), false);
  assert.equal(await isLockedOfficeFile(new File(["PK damaged"], "plan.docx")), false);
  assert.equal(await isLockedOfficeFile(new File([], "plan.docx")), false);
});

test("a pdf's password is remembered for copies of that file only", async () => {
  const locked = new Blob(["%PDF-1.7 one /ID [<aa>]"]);
  assert.equal(await pdfPassword(locked), undefined);
  await rememberPdfPassword(locked, "secret");
  assert.equal(await pdfPassword(new Blob([await locked.arrayBuffer()])), "secret");
  assert.equal(await pdfPassword(new Blob(["%PDF-1.7 two /ID [<bb>]"])), undefined);
  assert.equal(pdfPasswordNeeded(Object.assign(new Error(), { name: "PasswordException", code: 1 })), "needed");
  assert.equal(pdfPasswordNeeded(Object.assign(new Error(), { name: "PasswordException", code: 2 })), "wrong");
  assert.equal(pdfPasswordNeeded(new Error("Invalid PDF structure")), null);
});
