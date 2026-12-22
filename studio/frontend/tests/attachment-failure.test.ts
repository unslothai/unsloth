// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ReadingTexts } from "../src/features/chat/add-while-reading.ts";
import { attachmentFailure, failedAttachment, firstFailedFile, isLockedOfficeFile } from "../src/features/chat/attachment-failure.ts";
import { pdfPassword, pdfPasswordNeeded, rememberPdfPassword } from "../src/lib/pdf-passwords.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { addWhileReading } = await import("../src/features/chat/add-while-reading.ts");

test("a failed file is found with its reason; a failed image leaves by itself", () => {
  const pending = (type: "image" | "document"): Parameters<typeof failedAttachment>[0] => ({
    id: type, type, name: "a", contentType: "", file: new File(["x"], "a"), status: { type: "requires-action", reason: "composer-send" },
  });
  const ready = pending("document");
  const file = failedAttachment(ready, { message: "bad" });
  assert.equal(firstFailedFile([ready, failedAttachment(pending("image"), { message: "bad" }), file]), file);
  assert.equal(attachmentFailure(ready), null);
  assert.deepEqual(attachmentFailure(file), { message: "bad" });
  assert.deepEqual(attachmentFailure({ ...ready, status: { type: "incomplete", reason: "error" } }), { message: "" });
});

test("a locked Office file is told apart from a damaged or older one", async () => {
  const ole = (entry: string) => {
    const bytes = new Uint8Array(1536);
    const view = new DataView(bytes.buffer);
    bytes.set([0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1]);
    view.setUint16(30, 9, true);
    view.setUint32(48, 1, true);
    [...entry].forEach((char, at) => view.setUint16(1024 + at * 2, char.charCodeAt(0), true));
    return bytes;
  };
  for (const [bytes, locked] of [[ole("EncryptedPackage"), true], [ole("WordDocument"), false], ["PK damaged", false]] as const) {
    assert.equal(await isLockedOfficeFile(new File([bytes], "a.docx")), locked);
  }
});

test("a pdf's password is remembered for copies of that file only", async () => {
  await rememberPdfPassword(new Blob(["%PDF one"]), "secret");
  assert.equal(await pdfPassword(new Blob(["%PDF one"])), "secret");
  assert.equal(await pdfPassword(new Blob(["%PDF two"])), undefined);
  const asked = (code: number) => pdfPasswordNeeded(Object.assign(new Error(), { name: "PasswordException", code }));
  assert.deepEqual([asked(1), asked(2), pdfPasswordNeeded(new Error())], ["needed", "wrong", null]);
});

test("a file is shown while it is read, then ready, marked as failed, or gone if removed", async () => {
  const file = new File(["x"], "a.docx");
  const add = async (read: () => Promise<string>, removed = false) => {
    const texts: ReadingTexts = new Map();
    const states: string[] = [];
    for await (const attachment of addWhileReading(file, texts, read)) {
      states.push(attachment.status.type);
      if (removed) texts.delete(attachment.id);
    }
    return [...states, texts.size];
  };
  assert.deepEqual(await add(async () => "text"), ["running", "requires-action", 1]);
  assert.deepEqual(await add(() => Promise.reject(new Error("bad"))), ["running", "incomplete", 0]);
  assert.deepEqual(await add(async () => "text", true), ["running", 0]);
});
