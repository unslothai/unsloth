// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerStoreStubResolver } from "./helpers/kit.ts";
import { setAuthFetchHandler } from "./helpers/store-stubs/auth.ts";

registerStoreStubResolver();

const { extractDocxAttachmentText, readAttachmentText } = await import(
  "../src/features/chat/attachment-content.ts"
);

const DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";

/** Answers extract-text with `body` and returns the form of each upload. */
function serve(body: unknown, status = 200): FormData[] {
  const uploads: FormData[] = [];
  setAuthFetchHandler((input, init) => {
    assert.equal(input, "/api/rag/extract-text");
    uploads.push(init?.body as FormData);
    return new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  });
  return uploads;
}

const uploadedName = (form: FormData) => (form.get("file") as File).name;

test.afterEach(() => setAuthFetchHandler(null));

test("a Word attachment is read by the server, comments included, and its preview reuses the read", async () => {
  const uploads = serve({ text: "Up 12%\n\nComments\n[Comment: Fine]", truncated: false });
  const file = new File(["docx"], "report.docx", { type: DOCX_MIME });

  assert.equal(await extractDocxAttachmentText(file), "Up 12%\n\nComments\n[Comment: Fine]");
  assert.deepEqual(await readAttachmentText(file, file.name, file.type), {
    label: "DOCX",
    text: "Up 12%\n\nComments\n[Comment: Fine]",
    truncated: false,
  });
  assert.equal(uploads.length, 1);
  assert.equal(uploadedName(uploads[0]!), "report.docx");
  assert.equal(uploads[0]!.get("comments"), "true");
});

test("a Word file known only by its type is uploaded under a name the server reads, once", async () => {
  const uploads = serve({ text: "Hello", truncated: false });
  const file = new File(["docx"], "report", { type: DOCX_MIME });

  assert.equal(await extractDocxAttachmentText(file), "Hello");
  assert.equal(await extractDocxAttachmentText(file), "Hello");
  assert.deepEqual(uploads.map(uploadedName), ["report.docx"]);
});

test("a Word file over 50 MB previews, and one with no text still attaches while its original is kept", async () => {
  const sized = (size: number) =>
    Object.defineProperty(new File(["docx"], "scan.docx", { type: DOCX_MIME }), "size", { value: size });
  serve({ text: "Long", truncated: false });
  const large = sized(60 * 1024 * 1024);
  assert.equal((await readAttachmentText(large, large.name, large.type)).text, "Long");

  serve({ text: "", truncated: false });
  assert.equal(await extractDocxAttachmentText(sized(1024)), "");
  // Past 50 MB no original is stored, so the model would be left with an empty attachment.
  await assert.rejects(extractDocxAttachmentText(sized(60 * 1024 * 1024)), /scan\.docx has no text to read/);
});

test("a Word file the server cannot read fails with the server's reason, or as locked", async () => {
  serve({ detail: "report.docx could not be read: file is not a valid archive" }, 422);
  await assert.rejects(
    extractDocxAttachmentText(new File(["x"], "report.docx")),
    /report\.docx could not be read: file is not a valid archive/,
  );

  const provider = readSrc("features/chat/runtime-provider.tsx");
  const adapter = provider.slice(
    provider.indexOf("class DocxAttachmentAdapter"),
    provider.indexOf("const OFFICE_LABELS"),
  );
  assert.match(adapter, /return await extractDocxAttachmentText\(file\);/);
  assert.match(adapter, /throw new Error\(await officeFileError\(file, \(cause as Error\)\.message\)\);/);
});
