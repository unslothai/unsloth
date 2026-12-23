// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";
import {
  prepareQueuedPromptFiles,
  snapshotQueuedTextPrompt,
} from "../src/features/chat/utils/queued-text-attachments.ts";
import { readTextAttachmentOnce } from "../src/features/chat/text-attachment-accept.ts";

const accept = await import("../src/features/chat/open-document-accept.ts");
const { TOOL_ONLY_ATTACHMENT_EXTENSIONS } = accept;
const base64Bytes = await import("../src/lib/base64-bytes.ts");
const uploads: string[] = [];
const uploadedFiles: File[] = [];
const originals = loadWithStubs<typeof import("../src/features/chat/attachment-originals.ts")>(
  new URL("../src/features/chat/attachment-originals.ts", import.meta.url),
  {
    "./api/chat-api": {
      uploadChatAttachmentOriginal: async (file: File) => {
        uploads.push(file.name);
        uploadedFiles.push(file);
        return { sha256: SHA, sizeBytes: file.size };
      },
    },
    "@/lib/audio-utils": {},
    "@/lib/base64-bytes": base64Bytes,
  },
);
const { persistAttachmentOriginals, reuseStagedUpload, withAttachmentOriginal } = originals;
const { sandboxAttachmentPath, sandboxReader, withSandboxAttachmentPaths } =
  loadWithStubs<typeof import("../src/features/chat/sandbox-attachments.ts")>(
    new URL("../src/features/chat/sandbox-attachments.ts", import.meta.url),
    { "./attachment-originals": originals, "./open-document-accept": accept },
  );

const SHA = "ab".repeat(32);

// Same table as test_sandbox_attachment_paths_match_the_frontend in test_sandbox_files_and_storage_roots.py.
const PATHS: [string, string][] = [
  ["data.csv", "data.csv"],
  ["../deck?.pptx", "_deck_.pptx"],
  [" .hidden. ", "hidden"],
  ["季度".repeat(45) + ".xlsx", "季度".repeat(12) + "季.xlsx"],
  ["a".repeat(79) + " ." + "x".repeat(20), "a".repeat(79)],
  ["b".repeat(10) + "." + "x".repeat(100), "b".repeat(10)],
  ["..", "attachment"],
  ["e".repeat(100), "e".repeat(80)],
  ["CON.csv", "_CON.csv"],
  ["nul.tar.gz", "_nul.tar.gz"],
  ["com1", "_com1"],
  ["CONSOLE.txt", "CONSOLE.txt"],
];

test("the sandbox path is the server's, and its basename derives it again", () => {
  for (const [name, base] of PATHS) {
    const path = sandboxAttachmentPath(SHA, name);
    assert.equal(path, `.unsloth_attachments/abababababab/${base}`, name);
    assert.equal(sandboxAttachmentPath(SHA, base), path, name);
  }
});

type Part = { type: string; text: string };
const kept = (name: string, sha256: string) => ({
  name,
  content: [{ type: "text", text: name }] as Part[],
  original: { sha256, sizeBytes: 1 },
});

test("kept files across the history name their sandbox copy once each", () => {
  const [a, b, c] = ["a", "b", "c"].map((x) => x.repeat(64));
  const book = kept("book.csv", a!);
  const deck = kept("deck?.pptx", b!);
  const table = kept("t.parquet", c!);
  const notes = { name: "notes.txt", content: [] as Part[] };
  const messages = [
    { attachments: [notes, book] },
    { attachments: [] },
    { attachments: [deck, book, table] },
  ];
  const { messages: rendered, sandboxAttachments } =
    withSandboxAttachmentPaths(messages);
  assert.deepEqual(sandboxAttachments, [
    { sha256: b, name: "deck_.pptx" },
    { sha256: a, name: "book.csv" },
    { sha256: c, name: "t.parquet" },
  ]);
  assert.equal(rendered[0]!.attachments[0], notes);
  assert.equal(rendered[1], messages[1]);
  const text = (m: number, i: number) =>
    (rendered[m]!.attachments[i] as { content: Part[] }).content[0]!.text;
  assert.equal(
    text(2, 0),
    '[deck?.pptx: its text is below, so answer from it. For calculations, the python tool has the file at path = ".unsloth_attachments/bbbbbbbbbbbb/deck_.pptx"; fitz.open(path)]',
  );
  assert.equal(
    text(2, 2),
    '[t.parquet is saved at .unsloth_attachments/cccccccccccc/t.parquet in the python tool\'s working directory; open it with pandas.read_parquet(path), where path = ".unsloth_attachments/cccccccccccc/t.parquet"]',
  );
  assert.equal(book.content.length, 1);
});

test("an .epub's note follows its content: inlined text, or an older tool-only placeholder", () => {
  const inlined = {
    ...kept("book.epub", "d".repeat(64)),
    content: [{ type: "text", text: "<attachment name=book.epub>\nChapter one\n</attachment>" }],
  };
  const older = {
    ...kept("old.epub", "e".repeat(64)),
    content: [{ type: "text", text: "[old.epub: only the python tool can read this file]" }],
  };
  const { messages } = withSandboxAttachmentPaths([{ attachments: [inlined, older] }]);
  const note = (i: number) =>
    (messages[0]!.attachments[i] as { content: Part[] }).content[0]!.text;
  assert.match(note(0), /^\[book\.epub: its text is below/);
  assert.match(note(1), /^\[old\.epub is saved at /);
});

test("a thread past the request's limit carries its most recent files, not none", () => {
  const one = (i: number) => kept(`f${i}.parquet`, i.toString(16).padStart(64, "0"));
  const all = Array.from({ length: 70 }, (_, i) => ({ attachments: [one(i)] }));
  all.push({ attachments: [one(0)] });
  const { messages, sandboxAttachments } = withSandboxAttachmentPaths(all);
  assert.equal(sandboxAttachments.length, 64);
  assert.deepEqual(
    [sandboxAttachments[0]!.name, sandboxAttachments.at(-1)!.name],
    ["f7.parquet", "f0.parquet"],
  );
  assert.equal(messages[6]!.attachments[0], all[6]!.attachments[0]);
  assert.notEqual(messages[7]!.attachments[0], all[7]!.attachments[0]);
});

test("a document outside the kept types is uploaded only for the python tool", async () => {
  const send = (name: string, python: boolean, temporary = false, extra = {}) => {
    const file = new File(["a,b"], name);
    const pending = { id: "1", type: "document", name, file } as never;
    const complete = { id: "1", type: "document", name, content: [], ...extra } as never;
    return withAttachmentOriginal(pending, complete, temporary, 0, python);
  };
  const original = { sha256: SHA, sizeBytes: 3 };
  assert.deepEqual(await send("data.csv", false), { id: "1", type: "document", name: "data.csv", content: [] });
  assert.deepEqual((await send("data.csv", true) as { original?: unknown }).original, original);
  assert.ok("file" in (await send("a.pdf", false, true)));
  assert.ok("file" in (await send("a.pdf", true, true)));
  await send("t.parquet", true, false, { original });
  assert.deepEqual((await send("train.ipynb", false) as { original?: unknown }).original, original);
  assert.deepEqual(uploads, ["data.csv", "train.ipynb"]);
});

test("a queued text file is uploaded before the python sandbox request", async () => {
  const file = new File(["a,b"], "data.csv", { type: "text/csv" });
  await readTextAttachmentOnce(file);
  const pending = {
    id: "queued",
    type: "document",
    name: file.name,
    contentType: file.type,
    file,
    status: { type: "requires-action", reason: "composer-send" },
  } as never;
  const queued = snapshotQueuedTextPrompt("analyze", [pending])!;
  const prepared = await prepareQueuedPromptFiles(
    queued,
    (source, complete) =>
      withAttachmentOriginal({ file: source }, complete, false, 0, true),
  );
  const { sandboxAttachments } = withSandboxAttachmentPaths([
    { attachments: prepared.attachments },
  ]);
  assert.deepEqual(sandboxAttachments, [
    { sha256: SHA, name: "data.csv" },
  ]);
});

test("only a python turn asks for copies, and every tool-only file has a reader", () => {
  const read = (path: string) =>
    readFileSync(new URL(`../src/features/chat/${path}`, import.meta.url), "utf8");
  assert.match(
    read("runtime-provider.tsx"),
    /withAttachmentOriginal\(\s*attachment,\s*await this\.delegate\.send\(attachment\),\s*incognito,\s*epoch,\s*pythonToolRunsInStudio\(\),\s*pythonImagesRunLocally\(\),\s*\)/,
  );
  assert.match(
    read("runtime-provider.tsx"),
    /function pythonImagesRunLocally[\s\S]*?provider\?\.providerType !== REMOTE_UNSLOTH_PROVIDER_TYPE/,
  );
  const adapter = read("api/chat-adapter.ts");
  assert.match(
    adapter,
    /supportsStudioToolsForThisTurn &&\s*studioLocalCodeTools\.includes\("python"\)\s*\? withSandboxAttachmentPaths\(survivingMessages(?:,[\s\S]*?)?\)[^;]*;\s*(\/\/[^\n]*\n\s*)*(?:const|let) outboundMessages = (?:characterOutbound\(characterRun, )?renderedMessages/,
  );
  assert.equal(adapter.split("{ sandbox_attachments: sandboxAttachments }").length, 3);
  for (const extension of TOOL_ONLY_ATTACHMENT_EXTENSIONS.split(",")) {
    assert.ok(sandboxReader(`Data${extension.toUpperCase()}`), extension);
  }
  assert.equal(sandboxReader("logs.tar.gz"), "tarfile.open(path)");
  assert.equal(sandboxReader("report.odt"), null);
});

test("a malformed stored hash is left out instead of failing the turn", () => {
  const message = { attachments: [{ name: "a.csv", original: { sha256: "NOT-HEX", sizeBytes: 1 } }] };
  assert.deepEqual(withSandboxAttachmentPaths([message]).sandboxAttachments, []);
});

test("saving a temporary chat stores a document it kept for the python tool", async () => {
  const file = new File(["a,b"], "data.csv");
  const [saved] = await persistAttachmentOriginals([{ id: "1", type: "document", name: "data.csv", content: [], file } as never], 0);
  assert.deepEqual((saved as { original?: unknown }).original, { sha256: SHA, sizeBytes: 3 });
  assert.ok(!("file" in (saved as object)));
});

test("a staged upload is sent again once it nears the originals sweep", () => {
  const now = 10 * 60 * 60 * 1000;
  assert.equal(reuseStagedUpload(now - 60_000, now), true);
  assert.equal(reuseStagedUpload(now - 31 * 60_000, now), false);
  assert.equal(reuseStagedUpload(undefined, now), false);
});

test("image sandbox notes suggest viewing crops only when the turn can view images", () => {
  const image = {
    type: "image",
    name: "chart.png",
    content: [{ type: "image", image: "data:image/png;base64,AAAA" }],
    original: { sha256: SHA, sizeBytes: 3 },
  };
  const mcpOnly = { ...image, mcpToolOnly: true };
  const note = (canViewImages: boolean) => {
    const { messages, sandboxAttachments } = withSandboxAttachmentPaths(
      [{ attachments: [image, mcpOnly] }],
      { canViewImages },
    );
    assert.deepEqual(sandboxAttachments, [{ sha256: SHA, name: "chart.png" }]);
    assert.equal(messages[0]!.attachments[1], mcpOnly);
    return (messages[0]!.attachments[0] as unknown as { content: Part[] }).content[0]!.text;
  };
  assert.match(note(true), /PIL\.Image\.open\(path\).*you can crop it and \*view\* the crops\]$/);
  assert.doesNotMatch(note(false), /you can crop it and \*view\* the crops/);
  assert.match(note(false), /PIL\.Image\.open\(path\), where path = "\.unsloth_attachments\/abababababab\/chart\.png"\]$/);
  const adapter = readFileSync(
    new URL("../src/features/chat/api/chat-adapter.ts", import.meta.url),
    "utf8",
  );
  assert.match(
    adapter,
    /canViewImages:\s*targetReadsImages &&\s*!dropEarlierImages &&\s*studioLocalCodeTools\.includes\("view_image"\),\s*includeImages:\s*externalProvider\?\.providerType !== REMOTE_UNSLOTH_PROVIDER_TYPE/,
  );

  const doc = {
    type: "document",
    name: "data.csv",
    content: [{ type: "text", text: "a,b" }],
    original: { sha256: "c".repeat(64), sizeBytes: 3 },
  };
  const remoteTurn = withSandboxAttachmentPaths([{ attachments: [image, doc] }], {
    canViewImages: true,
    includeImages: false,
  });
  assert.deepEqual(remoteTurn.sandboxAttachments, [{ sha256: "c".repeat(64), name: "data.csv" }]);
  assert.equal(remoteTurn.messages[0]!.attachments[0], image);
});

test("image attachments upload originals only for non-MCP python turns and decode converted bytes", async () => {
  uploadedFiles.length = 0;
  const pngFile = new File(["png"], "chart.png", { type: "image/png" });
  const pngComplete = {
    id: "img-1",
    type: "image",
    name: "chart.png",
    contentType: "image/png",
    content: [{ type: "image", image: "data:image/png;base64,cG5n" }],
  } as never;

  assert.equal(
    "original" in (await withAttachmentOriginal({ file: pngFile }, pngComplete, false, 0, false)),
    false,
  );
  assert.equal(
    "original" in (await withAttachmentOriginal({ file: pngFile }, pngComplete, false, 0, true, false)),
    false,
  );
  assert.equal(
    "original" in
      (await withAttachmentOriginal(
        { file: pngFile, mcpToolOnly: true } as never,
        pngComplete,
        false,
        0,
        true,
      )),
    false,
  );
  assert.equal(
    "original" in
      (await withAttachmentOriginal(
        { file: pngFile },
        { ...(pngComplete as object), mcpToolOnly: true } as never,
        false,
        0,
        true,
      )),
    false,
  );

  const uploaded = (await withAttachmentOriginal(
    { file: pngFile },
    pngComplete,
    false,
    0,
    true,
  )) as { original?: unknown };
  assert.deepEqual(uploaded.original, { sha256: SHA, sizeBytes: 3 });
  assert.equal(uploadedFiles.at(-1), pngFile);

  const heicFile = new File(["raw-heic"], "photo.heic", { type: "image/heic" });
  const convertedComplete = {
    id: "img-2",
    type: "image",
    name: "photo.jpg",
    contentType: "image/jpeg",
    content: [{ type: "image", image: "data:image/jpeg;charset=utf-8;base64,anBn" }],
  } as never;
  const converted = (await withAttachmentOriginal(
    { file: heicFile },
    convertedComplete,
    false,
    0,
    true,
  )) as { original?: unknown };
  assert.deepEqual(converted.original, { sha256: SHA, sizeBytes: 3 });
  const uploadedConverted = uploadedFiles.at(-1)!;
  assert.equal(uploadedConverted.name, "photo.jpg");
  assert.equal(uploadedConverted.type, "image/jpeg");
  assert.equal(await uploadedConverted.text(), "jpg");

  const brokenComplete = {
    id: "img-3",
    type: "image",
    name: "broken.jpg",
    contentType: "image/jpeg",
    content: [{ type: "image", image: "data:image/jpeg;base64,%%%not-base64%%%" }],
  } as never;
  const broken = await withAttachmentOriginal({ file: heicFile }, brokenComplete, false, 0, true);
  assert.equal(broken, brokenComplete);

  const temp = (await withAttachmentOriginal(
    { file: heicFile },
    convertedComplete,
    true,
    0,
    true,
  )) as { file?: File; original?: unknown };
  assert.equal(temp.original, undefined);
  assert.equal(temp.file?.name, "photo.jpg");
  const [persisted, skippedMcp] = await persistAttachmentOriginals(
    [
      temp as never,
      { ...(temp as object), mcpToolOnly: true } as never,
    ],
    0,
  );
  assert.deepEqual((persisted as { original?: unknown }).original, { sha256: SHA, sizeBytes: 3 });
  assert.equal("file" in (persisted as object), false);
  assert.equal("original" in (skippedMcp as object), false);
  assert.equal("file" in (skippedMcp as object), false);
});

test("backup exports image originals served with safe image or octet-stream media types", async () => {
  const blobs: Record<string, { size: number; type: string }> = {
    png: { size: 3, type: "image/png" },
    svg: { size: 6, type: "application/octet-stream" },
    docAsImg: { size: 3, type: "image/png" },
    wrongSize: { size: 9, type: "image/png" },
  };
  const { backupAttachmentOriginals } = loadWithStubs<
    typeof import("../src/features/chat/attachment-originals.ts")
  >(new URL("../src/features/chat/attachment-originals.ts", import.meta.url), {
    "./api/chat-api": {
      fetchChatAttachmentBlob: async (_messageId: string, attachmentId: string) =>
        blobs[attachmentId] ?? null,
    },
    "@/lib/audio-utils": { fileToBase64: async (file: File) => `b64:${file.name}` },
    "@/lib/base64-bytes": base64Bytes,
  });
  const [shaPng, shaSvg, shaDoc, shaWrong] = ["1", "2", "3", "4"].map((c) => c.repeat(64));
  const result = await backupAttachmentOriginals([
    {
      id: "m1",
      attachments: [
        { id: "png", type: "image", name: "a.png", original: { sha256: shaPng, sizeBytes: 3 } },
        { id: "svg", type: "image", name: "b.svg", original: { sha256: shaSvg, sizeBytes: 6 } },
        { id: "docAsImg", type: "document", name: "c.pdf", original: { sha256: shaDoc, sizeBytes: 3 } },
        { id: "wrongSize", type: "image", name: "d.png", original: { sha256: shaWrong, sizeBytes: 3 } },
      ],
    },
  ]);
  assert.deepEqual(result, {
    [shaPng!]: "b64:a.png",
    [shaSvg!]: "b64:b.svg",
  });
});
