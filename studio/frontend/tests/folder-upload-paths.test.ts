// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as FolderGroups from "../src/features/rag/components/linked-folder-groups.ts";
import * as ragTypes from "../src/features/rag/types/rag.ts";
import { filesFromDrop, folderFilePath } from "../src/lib/dropped-folders.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { groupByLinkedFolder, groupForCards, uploadedFolderName } = loadWithStubs<typeof FolderGroups>(
  new URL("../src/features/rag/components/linked-folder-groups.ts", import.meta.url),
  { react: {}, "../api/rag-api": {}, "../types/rag": ragTypes },
);

type Tree = { [name: string]: Tree | string };

function entry(name: string, node: Tree | string, parent = ""): FileSystemEntry {
  const fullPath = `${parent}/${name}`;
  if (typeof node === "string") {
    return {
      name,
      fullPath,
      isFile: true,
      file: (done: (file: File) => void) => done(new File([node], name)),
    } as unknown as FileSystemEntry;
  }
  const batches = [Object.entries(node).map(([key, child]) => entry(key, child, fullPath)), []];
  return {
    name,
    fullPath,
    isDirectory: true,
    createReader: () => ({
      readEntries: (done: (batch: FileSystemEntry[]) => void) => done(batches.shift() ?? []),
    }),
  } as unknown as FileSystemEntry;
}

test("a dropped folder keeps each file's path, a loose file has none", async () => {
  const roots = [
    entry("Book", { one: { "notes.md": "1" }, two: { "notes.md": "2" } }),
    entry("loose.md", "3"),
  ];
  const { files } = await filesFromDrop({
    items: roots.map((root) => ({ kind: "file", webkitGetAsEntry: () => root })),
    files: [],
  } as unknown as DataTransfer);
  assert.deepEqual(files.map(folderFilePath).sort(), [
    "Book/one/notes.md",
    "Book/two/notes.md",
    null,
  ]);
});

test("an uploaded folder groups as one item beside linked folders and loose files", () => {
  const doc = (filename: string, linkedFolderId?: string) =>
    ({ id: filename, filename, status: "completed", managed: false, linkedFolderId }) as ragTypes.RagDocument;
  const { loose, folders } = groupByLinkedFolder([
    doc("Book/one/notes.md"),
    doc("loose.md"),
    doc("sub/linked.md", "f1"),
    doc("Book/two/notes.md"),
  ]);
  assert.deepEqual(loose.map((d) => d.filename), ["loose.md"]);
  assert.deepEqual(
    folders.map(([id, docs]) => [uploadedFolderName(id) ?? id, docs.length]),
    [["Book", 2], ["f1", 1]],
  );
});

test("a chat keeps a card for a file in a folder that needs a retry", () => {
  const doc = (filename: string, extra: object = {}) =>
    ({ id: filename, filename, status: "completed", managed: false, ...extra }) as ragTypes.RagDocument;
  const { loose, folders } = groupForCards([
    doc("Book/ok.md"),
    doc("Book/bad.pdf", { status: "failed" }),
    doc("Book/scan.pdf", { unreadPages: [1] }),
  ]);
  assert.deepEqual(loose.map((d) => d.filename), ["Book/bad.pdf", "Book/scan.pdf"]);
  assert.equal(folders[0]?.[1].length, 1);
});
