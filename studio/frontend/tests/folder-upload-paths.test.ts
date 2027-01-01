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
    entry("Book", { one: { "notes.md": "1" } }),
    entry("loose.md", "3"),
  ];
  const { files } = await filesFromDrop({
    items: roots.map((root) => ({ kind: "file", webkitGetAsEntry: () => root })),
    files: [],
  } as unknown as DataTransfer);
  assert.deepEqual(files.map(folderFilePath), [null, "Book/one/notes.md"]);
});

test("an uploaded folder is one item, but a chat keeps cards for files needing a retry", () => {
  const doc = (filename: string, extra: object = {}) =>
    ({ id: filename, filename, status: "completed", managed: false, ...extra }) as ragTypes.RagDocument;
  const docs = [
    doc("Book/one/notes.md"),
    doc("loose.md"),
    doc("sub/linked.md", { linkedFolderId: "f1" }),
    doc("Book/bad.pdf", { status: "failed" }),
    doc("Book/scan.pdf", { unreadPages: [1] }),
  ];
  const summary = ({ loose, folders }: ReturnType<typeof groupForCards>) => [
    loose.map((d) => d.filename),
    folders.map(([id, files]) => [uploadedFolderName(id) ?? id, files.length]),
  ];
  assert.deepEqual(summary(groupByLinkedFolder(docs)), [["loose.md"], [["Book", 3], ["f1", 1]]]);
  assert.deepEqual(summary(groupForCards(docs)), [
    ["Book/bad.pdf", "Book/scan.pdf", "loose.md"],
    [["Book", 1], ["f1", 1]],
  ]);
});
