// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";
import { nameFailures } from "../src/lib/name-failures.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

test("moving folders with their contents keeps the files under their original parents", async () => {
  const page = readSrc("features/library/library-page.tsx");
  const handler = page.slice(page.indexOf("const failureOf ="), page.indexOf("const actions: LibraryActions"));
  const folders = [
    { id: "invoices", parentId: null },
    { id: "travel", parentId: null },
    { id: "train", parentId: "travel" },
    { id: "notes", parentId: null },
    { id: "paid", parentId: "invoices" },
  ];
  const updates: string[] = [];
  const move = vm.runInNewContext(
    ts.transpile(handler + "\nmoveAll;", { target: ts.ScriptTarget.ES2022 }),
    {
      folderById: new Map(folders.map((folder) => [folder.id, folder])),
      patchFolder: (id: string, patch: { parentId: string }) => updates.push(id + ":" + patch.parentId),
      patchItem: (id: string, patch: { folderId: string }) => updates.push(id + ":" + patch.folderId),
      getAuthSessionEpoch: () => 0,
      t: String,
      toast: { success() {} },
    },
  );
  const file = (id: string, folderId: string | null) => ({ kind: "item", item: { id, folderId } });
  const ticket = file("ticket", "train");
  await move([
    ticket, file("bill", "paid"), file("loose", null), file("memo", "notes"),
    ...folders.slice(0, 3).map((folder) => ({ kind: "folder", folder })),
    file("hotel", "travel"),
  ], "archive");
  assert.deepEqual(updates, ["loose:archive", "memo:archive", "invoices:archive", "travel:archive"]);

  updates.length = 0;
  await move([ticket], null);
  assert.deepEqual(updates, ["ticket:null"]);
});

test("a move that fails for some files names them, but not to the next account", async () => {
  const page = readSrc("features/library/library-page.tsx");
  const handler = page.slice(page.indexOf("const failureOf ="), page.indexOf("const actions: LibraryActions"));
  let epoch = 0;
  const said: string[] = [];
  const move = vm.runInNewContext(ts.transpile(handler + "\nmoveAll;", { target: ts.ScriptTarget.ES2022 }), {
    folderById: new Map(),
    getAuthSessionEpoch: () => epoch,
    nameFailures,
    shownName: ({ name }: { name: string }) => name,
    patchItem: async (id: string) => {
      if (id !== "fine") throw new Error("In use.");
    },
    fail: () => (reason: unknown) => said.push(reason instanceof Error ? reason.message : String(reason)),
    t: String,
    toast: { success: () => said.push("moved") },
  });
  const file = (id: string) => ({ kind: "item", item: { id, name: `${id}.txt`, folderId: null } });
  await move([file("fine"), file("a"), file("b")], null);
  await move([file("a")], null);
  const left = move([file("fine"), file("a")], null);
  epoch += 1;
  await left;
  assert.deepEqual(said, ["a.txt, b.txt: In use.", "In use.", "In use."]);
});
