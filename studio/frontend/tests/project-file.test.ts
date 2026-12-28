// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { create } from "zustand";
import { sandboxSessionIdFor } from "../src/components/assistant-ui/sandbox-files.ts";
import type * as ProjectFile from "../src/features/chat/api/project-file.ts";
import * as projectFiles from "../src/features/chat/utils/project-files.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("a project file holds Send until it is attached, and skipped and failed attachments cancel the waiting send", async () => {
  const read = { fails: false, folder: undefined as number | undefined };
  const { attachProjectFile, beginComposerFileLoad, capturePaneFileTarget, paneFileTargets, projectFilesOf, useProjectFilesLoading } = loadWithStubs<typeof ProjectFile>(new URL("../src/features/chat/api/project-file.ts", import.meta.url), {
    zustand: { create },
    "./chat-api": { readProjectFile: async (_project: string, _path: string, folder?: number) => {
      read.folder = folder;
      return read.fails ? Promise.reject(new Error("gone")) : new Blob(["x"]);
    } },
    "@/features/library/file-name": { libraryFileType: () => "" },
    "@/components/assistant-ui/sandbox-files": { sandboxSessionIdFor },
    "../hooks/use-chat-projects": { projectFolder: () => ({ folder: 3, sessionId: "project-p@3" }) },
    "../utils/project-files": projectFiles,
  });
  const seen: File[] = [];
  paneFileTargets.set("a", { attach: async (file) => !!seen.push(file) });
  const add = capturePaneFileTarget("a")!;
  paneFileTargets.set("b", { attach: async () => false });
  const file = new File(["example"], "notes.txt");
  assert.equal(await add(file), true);
  paneFileTargets.set("a", { attach: async () => true });
  assert.equal(await add(file), false);
  assert.deepEqual(seen, [file]);
  const of = (chat: string) => projectFilesOf(useProjectFilesLoading.getState(), chat);
  const failed = async (result: boolean | undefined) => {
    await attachProjectFile("a", "p", "a.txt", async (file) => {
      assert.deepEqual([projectFiles.projectPlaceOf(file)?.sessionId, read.folder], ["project-p@3", 3], "read from the folder it is marked with");
      assert.deepEqual([of("a").loading, of("b").loading], [1, 0]);
      return result;
    }).catch(() => undefined);
    assert.equal(of("a").loading, 0);
    return of("a").failed;
  };
  assert.deepEqual([await failed(true), await failed(undefined), await failed(false)], [0, 1, 2]);
  read.fails = true;
  assert.equal(await failed(true), 3);
  const first = beginComposerFileLoad("b");
  const second = beginComposerFileLoad("b");
  first(true);
  assert.deepEqual(of("b"), { loading: 1, failed: 0 });
  second(false);
  assert.deepEqual(of("b"), { loading: 0, failed: 1 });
  assert.deepEqual(of("a"), { loading: 0, failed: 3 });
});

test("an attached file is the picked one only from the same project", () => {
  const at = (sessionId?: string) =>
    projectFiles.withProjectPlace(new File(["x"], "a.txt"), sessionId ? { sessionId, file: "a.txt" } : undefined);
  const held = at("project-p");
  assert.deepEqual(
    [at("project-p"), at("project-q"), at(), undefined].map((file) => projectFiles.isAttachedAs(held, file)),
    [true, false, true, false],
  );
  assert.equal(projectFiles.isAttachedAs(at(), at("project-p")), false);
});
