// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { chatEdits, editsOfMessage, foldContext, lineDiff, unifiedDiff } from "../src/features/chat/lib/chat-edits.ts";

const FOLDER = "project-p1";
const res = (text: string, sessionId = FOLDER) => ({ text, sessionId, images: [] });
const edit = (path: string, old_string: string, new_string: string, extra = {}) => ({
  path,
  edits: [{ old_string, new_string, ...extra }],
});
let calls = 0;
const call = (args: { path: string }, result: unknown = res(`Edited ./${args.path.replace(/^\.\//, "")} (1 replacement)`), toolName = "edit_file") => ({
  type: "tool-call",
  toolCallId: `c${++calls}`,
  toolName,
  args,
  result,
});
const editsIn = (...turns: unknown[][]) =>
  chatEdits(turns.map((content, index) => ({ id: `m${index + 1}`, content })) as Parameters<typeof chatEdits>[0], FOLDER);

test("each changed file is one entry, the latest changed first, and a reply shows its own counts", () => {
  const files = editsIn(
    [call(edit("./src/app.py", "", "a\nb\n")), call(edit("README.md", "old", "new"))],
    [call(edit("src/app.py", "b", "B\nC"))],
  );
  assert.deepEqual(
    files.map((file) => [file.path, file.name, file.dir, file.created, file.added, file.removed, file.edits.length]),
    [
      ["src/app.py", "app.py", "src", true, 4, 1, 2],
      ["README.md", "README.md", "", false, 1, 1, 1],
    ],
  );
  assert.deepEqual(
    editsOfMessage(files, "m2").map((file) => [file.path, file.created, file.added, file.removed]),
    [["src/app.py", false, 2, 1]],
  );
  assert.deepEqual(editsOfMessage(files, "gone"), []);
});

test("only edits that succeeded in this folder count", () => {
  const change = (path: string) => edit(path, "a", "b");
  const files = editsIn([
    call(change("a.py"), "Error: 'a.py' does not exist."),
    call(change("b.py"), res("Blocked: outside the folder", "s")),
    { ...call(change("c.py")), result: undefined },
    { ...call(change("d.py")), isError: true },
    call(change("old.py"), res("Edited ./old.py (1 replacement)", "thread-1")),
    call(change("/etc/hosts"), res("Edited /etc/hosts (1 replacement)")),
    call({ path: "../up.txt" }, "ok", "write_file"),
    // The receipt's path wins over the argument's /mnt/data prefix.
    call(change("/mnt/data/plot.py"), res("Created ./plot.py (1 lines)")),
    // Legacy string results name no sandbox.
    call(change("legacy.py"), "Edited ./legacy.py (1 replacement)"),
  ]);
  assert.deepEqual(files.map((file) => file.path), ["legacy.py", "plot.py"]);
});

test("diffs count lines, ignore Windows line endings and fold long unchanged runs", () => {
  const args = { path: "notes.md", content: "one\ntwo\n" };
  const [written] = editsIn([call(args, undefined, "write_file")]);
  assert.deepEqual([written?.created, written?.added, written?.removed], [true, 2, 0]);
  const [windows] = editsIn([call(edit("a.py", "one\r\ntwo\r\n", "one\nTWO\n"))]);
  assert.deepEqual([windows?.added, windows?.removed], [1, 1]);
  assert.deepEqual(
    lineDiff(["a", "b", "c"], ["a", "B", "c", "d"]).map((line) => `${line.kind}${line.text}`),
    [" a", "-b", "+B", " c", "+d"],
  );
  const before = Array.from({ length: 20 }, (_, index) => `line ${index}`);
  const hunks = foldContext(lineDiff(before, before.map((line, index) => ([2, 17].includes(index) ? "changed" : line))));
  assert.deepEqual(hunks.map((hunk) => hunk.map((line) => line.kind).join("")), ["  -+   ", "   -+  "]);
});

test("a file's edits read as one unified diff", () => {
  const [file] = editsIn([call(edit("app.py", "a = 1", "a = 2")), call(edit("app.py", "print(x)", "print(y)", { replace_all: true }))]);
  assert.equal(
    file && unifiedDiff(file),
    "--- a/app.py\n+++ b/app.py\n@@ edit 1 @@\n-a = 1\n+a = 2\n@@ edit 2, every match @@\n-print(x)\n+print(y)",
  );
});

test("an edit carries the line numbers its receipt reports, and none it cannot place", () => {
  // _edit_file_receipt's output (studio/backend/core/inference/tools.py).
  const numbered = res(
    "Edited ./app.py (1 replacement)\n@@ -5,4 +5,5 @@\n def total(df):\n     x = 1\n+    df = df.dropna()\n     return df\n ",
  );
  const [old, next] = ["    return df", "    df = df.dropna()\n    return df"];
  const change = edit("app.py", old, next);
  for (const [args, expected, result] of [
    [change, ["@@ -7 +7 @@ edit 1"]],
    [edit("app.py", `    x = 1\n${old}`, `    x = 1\n${next}`), ["@@ -6 +6 @@ edit 1"]],
    [{ ...change, edits: [...change.edits, ...edit("", "a", "b").edits] }, ["@@ -7 +7 @@ edit 1", "@@ edit 1 @@"]],
    [edit("app.py", "zzz", "yyy"), ["@@ edit 1 @@"]],
    [edit("app.py", old, next, { replace_all: true }), ["@@ edit 1, every match @@"]],
    [edit("new.py", "", "a\nb"), ["@@ -1 +1 @@ edit 1"], res("Created ./new.py (2 lines)")],
  ] as [{ path: string }, string[], unknown?][]) {
    const [file] = editsIn([call(args, result ?? numbered)]);
    assert.deepEqual(file && unifiedDiff(file).split("\n").filter((line) => line.startsWith("@@")), expected);
  }
});
