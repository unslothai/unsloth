// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  chatEdits as editsIn,
  editsOfMessage,
  foldContext,
  lineDiff,
  unifiedDiff,
} from "../src/features/chat/lib/chat-edits.ts";
import { readSrc } from "./helpers/kit.ts";

const chatEdits = (session: string, messages: Parameters<typeof editsIn>[0]) =>
  editsIn(messages, session);

const FOLDER = "project-p1";
const res = (text: string, sessionId = FOLDER) => ({
  text,
  sessionId,
  images: [],
});
const receipt = (args: unknown) =>
  res(
    `Edited ./${String((args as { path?: string }).path).replace(/^\.\//, "")} (1 replacement)`,
  );
const call = (
  id: string,
  toolName: string,
  args: unknown,
  result: unknown = receipt(args),
) => ({
  type: "tool-call",
  toolCallId: id,
  toolName,
  args,
  result,
});
const edit = (
  path: string,
  oldString: string,
  newString: string,
  extra = {},
) => ({
  path,
  edits: [{ old_string: oldString, new_string: newString, ...extra }],
});

test("each changed file is one entry with its edits in order, the latest changed file first", () => {
  const files = chatEdits(FOLDER, [
    {
      id: "m1",
      content: [
        call("c1", "edit_file", edit("./src/app.py", "", "a\nb\n")),
        call("c2", "edit_file", edit("README.md", "old", "new")),
      ],
    },
    {
      id: "m2",
      content: [call("c3", "edit_file", edit("src/app.py", "b", "B\nC"))],
    },
  ]);
  assert.deepEqual(
    files.map((file) => [
      file.path,
      file.name,
      file.dir,
      file.created,
      file.added,
      file.removed,
      file.edits.length,
    ]),
    [
      ["src/app.py", "app.py", "src", true, 4, 1, 2],
      ["README.md", "README.md", "", false, 1, 1, 1],
    ],
  );
  assert.deepEqual(
    files[0]?.edits.map((one) => one.id),
    ["m1:c1", "m2:c3"],
  );
});

test("a refused or unfinished edit changed nothing and is left out", () => {
  const files = chatEdits(FOLDER, [
    {
      id: "m1",
      content: [
        call(
          "c1",
          "edit_file",
          edit("a.py", "x", "y"),
          "Error: 'a.py' does not exist.",
        ),
        call(
          "c2",
          "edit_file",
          edit("b.py", "x", "y"),
          res("Blocked: outside the folder", "s"),
        ),
        {
          ...call("c3", "edit_file", edit("c.py", "x", "y")),
          result: undefined,
        },
        { ...call("c4", "edit_file", edit("d.py", "x", "y")), isError: true },
        call("c5", "python", { code: "open('e.py','w')" }, "ok"),
      ],
    },
  ]);
  assert.deepEqual(files, []);
});

test("only edits that ran in this folder count: not the chat's own sandbox, not a path outside it", () => {
  const files = chatEdits(FOLDER, [
    {
      id: "m1",
      content: [
        call(
          "c1",
          "edit_file",
          edit("old.py", "a", "b"),
          res("Edited ./old.py (1 replacement)", "thread-1"),
        ),
        call(
          "c2",
          "edit_file",
          edit("/etc/hosts", "a", "b"),
          res("Edited /etc/hosts (1 replacement)"),
        ),
        call("c3", "write_file", { path: "../up.txt", content: "x" }, "ok"),
        // The receipt's resolved path wins over the argument's /mnt/data prefix.
        call(
          "c4",
          "edit_file",
          edit("/mnt/data/plot.py", "", "x"),
          res("Created ./plot.py (1 lines)"),
        ),
        // Legacy string results name no sandbox.
        call(
          "c5",
          "edit_file",
          edit("legacy.py", "a", "b"),
          "Edited ./legacy.py (1 replacement)",
        ),
      ],
    },
  ]);
  assert.deepEqual(
    files.map((file) => file.path),
    ["legacy.py", "plot.py"],
  );
});

test("write_file is a whole new file; diffs count lines and fold long unchanged runs to three lines of context", () => {
  const [file] = chatEdits(FOLDER, [
    {
      id: "m1",
      content: [
        call("c1", "write_file", { path: "notes.md", content: "one\ntwo\n" }),
      ],
    },
  ]);
  assert.deepEqual([file?.created, file?.added, file?.removed], [true, 2, 0]);
  assert.deepEqual(
    lineDiff(["a", "b", "c"], ["a", "B", "c", "d"]).map(
      (line) => `${line.kind}${line.text}`,
    ),
    [" a", "-b", "+B", " c", "+d"],
  );
  const before = Array.from({ length: 20 }, (_, index) => `line ${index}`);
  const after = [...before];
  after[2] = "changed 2";
  after[17] = "changed 17";
  const hunks = foldContext(lineDiff(before, after));
  assert.equal(hunks.length, 2);
  assert.deepEqual(hunks[0]?.map((line) => line.kind).join(""), "  -+   ");
  assert.equal(hunks[1]?.at(-1)?.text, "line 19");
});

test("a file's edits read as one unified diff for its tab's Changes view", () => {
  const [file] = chatEdits(FOLDER, [
    {
      id: "m1",
      content: [
        call("c1", "edit_file", edit("app.py", "a = 1", "a = 2")),
        call(
          "c2",
          "edit_file",
          edit("app.py", "print(x)", "print(y)", { replace_all: true }),
        ),
      ],
    },
  ]);
  assert.equal(
    file && unifiedDiff(file),
    [
      "--- a/app.py",
      "+++ b/app.py",
      "@@ edit 1 @@",
      "-a = 1",
      "+a = 2",
      "@@ edit 2, every match @@",
      "-print(x)",
      "+print(y)",
    ].join("\n"),
  );
});

test("Edits is a project chat's view, and Files opens project files in a tab beside the chat's own", () => {
  const bridge = readSrc("features/chat/components/edits.tsx");
  assert.match(bridge, /if \(!projectId\) return "\[\]";/);
  const files = readSrc("features/chat/components/chat-files-menu.tsx");
  assert.match(files, /if \(!projectId\) return <ChatFilesList \/>;/);
  assert.match(
    files,
    /\? openEditedFile\(projectId, edited, "preview"\)\s*: openProjectFile\(projectId, path\);/,
  );
  assert.match(files, /sandbox: \{ sessionId, name: path \},/);
  const surfaces = readSrc("features/chat/workspace-surfaces.tsx");
  assert.match(
    surfaces,
    /useTarget: \(given\) => \(useSurfaceHost\(given\)\.useHasEdits\(\) \? EDITS : null\),/,
  );
});

// _edit_file_receipt's output for an insertion above line 7 (studio/backend/core/inference/tools.py).
const numbered = res(
  [
    "Edited ./app.py (1 replacement)",
    "@@ -5,4 +5,5 @@",
    " def total(df):",
    "     x = 1",
    "+    df = df.dropna()",
    "     return df",
    " ",
  ].join("\n"),
);

test("an edit carries the line numbers its receipt reports, and none it cannot place", () => {
  const header = (args: unknown, result: unknown) => {
    const [file] = chatEdits(FOLDER, [
      { id: "m1", content: [call("c1", "edit_file", args, result)] },
    ]);
    return file && unifiedDiff(file).split("\n").filter((line) => line.startsWith("@@"));
  };
  const change = edit("app.py", "    return df", "    df = df.dropna()\n    return df");
  assert.deepEqual(header(change, numbered), ["@@ -7 +7 @@ edit 1"]);
  // The call's own unchanged first line sits one line above the change.
  assert.deepEqual(
    header(edit("app.py", "    x = 1\n    return df", "    x = 1\n    df = df.dropna()\n    return df"), numbered),
    ["@@ -6 +6 @@ edit 1"],
  );
  const two = { path: "app.py", edits: [...change.edits, { old_string: "a", new_string: "b" }] };
  assert.deepEqual(header(two, numbered), ["@@ -7 +7 @@ edit 1", "@@ edit 1 @@"]);
  // A receipt about some other line, or every match, places nothing.
  assert.deepEqual(header(edit("app.py", "zzz", "yyy"), numbered), ["@@ edit 1 @@"]);
  assert.deepEqual(
    header(edit("app.py", "    return df", "    df = df.dropna()\n    return df", { replace_all: true }), numbered),
    ["@@ edit 1, every match @@"],
  );
  assert.deepEqual(header(edit("new.py", "", "a\nb"), res("Created ./new.py (2 lines)")), ["@@ -1 +1 @@ edit 1"]);
});

test("a Windows file's line endings are not changes", () => {
  const [file] = chatEdits(FOLDER, [
    { id: "m1", content: [call("c1", "edit_file", edit("a.py", "one\r\ntwo\r\n", "one\nTWO\n"))] },
  ]);
  assert.deepEqual([file?.added, file?.removed], [1, 1]);
});

test("the latest reply's edits show with their own counts", () => {
  const files = chatEdits(FOLDER, [
    { id: "m1", content: [call("c1", "edit_file", edit("a.py", "", "1\n2\n")), call("c2", "edit_file", edit("b.py", "x", "y"))] },
    { id: "m2", content: [call("c3", "edit_file", edit("a.py", "2", "3\n4"))] },
  ]);
  assert.deepEqual(
    editsOfMessage(files, "m2").map((file) => [file.path, file.created, file.added, file.removed]),
    [["a.py", false, 2, 1]],
  );
  assert.deepEqual(editsOfMessage(files, "gone"), []);
});
