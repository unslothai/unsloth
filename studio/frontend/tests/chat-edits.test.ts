// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  chatEdits as editsIn,
  foldContext,
  lineDiff,
  unifiedDiff,
} from "../src/features/chat/lib/chat-edits.ts";
import { readSrc } from "./helpers/kit.ts";

const chatEdits = (session: string, messages: Parameters<typeof editsIn>[0]) =>
  editsIn(messages, session);

const FOLDER = "project-p1";
// The receipt names the path the backend resolved, as it does inside the folder.
const receipt = (args: unknown) => ({
  text: `Edited ./${String((args as { path?: string }).path).replace(/^\.\//, "")} (1 replacement)`,
  sessionId: FOLDER,
  images: [],
});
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
        call("c2", "edit_file", edit("b.py", "x", "y"), {
          text: "Blocked: outside the folder",
          sessionId: "s",
          images: [],
        }),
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
        // Before the chat joined the project, its tools ran in its own sandbox.
        call("c1", "edit_file", edit("old.py", "a", "b"), {
          text: "Edited ./old.py (1 replacement)",
          sessionId: "thread-1",
          images: [],
        }),
        // Full access: an absolute path is written where it says, outside the folder.
        call("c2", "edit_file", edit("/etc/hosts", "a", "b"), {
          text: "Edited /etc/hosts (1 replacement)",
          sessionId: FOLDER,
          images: [],
        }),
        call("c3", "write_file", { path: "../up.txt", content: "x" }, "ok"),
        // The receipt's resolved path wins over the argument's habit prefix.
        call("c4", "edit_file", edit("/mnt/data/plot.py", "", "x"), {
          text: "Created ./plot.py (1 lines)",
          sessionId: FOLDER,
          images: [],
        }),
        // Older results do not name their sandbox.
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

test("write_file is a whole new file; the diff counts lines the way a diff does", () => {
  const [file] = chatEdits(FOLDER, [
    {
      id: "m1",
      content: [
        call("c1", "write_file", { path: "notes.md", content: "one\ntwo\n" }),
      ],
    },
  ]);
  assert.equal(file?.created, true);
  assert.deepEqual([file?.added, file?.removed], [2, 0]);
  assert.deepEqual(
    lineDiff(["a", "b", "c"], ["a", "B", "c", "d"]).map(
      (line) => `${line.kind}${line.text}`,
    ),
    [" a", "-b", "+B", " c", "+d"],
  );
});

test("long unchanged runs fold away, leaving three lines of context around each change", () => {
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
  // A plain chat lists only its own files, as before; a project chat keeps the two lists apart.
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
