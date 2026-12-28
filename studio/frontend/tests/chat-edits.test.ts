// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { type FoundEdit, chatEdits, editsByFile, editsOfTurn, foldContext, foundEdits, lineDiff, retriedTurns, sameChanges, stillChanged, unifiedDiff, withNetChanges } from "../src/features/chat/lib/chat-edits.ts";
import { stableList } from "../src/features/chat/lib/stable-list.ts";

const res = (text: string, extra = {}) => ({ text, sessionId: "project-p1", images: [], ...extra });
const edit = (path: string, old_string: string, new_string: string, extra = {}) => ({ path, edits: [{ old_string, new_string, ...extra }] });
let calls = 0;
const call = (args: { path: string }, result: unknown = res(`Edited ./${args.path} (1 replacement)`), extra = {}) => ({
  type: "tool-call", toolCallId: `c${++calls}`, toolName: "edit_file", args, result, ...extra,
});
const editsIn = (...turns: unknown[][]) =>
  chatEdits(turns.flatMap((content, index) => [{ id: `u${index + 1}`, role: "user", content: [] }, { id: `m${index + 1}`, role: "assistant", content }]), "project-p1");

test("each changed file is one entry, the latest changed first, and a reply shows its own counts", () => {
  const files = editsIn([call(edit("src/app.py", "", "a\nb\n")), call(edit("README.md", "old", "new"))], [call(edit("src/app.py", "b", "B\nC"))]);
  const brief = (list: typeof files) => list.map((file) => [file.dir, file.name, file.created, file.added, file.removed]);
  assert.deepEqual(brief(files), [["src", "app.py", true, 4, 1], ["", "README.md", false, 1, 1]]);
  assert.deepEqual(brief(editsOfTurn(files, "u2")), [["src", "app.py", false, 2, 1]]);
});

test("a change made in an earlier folder of the project stays, as another file than one of that name here", () => {
  const change = (path: string, folder?: number) => call(edit(path, "a", "b"), res(`Edited ./${path} (1 replacement)`, folder === undefined ? {} : { folder }));
  const found = foundEdits([{ id: "m1", content: [change("a.md"), change("a.md", 1), change("a.md", 1), change("b.md", 2)] }]);
  const inFolder = (now: number) => editsByFile(found, "project-p1", now).map((file) => [file.path, file.edits.length, file.madeIn]);
  assert.deepEqual(inFolder(1), [["b.md", 1, 2], ["a.md", 2, undefined], ["a.md", 1, 0]]);
  assert.deepEqual(inFolder(0), [["b.md", 1, 2], ["a.md", 2, 1], ["a.md", 1, undefined]]);
  const unmarked = editsByFile(found, "project-p1", 1, 1).map((file) => [file.path, file.edits.length, file.madeIn]);
  assert.deepEqual(unmarked, [["b.md", 1, 2], ["a.md", 3, undefined]]);
});

test("only edits that succeeded in this folder count", () => {
  const change = (path: string) => edit(path, "a", "b");
  const files = editsIn([
    call(change("a.py"), "Error: 'a.py' does not exist."),
    { ...call(change("c.py")), result: undefined },
    call(change("d.py"), undefined, { isError: true }),
    call(change("old.py"), res("Edited ./old.py (1 replacement)", { sessionId: "thread-1" })),
    call(edit("/tmp/away.py", "", "a"), res("Created away.py (1 lines)")),
    call({ path: "../up.txt" }, "ok", { toolName: "write_file" }),
    call(edit("denied.md", "", "a"), "The user declined to run this tool call.", { provenance: { approval_outcome: "denied" } }),
    call(change("expired.md"), "This tool call was not run: nobody answered the approval request in time.", { provenance: { approval_outcome: "expired" } }),
    call(edit("/mnt/data/plot.py", "", "a"), res("Created plot.py (1 lines)", { files: [{ name: "out/plot.py" }] })),
    call(change("legacy.py"), "Edited ./legacy.py (1 replacement)"),
  ]);
  assert.deepEqual(files.map((file) => file.path), ["legacy.py", "out/plot.py"]);
});

test("an edit whose receipt has only the file's name is listed by the path the call named", () => {
  const deep = (path: string, name = "page.tsx", old = "a") => call(edit(path, old, "b"), res(`${old ? "Edited" : "Created"} ${name} (1 ${old ? "replacement" : "lines"})`));
  const page = "app/dashboard/invoices/[id]/edit/page.tsx";
  const files = editsIn(
    [deep(page), deep("app/dashboard/customers/[id]/edit/page.tsx"), call(edit("app/page.tsx", "a", "b"))],
    [deep(page), deep("a/b/c/d/new.tsx", "new.tsx", ""), deep("a/b/c/d/new.tsx", "new.tsx"), deep(".\\src\\main\\java\\shop\\App.java", "App.java")],
    [
      deep("/etc/page.tsx"),
      deep("C:\\work\\page.tsx"),
      deep("../up/a/b/c/page.tsx"),
      deep("a/b/c/d/link.tsx"),
      deep("shared/page.tsx"),
      { ...deep("a/b/c/d/page.tsx"), result: res("Error: 'page.tsx' does not exist.") },
      { ...deep("a/b/c/d/page.tsx"), result: "The user declined to run this tool call.", provenance: { approval_outcome: "denied" } },
      call(edit("a/b/c/d/page.tsx", "a", "b"), res("Edited page.tsx (1 replacement)", { sessionId: "thread-1" })),
    ],
  );
  assert.deepEqual(files.map((file) => [file.path, file.created, file.edits.length]), [
    ["src/main/java/shop/App.java", false, 1],
    ["a/b/c/d/new.tsx", true, 2],
    [page, false, 2],
    ["app/page.tsx", false, 1],
    ["app/dashboard/customers/[id]/edit/page.tsx", false, 1],
  ]);
});

test("a call that creates a file shows none of its other edits", () => {
  const args = { path: "new.py", edits: [...edit("", "", "a\nb").edits, ...edit("", "b", "c\nd").edits] };
  const [file] = editsIn([call(args, res("Created new.py (2 lines)\nThe other 1 edit(s) of this call were not made."))]);
  assert.deepEqual([file?.created, file?.added, file?.removed, file?.edits[0]?.hunks.length], [true, 2, 0, 1]);
});

test("diffs ignore Windows line endings and fold long unchanged runs", () => {
  const [windows] = editsIn([call(edit("a.py", "one\r\ntwo\r\n", "one\nTWO\n"))]);
  assert.deepEqual([windows?.added, windows?.removed], [1, 1]);
  const before = Array.from({ length: 20 }, (_, index) => `line ${index}`);
  const hunks = foldContext(lineDiff(before, before.map((line, index) => ([2, 17].includes(index) ? "changed" : line))));
  assert.deepEqual(hunks.map((hunk) => hunk.map((line) => line.kind).join("")), ["  -+   ", "   -+  "]);
});

test("an edit carries the line numbers its receipt reports, and none it cannot place", () => {
  const numbered = res("Edited ./app.py (1 replacement)\n@@ -5,4 +5,5 @@\n def total(df):\n     x = 1\n+    df = df.dropna()\n     return df\n ");
  const [old, next] = ["    return df", "    df = df.dropna()\n    return df"];
  for (const [args, expected, result = numbered] of [
    [edit("app.py", `    x = 1\n${old}`, `    x = 1\n${next}`), ["@@ -6 +6 @@ edit 1"]],
    [{ path: "app.py", edits: [...edit("", old, next).edits, ...edit("", "a", "b").edits] }, ["@@ -7 +7 @@ edit 1", "@@ edit 1 @@"]],
    [edit("app.py", old, next, { replace_all: true }), ["@@ edit 1, every match @@"]],
    [edit("new.py", "", "a\nb"), ["@@ -1 +1 @@ edit 1"], res("Created new.py (2 lines)")],
  ] as [{ path: string }, string[], unknown?][]) {
    const [file] = editsIn([call(args, result)]);
    assert.deepEqual(file && unifiedDiff(file).split("\n").filter((line) => line.startsWith("@@")), expected);
  }
});

test("a streamed token diffs no finished edit again, and a new one is found", () => {
  const stable = stableList<FoundEdit>();
  const read = (content: unknown[], id = "a") => {
    const live = { id, content };
    return stable(foundEdits([live], live));
  };
  const one = call(edit("a.ts", "x", "y"));
  const first = read([one, { type: "text", text: "H" }]);
  assert.equal(read([one, { type: "text", text: "Hi" }]), first);
  const both = read([one, call(edit("b.ts", "x", "y"))]);
  assert.equal(both[0], first[0]);
  assert.deepEqual(editsByFile(both, "project-p1").map((file) => file.path), ["b.ts", "a.ts"]);
  assert.equal(read([one], "saved")[0]?.edit.messageId, "saved");
});

test("a net change replaces a file's list of edits, and a file back at its start is not shown", () => {
  const files = editsIn([call(edit("back.py", "a", "b")), call(edit("twice.py", "a", "b")), call(edit("old.py", "a", "b"))], [call(edit("back.py", "b", "a")), call(edit("twice.py", "b", "c"))]);
  const diff = "@@ -1,1 +1,1 @@\n-a\n+c\n";
  const net = withNetChanges(files, [
    { path: "back.py", status: "unchanged", added: 0, removed: 0, diff: "", truncated: false },
    { path: "twice.py", status: "modified", added: 1, removed: 1, diff, truncated: false },
  ]);
  assert.deepEqual(net.map((file) => [file.path, file.added, file.removed]), [["twice.py", 1, 1], ["back.py", 0, 0], ["old.py", 1, 1]]);
  assert.deepEqual(stillChanged(net).map((file) => file.path), ["twice.py", "old.py"]);
  assert.equal(net[0] && unifiedDiff(net[0]), diff);
  assert.equal(net[2], files[2]);
});

test("each edit names the prompt it answered", () => {
  const messages = [
    { id: "u1", role: "user", content: [] },
    { id: "a1", role: "assistant", content: [call(edit("a.py", "a", "b"))] },
    { id: "u2", role: "user", content: [] },
    { id: "a2", role: "assistant", content: [call(edit("a.py", "b", "c")), call(edit("a.py", "c", "d"))] },
  ];
  assert.deepEqual(foundEdits(messages).map(({ edit }) => edit.turnId), ["u1", "u2", "u2"]);
});

test("the latest reply lists what it edited, and what a command of it changed", () => {
  const files = editsIn([call(edit("back.py", "a", "b")), call(edit("other.py", "a", "b"))], [call(edit("new.py", "a", "b"))]);
  const undone = { path: "back.py", status: "modified" as const, added: 1, removed: 1, diff: "@@ -1,1 +1,1 @@\n-b\n+a\n", truncated: false };
  const latest = withNetChanges(editsOfTurn(files, "u2", [undone]), [undone]);
  assert.deepEqual(latest.map((file) => [file.path, file.edits.length, file.added, file.removed]), [["new.py", 1, 1, 1], ["back.py", 0, 1, 1]]);
  assert.equal(latest[1] && unifiedDiff(latest[1]), undone.diff);
  const unclear = { ...undone, added: 0, removed: 0, diff: null };
  const [file] = stillChanged(withNetChanges(editsOfTurn(files.slice(1), "u2", [unclear]), [unclear]));
  assert.deepEqual([file?.path, file?.net?.diff, file?.added], ["back.py", null, 0], "a change with no lines to show is still listed");
});

test("a prompt is retried when it has two replies, not when a reply goes on in another message", () => {
  const at = (role: string, parentId: string | null) => ({ parentId, message: { role } });
  const versions = [at("user", null), at("assistant", "u1"), at("assistant", "u1"), at("user", "a2"), at("assistant", "u2"), at("assistant", "a3"), at("user", "a4"), at("user", "a4")];
  assert.deepEqual(retriedTurns(versions), ["u1"]);
});

test("the latest reply is offered whenever it comes to something else than the whole chat", () => {
  const files = editsIn([call(edit("a.py", "b", "a"))]);
  const whole = { path: "a.py", status: "modified" as const, added: 1, removed: 1, diff: "-b\n+a", truncated: false };
  const all = (change: object) => withNetChanges(files, [{ ...whole, ...change }]);
  assert.equal(sameChanges(files, files), true);
  assert.equal(sameChanges(all({}), all({})), true);
  // A command of an earlier reply changed what this one edited back.
  assert.equal(sameChanges(all({ status: "unchanged", diff: "" }), all({})), false);
  assert.equal(sameChanges(all({ status: "unchanged", diff: "" }), all({ diff: null })), false);
});
