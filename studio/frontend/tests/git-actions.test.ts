// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { GitState } from "../src/features/chat/api/project-git-api.ts";
import { commitBlock, commitChoice, draftedMessage, gitErrorText, pullRequestUrl, syncStep } from "../src/features/chat/lib/git-actions.ts";

const PUSHED = { branch: "topic", head: "a", remote: "origin", remoteUrl: "github.com/o/r", published: true, upstream: "origin/topic", canUpdate: true };
type Over = Partial<GitState>;
const state = (over: Over) => ({ ...PUSHED, ...over }) as GitState;
// biome-ignore lint/suspicious/noExplicitAny: only the key matters here
const t = ((key: string, values: object = {}) => [key.replace("chatExtras.git.", ""), ...Object.values(values)].join("|")) as any;
const each = (run: (git: GitState) => unknown, cases: [Over, unknown][]) => {
  for (const [over, expected] of cases) assert.equal(run(state(over)), expected, JSON.stringify(over));
};

test("the branch offers the one step its remote needs", () =>
  each(syncStep, [
    [{}, null],
    [{ ahead: 2 }, "push"],
    [{ behind: 1 }, "pull"],
    [{ ahead: 1, behind: 1, incoming: 1 }, "update"],
    [{ ahead: 1, behind: 1, incoming: 1, canUpdate: false }, "diverged"],
    [{ ahead: 1, behind: 1, incoming: 1, rewritten: true }, "rewritten"],
    [{ published: false, upstream: null, ahead: 1 }, "publish"],
    [{ published: false, upstream: "origin/main", ahead: 1, behind: 3 }, "publish"],
    [{ remote: null, ahead: 1 }, null],
    [{ operation: "merge", ahead: 1 }, null],
  ]));

test("a pushed branch links to GitHub's new pull request page, and nothing else does", () =>
  each(pullRequestUrl, [
    [{ remoteUrl: "ssh.github.com:443/o/r.x" }, "https://github.com/o/r.x/pull/new/topic"],
    [{ branch: "fix/a#1" }, "https://github.com/o/r/pull/new/fix/a%231"],
    [{ remoteUrl: "evil.test/github.com/o/r" }, null],
    [{ remoteUrl: "github.com/o/r, evil.test/o/r" }, null],
    [{ published: false }, null],
    [{ mainBranch: true }, null],
    [{ ahead: 1 }, null],
  ]));

test("a commit says what it waits for", () => {
  each((git) => commitBlock(git, false, t), [
    [{}, null],
    [{ operation: "merge", conflicts: 1 }, "unfinished|merge"],
    [{ conflicts: 1 }, "errors.conflicts"],
    [{ branch: null }, "errors.detached"],
  ]);
  assert.equal(commitBlock(state({}), true, t), "waitForReply");
});

test("a commit past the end of the list leaves out what nobody ticked", () => {
  const files = [{ path: "a" }, { path: "b", oldPath: "old" }, { path: ".env" }];
  const git = state({ changed: 600, hidden: 1, large: ["z.bin"], secret: [".env"], leftOut: 2 });
  for (const [ticked, truncated, expected] of [
    [{}, false, [2, ["a", "b", "old"], 2]],
    [{}, true, [598, null, 2]],
    [{ ".env": true }, true, [3, ["a", "b", "old", ".env"], 1]],
    [{ a: false }, true, [1, ["b", "old"], 2]],
  ] as [Record<string, boolean>, boolean, unknown][]) {
    const { count, paths, privateCount } = commitChoice(git, files, ticked, truncated);
    assert.deepEqual([count, paths, privateCount], expected);
  }
});

test("a refusal is explained, and an unknown one keeps Git's own words", () => {
  assert.deepEqual(gitErrorText({ code: "overwrite", message: "x", paths: ["a", "b", "c", "d"] }, t), {
    title: "errors.overwrite|x",
    description: "a, b, c…",
  });
  assert.deepEqual(gitErrorText({ code: "remote_rules", message: "GH013" }, t), {
    title: "errors.remoteRules|GH013",
    description: "GH013",
  });
  assert.deepEqual(gitErrorText({ code: "exists", message: "fatal" }, t), { title: "errors.failed", description: "fatal" });
});

test("a drafted message loses the model's wrapping and keeps its body", () => {
  for (const [reply, message] of [
    ["```\nAdd totals.\n\nWhy: reports need them.\n```", "Add totals\n\nWhy: reports need them."],
    ['**Commit message:** "Add totals"', "Add totals"],
    ["This commit will add totals.", "Add totals"],
    ["  ", ""],
  ])
    assert.equal(draftedMessage(reply), message);
});
