// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { GitState } from "../src/features/chat/api/project-git-api.ts";
import { commitBlock, draftedMessage, gitErrorText, pullRequestUrl, syncStep } from "../src/features/chat/lib/git-actions.ts";

const state = (over: Partial<GitState>): GitState => ({
  branch: "topic",
  head: "a".repeat(40),
  remote: "origin",
  remoteUrl: "github.com/o/r",
  published: true,
  upstream: "origin/topic",
  ahead: 0,
  behind: 0,
  incoming: 0,
  canUpdate: true,
  mainBranch: false,
  operation: null,
  conflicts: 0,
  changed: 0,
  hidden: 0,
  large: [],
  hooks: false,
  identity: true,
  worktree: false,
  last: null,
  ...over,
});
// biome-ignore lint/suspicious/noExplicitAny: only the key matters here
const t = ((key: string, values: object = {}) => [key.replace("chatExtras.", ""), ...Object.values(values)].join("|")) as any;

test("the branch offers the one step its remote needs", () => {
  for (const [over, step] of [
    [{}, null],
    [{ ahead: 2 }, "push"],
    [{ behind: 1 }, "pull"],
    [{ ahead: 1, behind: 1, incoming: 1 }, "update"],
    [{ ahead: 1, behind: 1, incoming: 1, canUpdate: false }, "diverged"],
    [{ upstream: "origin/main", ahead: 1, incoming: 1 }, "update"],
    [{ published: false, upstream: null, ahead: 1 }, "publish"],
    // A branch that follows main is published as itself, however far main has moved.
    [{ published: false, upstream: "origin/main", ahead: 1, behind: 3 }, "publish"],
    [{ remote: null, ahead: 1 }, null],
    [{ branch: null, ahead: 1 }, null],
    [{ operation: "merge", ahead: 1 }, null],
  ] as const)
    assert.equal(syncStep(state(over)), step, JSON.stringify(over));
});

test("a pushed branch links to GitHub's new pull request page, and nothing else does", () => {
  const page = "https://github.com/o/r.x/pull/new/topic";
  for (const [over, url] of [
    [{ remoteUrl: "github.com/o/r.x" }, page],
    [{ remoteUrl: "ssh.github.com:443/o/r.x" }, page],
    [{ branch: "fix/a#1" }, "https://github.com/o/r/pull/new/fix/a%231"],
    [{ remoteUrl: "gitlab.com/o/r" }, null],
    [{ remoteUrl: "evil.test/github.com/o/r" }, null],
    [{ remoteUrl: "github.com/o/r, evil.test/o/r" }, null],
    [{ remoteUrl: "github.com/o/r?x=/y" }, null],
    [{ published: false }, null],
    [{ mainBranch: true }, null],
    [{ ahead: 1 }, null],
    [{ incoming: 1 }, null],
    [{ operation: "rebase" }, null],
  ] as const)
    assert.equal(pullRequestUrl(state(over)), url, JSON.stringify(over));
});

test("a commit says what it waits for", () => {
  assert.equal(commitBlock(state({}), false, t), null);
  assert.equal(commitBlock(state({}), true, t), "git.waitForReply");
  assert.equal(commitBlock(state({ operation: "merge", conflicts: 1 }), true, t), "git.unfinished|merge");
  assert.equal(commitBlock(state({ conflicts: 1 }), false, t), "git.errors.conflicts");
  assert.equal(commitBlock(state({ branch: null }), false, t), "git.errors.detached");
});

test("a refusal is explained, and an unknown one keeps Git's own words", () => {
  assert.deepEqual(gitErrorText({ code: "overwrite", message: "x", paths: ["a", "b", "c", "d"] }, t), {
    title: "git.errors.overwrite|x",
    description: "a, b, c…",
  });
  assert.deepEqual(gitErrorText({ code: "exists", message: "fatal: exists" }, t), {
    title: "git.errors.failed",
    description: "fatal: exists",
  });
  assert.equal(gitErrorText(new Error("offline"), t).description, "offline");
});

test("a drafted message loses the model's wrapping and keeps its body", () => {
  for (const [reply, message] of [
    ["Add monthly totals", "Add monthly totals"],
    ["```\nAdd totals.\n\nWhy: reports need them.\n```", "Add totals\n\nWhy: reports need them."],
    ['**Commit message:** "Add totals"', "Add totals"],
    ["Commit message: Add totals", "Add totals"],
    ["This commit will add totals.", "Add totals"],
    ["  ", ""],
  ])
    assert.equal(draftedMessage(reply), message);
});
