// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { GitState } from "../src/features/chat/api/project-git-api.ts";
import { type FolderRead, afterFailedRead, branchNameFor, canCreatePull, commitBlock, commitChoice, draftedMessage, gitErrorText, pullRequestUrl, syncStep } from "../src/features/chat/lib/git-actions.ts";

type Over = Partial<GitState>;
const state = (over: Over = {}) =>
  ({ branch: "topic", head: "a", remote: "origin", remoteUrl: "github.com/o/r", published: true, upstream: "origin/topic", canUpdate: true, ...over }) as GitState;
const t = ((key: string, values: object = {}) => [key.replace("chatExtras.git.", ""), ...Object.values(values)].join("|")) as never;
const each = (run: (git: GitState) => unknown, cases: [Over, unknown][]) => {
  for (const [over, expected] of cases) assert.equal(run(state(over)), expected, JSON.stringify(over));
};
const both = { ahead: 1, behind: 1, incoming: 1 };

test("the branch offers the one step its remote needs", () =>
  each(syncStep, [
    [{}, null],
    [{ ahead: 2 }, "push"],
    [{ behind: 1 }, "pull"],
    [both, "update"],
    [{ ...both, canUpdate: false }, "diverged"],
    [{ ...both, rewritten: true }, "rewritten"],
    [{ upstream: "origin/main", behind: 2, incoming: 1, canUpdate: false }, "update"],
    [{ upstream: null, behind: 1, incoming: 1 }, "pull"],
    [{ published: false, upstream: "origin/main", ahead: 1, behind: 3 }, "publish"],
    [{ remote: null, ahead: 1 }, null],
    [{ operation: "merge", ahead: 1 }, null],
  ]));

test("a pushed branch links to GitHub's new pull request page, and nothing else does", () =>
  each(pullRequestUrl, [
    [{ remoteUrl: "ssh.github.com:443/o/r.x", branch: "fix/a#1" }, "https://github.com/o/r.x/pull/new/fix/a%231"],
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
  assert.equal(commitBlock(state(), true, t), "waitForReply");
});

test("a commit past the end of the list leaves out what nobody ticked", () => {
  const files = [{ path: "a" }, { path: "b", oldPath: "old" }, { path: ".env" }];
  const git = state({ changed: 600, hidden: 1, large: ["z.bin"], secret: [".env"], leftOut: 2 });
  for (const [ticked, truncated, ...expected] of [
    [{}, false, 2, ["a", "b", "old"], 2],
    [{}, true, 598, null, 2],
    [{ ".env": true }, true, 3, ["a", "b", "old", ".env"], 1],
  ] as [Record<string, boolean>, boolean, ...unknown[]][]) {
    const { count, paths, privateCount } = commitChoice(git, files, ticked, truncated);
    assert.deepEqual([count, paths, privateCount], expected);
  }
});

test("a refusal is explained, and an unknown one keeps Git's own words", () => {
  for (const [code, title, description] of [
    ["overwrite", "errors.overwrite|said", "a, b, c…"],
    ["remote_rules", "errors.remoteRules|said", "said"],
    ["exists", "errors.failed", "said"],
  ])
    assert.deepEqual(gitErrorText({ code, message: "said", paths: ["a", "b", "c", "d"] }, t), { title, description });
});

test("a drafted message loses the model's wrapping and keeps its body", () => {
  for (const [reply, message] of [
    ["```\nThis commit will add totals.\n\nWhy: reports.\n```", "Add totals\n\nWhy: reports."],
    ['**Commit message:** "Add totals"', "Add totals"],
    ["  ", ""],
  ])
    assert.equal(draftedMessage(reply), message);
});

test("a failed read keeps the list, or the way to another one", () => {
  const changes = [{ path: "a.txt", status: "modified" as const }];
  const data = { repo: true, branch: "topic", base: "main", changes, truncated: false };
  const last: FolderRead = { projectId: "p", scope: "uncommitted", refresh: "1", data };
  assert.equal(afterFailedRead(last, "p", "uncommitted"), last);
  const branch = afterFailedRead(last, "p", "branch");
  assert.deepEqual(branch, { projectId: "p", scope: "branch", data: { ...data, changes: [] }, failed: true });
  assert.equal(afterFailedRead(branch, "p", "branch"), branch);
  for (const other of [null, { ...last, projectId: "q" }]) {
    const { data: none, failed } = afterFailedRead(other, "p", "uncommitted");
    assert.deepEqual([none.repo, none.changes, failed], [false, [], true]);
  }
});

test("a pull request is offered when there is something to send and none is open", () => {
  type Pulls = NonNullable<Parameters<typeof canCreatePull>[1]>;
  const pull = (at: Pulls[number]["state"]) => ({ state: at }) as Pulls[number];
  const offered = (over: Over, pulls: Pulls | null = []) => canCreatePull(state({ changed: 0, leftOut: 0, ...over }), pulls);
  assert.deepEqual([offered({}), offered({}, null), offered({ changed: 1 }), offered({ mainBranch: true, ahead: 1 })], [true, true, true, true]);
  assert.deepEqual([offered({ mainBranch: true }), offered({ published: false }), offered({ incoming: 1, ahead: 1 }), offered({ operation: "merge", changed: 1 }), offered({ remoteUrl: "gitlab.com/o/r", changed: 1 })], [false, false, false, false, false]);
  assert.deepEqual((["open", "draft", "merged"] as const).map((at) => offered({ changed: 1 }, [pull(at)])), [false, false, true]);
  assert.equal(offered({}, [pull("merged")]), false);
  assert.equal(offered({ changed: 2, leftOut: 2, published: false }), false, "only private files");
});

test("a branch is named after the title", () =>
  assert.deepEqual(["Fix: the login page!", "  ", "修正", "a".repeat(80)].map(branchNameFor), ["fix-the-login-page", "changes", "changes", "a".repeat(50)]));
