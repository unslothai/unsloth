// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { GithubAccount, GitState } from "../src/features/chat/api/project-git-api.ts";
import { commitBlock, commitChoice, draftedMessage, gitErrorText, pullRequestUrl, signInStep, syncStep } from "../src/features/chat/lib/git-actions.ts";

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

test("the panel asks for a GitHub sign-in only when Git needs one", () => {
  const account = { github: true, signedIn: false, tool: true };
  for (const [over, refused, step] of [
    [{ github: false }, true, null],
    [{}, false, "signIn"],
    [{ tool: false }, false, "install"],
    [{ signedIn: true }, false, null],
    [{ signedIn: true }, true, "refused"],
    [{ code: "AB12-CD34" }, true, "code"],
  ] as [Partial<GithubAccount>, boolean, unknown][])
    assert.equal(signInStep({ ...account, ...over }, refused), step, JSON.stringify(over));
  assert.equal(signInStep(null, true), null);
});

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
