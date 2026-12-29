// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { untickedPlace } from "../src/features/chat/lib/git-actions.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type World = {
  changed: { path: string; oldPath?: string }[];
  unticked?: string[];
  git?: object;
  fresh?: object;
  into?: string;
  base?: string;
  list?: () => Promise<object>;
};

const names = new Proxy({}, { get: (_, name) => name });
const files = (...paths: string[]) => paths.map((path) => ({ path }));

async function openWindow({ changed, unticked = [], git, fresh, into, base = "main", list }: World) {
  const commits: (string[] | null)[] = [];
  const pushes: unknown[] = [];
  const branches: unknown[] = [];
  const refusals: unknown[] = [];
  const state = {
    branch: "topic", head: "a", mainBranch: false, published: true, ahead: 1, remoteUrl: "github.com/a/b",
    changed: changed.length, leftOut: 0, large: [], secret: [], hidden: 0, identity: true,
    last: { subject: "Earlier commit" }, ...git,
  };
  const { CreatePullDialog } = loadWithStubs<{ CreatePullDialog: () => unknown }>(
    new URL("../src/features/chat/components/create-pull-dialog.tsx", import.meta.url),
    {
      react,
      "react/jsx-runtime": jsxRuntime,
      "@assistant-ui/react": {
        useAuiState: (pick: (all: object) => unknown) => pick({ threadListItem: { title: "Water twice" } }),
      },
      "@/components/ui/button": names,
      "@/components/ui/checkbox": names,
      "@/components/ui/dialog": names,
      "@/components/ui/input": names,
      "@/components/ui/spinner": names,
      "@/components/ui/textarea": names,
      "@/i18n": {
        useT: () => (key: string, values?: { count?: number }) =>
          [key.split(".").at(-1), values?.count ?? []].flat().join(" "),
      },
      "@/lib/open-link": {},
      "@/lib/toast": { toast: { success() {} } },
      "../api/chat-api": {
        getProjectChanges: list ?? (async () => ({ repo: true, changes: changed, truncated: false })),
      },
      "../api/project-git-api": {
        getGitState: async () => ({ state: { ...state, ...fresh } }),
        getPullTarget: async () => ({ defaultBranch: base, repository: into ?? null }),
        gitCommit: async (_: string, { paths }: { paths: string[] | null }) => commits.push(paths),
        gitSwitch: async (_: string, body: unknown) => branches.push(body),
        gitPush: async (_: string, body: unknown) => pushes.push(body),
        createPullRequest: async () => ({ url: "https://github.com/a/b/pull/1" }),
      },
      "../hooks/use-chat-projects": {
        useChatProjects: () => ({ projects: [{ id: "p", workingFolder: "/garden" }] }),
      },
      "../stores/pull-request-store": {
        usePullStore: Object.assign(
          (pick: (all: object) => unknown) => pick({ writing: "p", kind: "create" }),
          { setState() {} },
        ),
      },
      "./chat-files-menu": { useFilesProjectTurns: () => 0 },
      "./git-common": {
        LoadFailed: "LoadFailed",
        useGitAction: () => ({ busy: false, act: (run: () => Promise<unknown>) => run().catch(({ code }) => refusals.push(code)) }),
        useGitState: () => ({ state }),
        useUnticked: (pick: (all: object) => unknown) => pick({ [untickedPlace("p", "/garden")]: { paths: unticked } }),
      },
      "./git-dock": names,
    },
    { relativePassthrough: true },
  );
  const view = open(CreatePullDialog);
  await view.settle();
  return {
    commits,
    pushes,
    branches,
    refusals,
    ready: () => view.enabled("createPr"),
    failed: () => view.find("LoadFailed").length > 0,
    row: () => view.find("label").flatMap(({ props }) => props.children).find((text) => /^pullCommit/.test(text)),
    submit: () => view.click("createPr"),
  };
}

test("Create PR commits only the files that are ticked in Changes", async () => {
  const changed = [...files("one.txt", "notes.md"), { path: "new.txt", oldPath: "old.txt" }];
  const window = await openWindow({ changed, unticked: ["notes.md"] });
  assert.equal(window.row(), "pullCommit 2");
  await window.submit();
  assert.deepEqual(window.commits, [["one.txt", "new.txt", "old.txt"]]);
});

test("Create PR leaves out a private or large file its window had not heard of", async () => {
  const changed = [...files("one.txt", "notes.md", "big.bin"), { path: ".env", oldPath: "settings.txt" }];
  const fresh = { secret: [".env"], large: ["big.bin"], leftOut: 3 };
  const window = await openWindow({ changed, unticked: ["notes.md"], fresh });
  await window.submit();
  assert.deepEqual(window.commits, [["one.txt"]]);

  const only = await openWindow({ changed: files(".env", "notes.md"), unticked: ["notes.md"], fresh: { secret: [".env"], leftOut: 1 } });
  await only.submit();
  assert.deepEqual([only.commits, only.pushes.length], [[], 1], "with nothing left to commit, the earlier commits still go");
});

test("Create PR sends only the commits when every file was unticked", async () => {
  const window = await openWindow({ changed: files("notes.md"), unticked: ["notes.md"] });
  assert.equal(window.row(), "pullCommit 0");
  await window.submit();
  assert.deepEqual([window.commits.length, window.pushes.length], [0, 1]);
});

test("Create PR makes no empty branch from main when every file was unticked", async () => {
  const main = { branch: "main", mainBranch: true, ahead: 0 };
  const ready = async (unticked: string[], git: object, into?: string, base?: string) =>
    (await openWindow({ changed: files("notes.md"), unticked, git, into, base })).ready();
  assert.equal(await ready(["notes.md"], main), false);
  assert.equal(await ready(["notes.md"], { ...main, ahead: 1 }), true);
  assert.equal(await ready([], main), true);
  assert.equal(await ready(["notes.md"], main, "A/b"), false);
  assert.equal(await ready(["notes.md"], main, "parent/b"), true, "commits already in the fork can still be sent");
  assert.equal(await ready(["notes.md"], main, undefined, "develop"), true, "main can be sent to another default branch");
});

test("Create PR makes no branch when the last ticked file turns out to be private", async () => {
  const git = { branch: "main", mainBranch: true, ahead: 0 };
  const fresh = { secret: [".env"], leftOut: 1 };
  const window = await openWindow({ changed: files(".env", "notes.md"), unticked: ["notes.md"], git, fresh });
  await window.submit();
  assert.deepEqual([window.branches, window.commits, window.pushes, window.refusals], [[], [], [], ["changed"]]);
});

test("Create PR says so when it cannot tell which files are ticked", async () => {
  const changed = files("one.txt", "notes.md");
  for (const list of [() => Promise.reject(new Error()), async () => ({ repo: false, changes: [] })]) {
    const window = await openWindow({ changed, unticked: ["notes.md"], list });
    assert.deepEqual([window.ready(), window.failed()], [false, true]);
    const all = await openWindow({ changed, list });
    await all.submit();
    assert.deepEqual([all.failed(), all.commits], [false, [null]]);
  }
});
