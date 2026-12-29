// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { newPullUrl, untickedPlace } from "../src/features/chat/lib/git-actions.ts";
import { jsxRuntime, open, react, zustandCreate } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type World = {
  changed?: { path: string; oldPath?: string }[];
  unticked?: string[];
  git?: object;
  fresh?: object;
  into?: string;
  base?: string;
  list?: () => Promise<object>;
  project?: string;
  folder?: string;
  gh?: boolean;
  signedIn?: boolean;
  onSwitch?: () => Promise<void>;
  reading?: boolean;
  commits?: boolean;
};

const names = new Proxy({}, { get: (_, name) => name });
const files = (...paths: string[]) => paths.map((path) => ({ path }));

const globals = globalThis as unknown as { window?: object };
const signOut: (() => void)[] = [];
globals.window = { addEventListener: (type: string, run: () => void) => type === "signed-out" && signOut.push(run) };
const drafts = loadWithStubs<object>(new URL("../src/stores/window-drafts.ts", import.meta.url), {
  react,
  zustand: { create: zustandCreate },
  "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "signed-out", AUTH_SESSION_MARK_KEY: "mark" },
});

const lastGit = new Map<string, object>();

async function openWindow(world: World) {
  const { changed = [], unticked = [], git, fresh, into, list, project = "p", folder = "/garden", gh = true } = world;
  const commits: (string[] | null)[] = [];
  const pushes: unknown[] = [];
  const pages: string[] = [];
  const branches: unknown[] = [];
  const refusals: unknown[] = [];
  const state = {
    branch: "topic", head: "a", mainBranch: false, published: true, ahead: 1, remoteUrl: "github.com/a/b",
    changed: changed.length, leftOut: 0, large: [], secret: [], hidden: 0, identity: true,
    last: { subject: "Earlier commit" }, ...git,
  };
  if (!world.reading) lastGit.set(project, { ...state });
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
      "@/lib/open-link": { openExternalLink: (url: string) => pages.push(url) },
      "@/lib/toast": { toast: { success() {} } },
      "@/stores/window-drafts": drafts,
      "../api/chat-api": {
        getProjectChanges: list ?? (async () => ({ repo: true, changes: changed, truncated: false })),
      },
      "../api/project-git-api": {
        getGitState: async () => ({ state: { ...state, ...fresh } }),
        getPullTarget: async () => ({ defaultBranch: world.base ?? "main", repository: into ?? null }),
        gitCommit: async (_: string, { paths }: { paths: string[] | null }) => {
          if (world.commits === false) throw new Error();
          commits.push(paths);
          Object.assign(state, { head: `${state.head}+`, changed: 0 });
        },
        gitPush: async (_: string, body: unknown) => {
          if (world.signedIn === false) throw new Error();
          pushes.push(body);
        },
        gitSwitch: async (_: string, { name }: { name: string }) => {
          branches.push(name);
          await world.onSwitch?.();
          Object.assign(state, { branch: name, mainBranch: false, published: false });
        },
        createPullRequest: async () => {
          if (!gh) throw Object.assign(new Error(), { code: "gh" });
          return { url: "https://github.com/a/b/pull/1" };
        },
      },
      "../hooks/use-chat-projects": {
        useChatProjects: () => ({ projects: [{ id: project, workingFolder: folder }] }),
      },
      "../stores/pull-request-store": {
        lastGit,
        usePullStore: Object.assign(
          (pick: (all: object) => unknown) => pick({ writing: project, kind: "create" }),
          { setState() {} },
        ),
      },
      "./chat-files-menu": { useFilesProjectTurns: () => 0 },
      "./git-common": {
        LoadFailed: "LoadFailed",
        useGitAction: () => ({ busy: false, act: (run: () => Promise<unknown>) => run().catch(({ code }) => refusals.push(code)) }),
        useGitState: () => ({ state: world.reading ? null : state }),
        useUnticked: (pick: (all: object) => unknown) => pick({ [untickedPlace(project, folder)]: { paths: unticked } }),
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
    pages,
    text: () => view.text(),
    write: (text: string) => view.type(text),
    cancel: () => view.click("cancel"),
    switchTo: (branch: string) => {
      state.branch = branch;
      return view.settle();
    },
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

const TEXT = "Why: the fern needs it\n- tested & ok";
const MAIN = { branch: "main", mainBranch: true, ahead: 0 };
const textIn = async (world: World = {}) => (await openWindow(world)).text();
async function write(world: World = {}) {
  const window = await openWindow(world);
  await window.write(TEXT);
  return window;
}

test("a description stays until the pull request exists or it is cancelled", async () => {
  await write();
  assert.equal(await textIn(), TEXT);
  await (await openWindow({})).cancel();
  assert.equal(await textIn(), "");
  await (await write()).submit();
  assert.equal(await textIn(), "");
});

test("a description stays with its branch, folder, project and account", async () => {
  await write();
  for (const other of [{ git: { branch: "other" } }, { git: MAIN }, { folder: "/shed" }, { project: "q" }])
    assert.equal(await textIn(other), "", JSON.stringify(other));
  assert.equal(await textIn(), TEXT);
  for (const run of signOut) run();
  assert.equal(await textIn(), "");
});

test("a description stays in the open window when the branch changes outside, and goes with its pull request", async () => {
  const window = await write();
  await window.switchTo("other");
  assert.equal(window.text(), TEXT);
  await window.submit();
  assert.equal(await textIn(), "");
  assert.equal(await textIn({ git: { branch: "other" } }), "");
  const refused = await write({ signedIn: false });
  await refused.switchTo("other");
  await refused.submit();
  assert.equal(await textIn({ git: { branch: "other" } }), TEXT);
  assert.equal(await textIn(), "");
  await (await openWindow({ git: { branch: "other" } })).cancel();
});

test("a failed push keeps the description on the branch first seen at submit", async () => {
  const fresh = { branch: "switched" };
  await (await write({ fresh, signedIn: false })).submit();
  assert.equal(await textIn({ reading: true }), TEXT);
  assert.equal(await textIn(), "");
  await (await openWindow({ git: fresh })).cancel();
});

test("a description moves to the branch Create PR makes, also when the push needs a sign-in", async () => {
  const world: World = { git: MAIN, changed: files("one.txt"), signedIn: false };
  const made = { git: { branch: "water-twice" } };
  const window = await write(world);
  world.onSwitch = () => window.write(`${TEXT}\nMore, typed while it runs`);
  await window.submit();
  assert.equal(window.text(), `${TEXT}\nMore, typed while it runs`);
  assert.equal(await textIn(made), window.text());
  assert.equal(await textIn({ git: MAIN }), "");
  await (await openWindow(made)).cancel();

  const cancelled = await write(world);
  world.onSwitch = () => cancelled.cancel();
  await cancelled.submit();
  assert.equal(await textIn(made), "");
});

test("GitHub's page gets the description, and the window keeps it until the branch changes", async () => {
  const window = await write({ gh: false });
  await window.submit();
  assert.equal(new URL(window.pages[0]).searchParams.get("body"), TEXT);
  assert.equal(await textIn(), TEXT);
  assert.equal(await textIn({ git: { head: "b" } }), "");
  assert.equal(await textIn({ changed: files("one.txt") }), "");
  const again = await openWindow({ gh: false, signedIn: false });
  await again.submit();
  assert.equal(await textIn({ git: { head: "b" } }), TEXT, "a refused push has sent nothing");
});

test("a fork keeps GitHub's choice of base repository and the text in Studio", async () => {
  const window = await write({ gh: false, into: "parent/b" });
  await window.submit();
  assert.deepEqual(window.pages, ["https://github.com/a/b/pull/new/topic"]);
  assert.equal(await textIn(), TEXT);
  await (await openWindow({})).cancel();
});

test("a kept description shows, and is not typed over, while Git is still being read", async () => {
  const changed = files("one.txt");
  const made = { git: { branch: "water-twice" } };
  const worlds: [World, World][] = [
    [{ changed, gh: false }, {}],
    [{ git: MAIN, changed, gh: false }, made],
    [{ git: MAIN, changed, signedIn: false }, made],
    [{ git: MAIN, changed, commits: false }, made],
  ];
  for (const [world, after] of worlds) {
    await (await write(world)).submit();
    const again = await openWindow({ reading: true });
    assert.equal(again.text(), TEXT, JSON.stringify(world));
    await again.write(`${TEXT}!`);
    assert.equal(await textIn(after), `${TEXT}!`);
    await (await openWindow(after)).cancel();
  }
});

test("GitHub's address carries the title, and the description when there is one and it fits", () => {
  const git = { branch: "fix/a#1", remoteUrl: "github.com/a/b" } as Parameters<typeof newPullUrl>[0];
  const title = "Water & go";
  const carried = (body: string) => {
    const page = new URL(newPullUrl(git, { title, body }) ?? "");
    assert.equal(page.pathname, "/a/b/compare/fix/a%231");
    return Object.fromEntries(page.searchParams);
  };
  assert.deepEqual(carried(TEXT), { quick_pull: "1", title, body: TEXT });
  for (const body of ["", " ", "x".repeat(2000), "水".repeat(256)]) assert.deepEqual(carried(body), { quick_pull: "1", title });
  const plain = "https://github.com/a/b/pull/new/fix/a%231";
  assert.equal(newPullUrl(git), plain);
  assert.equal(newPullUrl(git, { title: "水".repeat(256), body: TEXT }), plain);
});
