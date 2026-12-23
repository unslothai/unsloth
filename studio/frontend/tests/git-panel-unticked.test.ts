// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs, stubJsxRuntime, type StubElement } from "./helpers/module-stubs.ts";

type Folder = { branch: string; head: string; changed: string[]; secret?: string[]; truncated?: boolean };
type Choice = { count: number; paths: string[] | null };

const named = new Proxy({}, { get: (_, name) => name });

function openStudio(folders: Record<string, Folder>) {
  let shown = Object.keys(folders)[0];
  let turns = 0;
  let slots: { value: unknown; deps?: unknown[]; cleanup?: () => void }[] | null = null;
  let at = 0;
  let due: (() => void)[] = [];
  const slot = (first: () => unknown) => {
    assert.ok(slots);
    const index = at++;
    slots[index] ??= { value: first() };
    return slots[index];
  };
  const same = (a: unknown[] | undefined, b: unknown[]) =>
    a !== undefined && b.every((dep, i) => Object.is(dep, a[i]));
  const react = {
    useState: (first: unknown) => {
      const own = slot(() => (typeof first === "function" ? first() : first));
      const set = (next: unknown) => {
        own.value = typeof next === "function" ? next(own.value) : next;
      };
      return [own.value, set];
    },
    useRef: (current: unknown) => slot(() => ({ current })).value,
    useMemo: (make: () => unknown, deps: unknown[]) => {
      const own = slot(make);
      if (own.deps && !same(own.deps, deps)) own.value = make();
      own.deps = deps;
      return own.value;
    },
    useEffect: (run: () => (() => void) | undefined, deps: unknown[]) => {
      const own = slot(() => null);
      if (same(own.deps, deps)) return;
      own.deps = deps;
      due.push(() => {
        own.cleanup?.();
        own.cleanup = run() ?? undefined;
      });
    },
  };
  const create = (init: (set: unknown) => object) => {
    let state = init(() => {});
    const use = (pick = (all: object): unknown => all) => pick(state);
    return Object.assign(use, {
      getState: () => state,
      setState: (next: object) => {
        state = { ...state, ...next };
      },
    });
  };
  const read = (id: string) => folders[folderOf[id]];
  const folderOf = Object.fromEntries(Object.keys(folders).map((id) => [id, id]));
  const { EditsPanel } = loadWithStubs<{ EditsPanel: () => StubElement }>(
    new URL("../src/features/chat/components/edits-panel.tsx", import.meta.url),
    {
      react,
      zustand: { create },
      "react/jsx-runtime": stubJsxRuntime(),
      "@hugeicons/core-free-icons": named,
      "@hugeicons/react": named,
      "@/components/assistant-ui/chat-output-target": named,
      "@/components/assistant-ui/message-jump": named,
      "@/components/diff-view": named,
      "@/components/ui/alert-dialog": named,
      "@/components/ui/checkbox": named,
      "@/components/ui/dropdown-menu": named,
      "@/components/ui/spinner": named,
      "@/features/browser": named,
      "@/hooks/watch-near": { watchNear: () => null },
      "@/i18n": { useT: () => (key: string) => key },
      "@/lib/chevron-icons": named,
      "@/lib/copy-icon": named,
      "@/lib/copy-to-clipboard": named,
      "@/lib/expand-icons": named,
      "@/lib/hugeicons-derived": named,
      "@/lib/tick-icon": named,
      "@/lib/title-when-cut": named,
      "@/lib/toast": named,
      "@/lib/utils": { cn: () => "" },
      "../api/chat-api": {
        getProjectChanges: async (id: string) => ({
          repo: true,
          branch: read(id).branch,
          changes: read(id).changed.map((path) => ({ path, status: "modified" })),
          truncated: read(id).truncated ?? false,
        }),
      },
      "../api/project-git-api": {
        getGitState: async (id: string) => ({
          state: { ...read(id), large: [], secret: read(id).secret ?? [], leftOut: 0, hidden: 0 },
          refused: null,
        }),
      },
      "../hooks/use-chat-projects": {
        useChatProjects: () => ({
          projects: Object.entries(folderOf).map(([id, workingFolder]) => ({ id, workingFolder })),
        }),
      },
      "../lib/chat-edits": named,
      "../stores/chat-edits-store": { useChatEdits: () => [] },
      "../stores/chat-runtime-store": {
        useChatRuntimeStore: (pick: (state: object) => unknown) =>
          pick({ activeThreadId: null, runningByThreadId: {} }),
      },
      "../stores/diff-prefs-store": {
        useDiffPrefsStore: Object.assign(() => ({}), { setState() {} }),
      },
      "../utils/project-files": {
        splitProjectPath: (path: string) => ({ name: path, dir: "" }),
      },
      "./chat-file-icon": named,
      "./chat-files-menu": {
        useFilesProjectId: () => shown,
        useFilesProjectTurns: () => turns,
      },
      "./edits": named,
      "./git-dock": { GitDock: "GitDock" },
      "./git-history": named,
    },
    { relativePassthrough: true },
  );

  let tree: StubElement;
  const settle = async () => {
    for (let pass = 0; pass < 6; pass += 1) {
      at = 0;
      tree = EditsPanel();
      const effects = due;
      due = [];
      for (const effect of effects) effect();
      await new Promise((resolve) => setImmediate(resolve));
    }
  };
  const find = (match: (node: StubElement) => boolean): StubElement => {
    const queue: unknown[] = [tree];
    while (queue.length) {
      const node = queue.shift();
      if (Array.isArray(node)) queue.push(...node);
      else if (node && typeof node === "object" && "props" in node) {
        const element = node as StubElement;
        if (match(element)) return element;
        queue.push(...Object.values(element.props));
      }
    }
    throw new Error("not in the panel");
  };
  const box = (path: string) => find(({ props }) => props["data-tick"] === path);
  const studio = {
    async open() {
      slots = [];
      await settle();
    },
    close() {
      for (const { cleanup } of slots ?? []) cleanup?.();
      slots = null;
    },
    async reopen() {
      studio.close();
      await studio.open();
    },
    async change(folder: string, next: Partial<Folder>) {
      Object.assign(folders[folder], next);
      turns += 1;
      if (slots) await settle();
    },
    async show(id: string) {
      shown = id;
      await settle();
    },
    async useFolder(id: string, folder: string) {
      folderOf[id] = folder;
      turns += 1;
      await settle();
    },
    async tick(path: string, on: boolean) {
      (box(path).props.onCheckedChange as (on: boolean) => void)(on);
      await settle();
    },
    async tickAll(on: boolean) {
      const all = find(({ props }) => "data-tick-all" in props);
      (all.props.onCheckedChange as (on: boolean) => void)(on);
      await settle();
    },
    ticked: (path: string) => box(path).props.checked,
    commit: () => find(({ type }) => type === "GitDock").props.choice as Choice,
  };
  return studio;
}

const files = ["one.txt", "two.txt", "notes.md"];
const repo = (over: Partial<Folder> = {}) => ({
  repo: { branch: "main", head: "a", changed: [...files], ...over },
});

async function withoutNotes(over: Partial<Folder> = {}) {
  const studio = openStudio({ ...repo(over), other: { branch: "main", head: "z", changed: [...files] } });
  await studio.open();
  await studio.tick("notes.md", false);
  return studio;
}

test("a file left out of the commit stays out when the panel closes and opens again", async () => {
  const studio = await withoutNotes();
  await studio.reopen();
  assert.equal(studio.ticked("notes.md"), false);
  assert.deepEqual(studio.commit().paths, ["one.txt", "two.txt"]);
});

test("it stays out on a new branch, a switched branch and a new commit of the others", async () => {
  const studio = await withoutNotes();
  for (const next of [
    { branch: "topic" },
    { branch: "old", head: "b" },
    { head: "c", changed: ["notes.md", "three.txt"] },
  ]) {
    await studio.change("repo", next);
    assert.equal(studio.ticked("notes.md"), false, JSON.stringify(next));
  }
  assert.deepEqual(studio.commit().paths, ["three.txt"]);
});

test("another project or folder starts with every file ticked, and the first keeps its choice", async () => {
  const studio = await withoutNotes();
  await studio.show("other");
  assert.equal(studio.commit().count, 3);
  await studio.show("repo");
  assert.equal(studio.commit().count, 2);
  await studio.useFolder("repo", "other");
  assert.equal(studio.commit().count, 3);
});

test("ticking the file again, or ticking all, is kept too", async () => {
  const studio = await withoutNotes();
  await studio.tick("notes.md", true);
  await studio.reopen();
  assert.equal(studio.commit().count, 3);
  await studio.tickAll(false);
  await studio.reopen();
  assert.equal(studio.commit().count, 0);
  await studio.tickAll(true);
  await studio.reopen();
  assert.equal(studio.commit().count, 3);
});

test("a file committed somewhere else is forgotten, so its next change starts ticked", async () => {
  for (const closed of [false, true]) {
    const studio = await withoutNotes();
    if (closed) studio.close();
    await studio.change("repo", { head: "b", changed: ["one.txt"] });
    if (closed) await studio.open();
    await studio.change("repo", { changed: ["one.txt", "notes.md"] });
    assert.equal(studio.ticked("notes.md"), true);
  }
});

test("a file that only leaves the list for a while is still left out", async () => {
  const studio = await withoutNotes();
  await studio.change("repo", { changed: ["one.txt"] });
  await studio.change("repo", { changed: [...files] });
  assert.equal(studio.ticked("notes.md"), false);
  await studio.change("repo", { branch: "ignores-notes", head: "b", changed: ["one.txt"] });
  await studio.change("repo", { branch: "main", head: "a", changed: [...files] });
  assert.equal(studio.ticked("notes.md"), false);
});

test("a private file ticked on purpose goes back to left out with the panel or the branch", async () => {
  for (const away of ["panel", "branch"]) {
    const studio = await withoutNotes({ changed: [...files, ".env"], secret: [".env"] });
    assert.equal(studio.ticked(".env"), false);
    await studio.tick(".env", true);
    assert.deepEqual(studio.commit().paths, ["one.txt", "two.txt", ".env"]);
    if (away === "panel") await studio.reopen();
    else await studio.change("repo", { branch: "topic" });
    assert.deepEqual(studio.commit().paths, ["one.txt", "two.txt"], away);
  }
});

test("a private file ticked and unticked again never comes back ticked", async () => {
  const studio = await withoutNotes({ changed: [...files, ".env"], secret: [".env"] });
  await studio.tick(".env", true);
  await studio.tick(".env", false);
  await studio.change("repo", { head: "b", changed: ["one.txt"] });
  await studio.change("repo", { changed: ["one.txt", ".env"] });
  assert.equal(studio.ticked(".env"), false);
});

test("a left out file pushed past the end of a long list stops a commit of everything", async () => {
  const studio = await withoutNotes();
  await studio.change("repo", { changed: ["one.txt", "two.txt"], truncated: true });
  assert.deepEqual(studio.commit().paths, ["one.txt", "two.txt"]);
});
