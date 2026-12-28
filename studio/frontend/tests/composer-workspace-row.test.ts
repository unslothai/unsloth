// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { sameFolder } from "../src/features/chat/lib/folder-path.ts";
import { isQueryDraftId } from "../src/features/chat/utils/composer-draft.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const UNUSED = `@/components/ui/button @/i18n @/i18n/en/surfaces @/lib/folder-icons @/lib/navigation-nonce @/lib/toast @hugeicons/react
  @tanstack/react-router ../utils/chat-uploads
  ../stores/active-chat-menu-store ../stores/chat-split-store ../stores/chat-runtime-store ./chat-summary ./working-folder-picker
  ../utils/draft-project-pick ../runtime-provider react/jsx-runtime`.split(/\s+/);

async function pick(selection: object, workingFolder?: string, refuse = false, workingFolderStatus = "ok") {
  const calls: string[] = [];
  const log = (id: string, ...parts: unknown[]) => (calls.push(parts.join(" ")), { id });
  const { projectForFolder } = loadWithStubs<{ projectForFolder: (selection: object) => Promise<{ id: string }> }>(
    new URL("../src/features/chat/components/folder-chooser.tsx", import.meta.url),
    {
      ...Object.fromEntries(UNUSED.map((name) => [name, {}])),
      "../lib/folder-path": { sameFolder },
      "../utils/composer-draft": { isQueryDraftId },
      "../api/chat-api": {
        listChatProjects: async () => (workingFolder ? [{ id: "p1", workingFolder, workingFolderStatus }] : []),
        setChatProjectWorkingFolderPath: async (id: string, path: string) => {
          log(id, "folder", id, path);
          if (refuse) throw new Error("not writable");
          return { id };
        },
      },
      "../hooks/use-chat-projects": {
        createChatProject: async (name: string, lease = "-", _id?: string, options?: { reuseExisting?: boolean }) =>
          log("new1", "create", name, lease, options?.reuseExisting ? "reuse" : "new"),
        deleteChatProject: async (id: string, args: { deleteFiles?: boolean }) => log(id, "delete", id, args.deleteFiles),
      },
    },
  );
  return [await projectForFolder(selection).then(({ id }) => id, (error: Error) => error.message), calls];
}

test("picking a folder reuses its project, and a refused server folder leaves nothing behind", async () => {
  assert.deepEqual(await pick({ token: "lease", displayName: "repo" }), ["new1", ["create repo lease reuse"]]);
  assert.deepEqual(await pick({ serverPath: "/srv/repo/", displayName: "repo" }, "/srv/repo"), ["p1", []]);
  assert.deepEqual(await pick({ serverPath: "/srv/repo", displayName: "repo" }, "/srv/repo", false, "missing"), ["p1", ["folder p1 /srv/repo"]]);
  assert.deepEqual(await pick({ serverPath: "/srv/x", displayName: "x" }, undefined, true), [
    "not writable",
    ["create x - new", "folder new1 /srv/x", "delete new1 true"],
  ]);
});

test("folders match by their own system's rules", () => {
  for (const [a, b, same] of [
    ["/srv/Repo", "/srv/repo", false],
    ["\\\\?\\C:\\Code\\App", "c:/code/app/", true],
    ["\\\\nas\\Code", "\\\\?\\UNC\\nas\\code\\", true],
  ] as const)
    assert.equal(sameFolder(a, b), same, `${a} ${b}`);
});

test("picking a project keeps a link's unsent prompt, and only that", async () => {
  type Search = { new?: string; project?: string };
  let search: Search = {};
  const store = { getState: () => ({ setActiveThreadId() {}, setActiveProjectId() {} }) };
  const { useStartInProject } = loadWithStubs<{ useStartInProject: () => (id: string | null) => Promise<void> }>(
    new URL("../src/features/chat/components/folder-chooser.tsx", import.meta.url),
    {
      ...Object.fromEntries(UNUSED.map((name) => [name, {}])),
      "../lib/folder-path": {},
      "../api/chat-api": {},
      "../hooks/use-chat-projects": {},
      "../runtime-provider": { useInDetachedChat: () => false },
      "../utils/composer-draft": { isQueryDraftId },
      "../utils/draft-project-pick": { carryDraftToProject() {} },
      "../stores/chat-runtime-store": { useChatRuntimeStore: store },
      "./chat-summary": { chatHasMessages: () => false, savedUnsentChatId: () => null, shownChatId: () => null },
      "@tanstack/react-router": {
        useNavigate: () => async (to: { search: (from: Search) => Search }) => {
          search = to.search(search);
        },
      },
    },
  );
  const start = async (from: Search, id: string | null) => {
    search = from;
    Object.assign(globalThis, { window: { location: { search: `?${new URLSearchParams(from)}` } } });
    await useStartInProject()(id);
    return search;
  };
  assert.deepEqual(await start({ new: "query-1" }, "p1"), { new: "query-1", project: "p1" });
  assert.deepEqual(await start({ new: "query-1", project: "p1" }, null), { new: "query-1" });
  assert.deepEqual(await start({ new: "abc" }, "p1"), { project: "p1" });
  assert.deepEqual(await start({ new: "abc", project: "p1" }, null), {});
});
