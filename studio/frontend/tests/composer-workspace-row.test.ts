// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { sameFolder } from "../src/features/chat/lib/folder-path.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Selection = { displayName: string } & ({ token: string } | { serverPath: string });

const UNUSED = `@/components/assistant-ui/composer-model-picker/list-scrollbar @/components/ui/dropdown-menu @/components/ui/tooltip radix-ui @/i18n
  @/lib/project-icon @/lib/tick-icon @/lib/utils @assistant-ui/react @hugeicons/core-free-icons @hugeicons/react lucide-react
  @tanstack/react-router ../chat-project-scope @/features/settings ../stores/chat-runtime-store ../runtime-provider
  ./chat-files-menu ./lazy-project-dialogs ./working-folder-picker react react/jsx-runtime`.split(/\s+/);

async function pick(selection: Selection, workingFolder?: string, refuse = false) {
  const calls: string[] = [];
  const { projectForFolder } = loadWithStubs<{ projectForFolder: (selection: Selection) => Promise<{ id: string }> }>(
    new URL("../src/features/chat/components/composer-workspace-row.tsx", import.meta.url),
    {
      ...Object.fromEntries(UNUSED.map((name) => [name, {}])),
      "../lib/folder-path": { sameFolder },
      "../api/chat-api": {
        listChatProjects: async () => (workingFolder ? [{ id: "p1", workingFolder }] : []),
        setChatProjectWorkingFolderPath: async (id: string, path: string) => {
          calls.push(`folder ${id} ${path}`);
          if (refuse) throw new Error("not writable");
          return { id };
        },
      },
      "../hooks/use-chat-projects": {
        createChatProject: async (name: string, lease = "-", _id?: string, options?: { reuseExisting?: boolean }) => {
          calls.push(`create ${name} ${lease} ${options?.reuseExisting ? "reuse" : "new"}`);
          return { id: "new1" };
        },
        deleteChatProject: async (id: string, args: { deleteFiles?: boolean }) => void calls.push(`delete ${id} ${args.deleteFiles}`),
      },
    },
  );
  return [await projectForFolder(selection).then(({ id }) => id, (error: Error) => error.message), calls];
}

test("picking a folder reuses its project, and a refused server folder leaves nothing behind", async () => {
  assert.deepEqual(await pick({ token: "lease", displayName: "repo" }), ["new1", ["create repo lease reuse"]]);
  assert.deepEqual(await pick({ serverPath: "/srv/repo/", displayName: "repo" }, "/srv/repo"), ["p1", []]);
  assert.deepEqual(await pick({ serverPath: "/srv/x", displayName: "x" }, undefined, true), [
    "not writable",
    ["create x - new", "folder new1 /srv/x", "delete new1 true"],
  ]);
});

test("folders match by their own system's rules", () => {
  for (const [a, b, same] of [
    ["/", "/", true],
    ["/srv/Repo", "/srv/repo", false],
    ["C:\\", "c:/", true],
    ["\\\\?\\C:\\Code\\App", "c:/code/app/", true],
    ["\\\\nas\\Code", "\\\\?\\UNC\\nas\\code\\", true],
  ] as const)
    assert.equal(sameFolder(a, b), same, `${a} ${b}`);
});

test("the row stays out of side, temporary and started plain chats", () => {
  const row = readSrc("features/chat/components/composer-workspace-row.tsx");
  assert.match(row, /if \(detached \|\| incognito \|\| \(!isNew && !project\)\) return null;/);
});
