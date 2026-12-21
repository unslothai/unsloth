// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Selection =
  | { token: string; displayName: string }
  | { serverPath: string; displayName: string };

function load(env: {
  projects?: { id: string; workingFolder?: string }[];
  refuse?: boolean;
}) {
  const calls: string[] = [];
  const stubs: Record<string, unknown> = {
    "@/components/ui/dropdown-menu": {},
    "@/components/ui/tooltip": {},
    "radix-ui": {},
    "@/i18n": {},
    "@/lib/chevron-icons": {},
    "@/lib/project-icon": {},
    "@/lib/tick-icon": {},
    "@/lib/utils": {},
    "@assistant-ui/react": {},
    "@hugeicons/core-free-icons": {},
    "@hugeicons/react": {},
    "@tanstack/react-router": {},
    "react/jsx-runtime": { jsx: () => null, jsxs: () => null, Fragment: "f" },
    react: {
      useEffect: () => undefined,
      useState: (value: unknown) => [value, () => undefined],
    },
    "../api/chat-api": {
      getStudioDevice: async () => ({ name: "Lab box", platform: "linux" }),
      listChatProjects: async () => env.projects ?? [],
      setChatProjectWorkingFolderPath: async (id: string, path: string) => {
        calls.push(`folder ${id} ${path}`);
        if (env.refuse) throw new Error("The folder is not writable.");
        return { id, workingFolder: path };
      },
    },
    "../chat-project-scope": {},
    "../hooks/use-chat-projects": {
      createChatProject: async (
        name: string,
        lease?: string,
        _id?: string,
        options?: { reuseExisting?: boolean },
      ) => {
        calls.push(
          `create ${name} ${lease ?? "-"} ${options?.reuseExisting ? "reuse" : "new"}`,
        );
        return { id: "new1", name };
      },
      deleteChatProject: async (
        id: string,
        args: { deleteFiles?: boolean },
      ) => {
        calls.push(`delete ${id} ${args.deleteFiles}`);
      },
    },
    "../stores/chat-runtime-store": {},
    "../runtime-provider": {},
    "./chat-files-menu": {},
    "./lazy-project-dialogs": {},
    "./working-folder-picker": {},
  };
  const mod = loadWithStubs<{
    projectForFolder: (selection: Selection) => Promise<{ id: string }>;
  }>(
    new URL(
      "../src/features/chat/components/composer-workspace-row.tsx",
      import.meta.url,
    ),
    stubs,
  );
  return { projectForFolder: mod.projectForFolder, calls };
}

test("a folder picked on Desktop reuses the project already on it", async () => {
  const { projectForFolder, calls } = load({});
  await projectForFolder({ token: "lease", displayName: "repo" });
  assert.deepEqual(calls, ["create repo lease reuse"]);
});

test("a server folder another project already uses opens that project, not a copy", async () => {
  const { projectForFolder, calls } = load({
    projects: [{ id: "p1", workingFolder: "/srv/repo" }],
  });
  assert.equal(
    (await projectForFolder({ serverPath: "/srv/repo/", displayName: "repo" }))
      .id,
    "p1",
  );
  assert.deepEqual(calls, []);
});

test("a refused server folder leaves no empty project or managed folder behind", async () => {
  const { projectForFolder, calls } = load({ refuse: true });
  await assert.rejects(
    projectForFolder({ serverPath: "/srv/x", displayName: "x" }),
    /not writable/,
  );
  assert.deepEqual(calls, [
    "create x - new",
    "folder new1 /srv/x",
    "delete new1 true",
  ]);
});

test("the row sits under the composer; a started plain chat shows nothing, as before", () => {
  const row = readSrc("features/chat/components/composer-workspace-row.tsx");
  assert.match(
    row,
    /if \(detached \|\| incognito \|\| \(!isNew && !project\)\) return null;/,
  );
  // An existing chat that is still loading reads empty; the open chat id rules it out at once.
  assert.match(row, /const isNew = emptyThread && !openingChat;/);
  assert.match(
    row,
    /\(state\.location\.search as \{ thread\?: unknown \}\)\.thread/,
  );
  // Choosing only ever starts a new chat; an open chat's project is a way into its folder.
  assert.match(
    row,
    /runtime\.setActiveThreadId\(null\);\s*runtime\.setActiveProjectId\(id\);/,
  );
  assert.match(row, /onClick=\{openProjectFolderFiles\}/);
  assert.doesNotMatch(row, /moveToProject/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  // Under every composer that can start a chat: the new chat page and a project's page.
  assert.match(
    thread,
    /disableQueue=\{disableQueue\}\s*\/>\s*<\/div>\s*<ComposerWorkspaceRow \/>/,
  );
});

test("the device and the project are two pills, each with its own searchable menu", () => {
  const row = readSrc("features/chat/components/composer-workspace-row.tsx");
  assert.match(row, /\{devicePill\}\s*\{projectPill\}/);
  assert.match(row, /data-composer-device-picker=""/);
  assert.match(row, /placeholder=\{t\("chatComposer\.workspace\.workIn"\)\}/);
  assert.match(
    row,
    /placeholder=\{t\("chatComposer\.workspace\.searchProjects"\)\}/,
  );
  // Only this machine: tools run where Studio runs.
  assert.equal(row.match(/data-device-row=""/g)?.length, 1);
  assert.match(
    row,
    /const deviceName = device\?\.name \|\| t\("chatComposer\.workspace\.host"\);/,
  );
  assert.match(
    row,
    /<NewProjectDialog open=\{true\} onOpenChange=\{setNewProjectOpen\} \/>/,
  );
  // Typing in a menu's search stays in the box.
  assert.match(
    row,
    /!\["ArrowDown", "ArrowUp", "Escape", "Tab"\]\.includes\(event\.key\)\s*\)\s*event\.stopPropagation\(\);/,
  );
});

test("New project and Open folder stay pinned under the list; leaving a project shows only inside one", () => {
  const row = readSrc("features/chat/components/composer-workspace-row.tsx");
  assert.match(
    row,
    /footer=\{\s*<>\s*<DropdownMenuItem onSelect=\{\(\) => setNewProjectOpen\(true\)\}>/,
  );
  // Leaving a project is the X over the active project's icon, not a menu row.
  assert.match(
    row,
    /data-leave-project=""[\s\S]*?onClick=\{\(\) => start\(null\)\}/,
  );
  assert.doesNotMatch(row, /data-no-project/);
  assert.match(
    row,
    /className=\{cn\(PILL, !project && "text-muted-foreground\/60"\)\}/,
  );
});
