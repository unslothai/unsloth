// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { sameFolder } from "../src/features/chat/lib/folder-path.ts";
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
    "@/features/settings": {},
    "../lib/folder-path": { sameFolder },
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

test("picking a folder reuses its project, and a refused server folder leaves nothing behind", async () => {
  let env = load({});
  await env.projectForFolder({ token: "lease", displayName: "repo" });
  assert.deepEqual(env.calls, ["create repo lease reuse"]);

  env = load({ projects: [{ id: "p1", workingFolder: "/srv/repo" }] });
  const found = await env.projectForFolder({
    serverPath: "/srv/repo/",
    displayName: "repo",
  });
  assert.deepEqual([found.id, env.calls], ["p1", []]);

  // Windows: the desktop picker's long form, the other slash and another case are one folder.
  env = load({ projects: [{ id: "p2", workingFolder: "\\\\?\\C:\\Code\\App" }] });
  const same = await env.projectForFolder({
    serverPath: "c:/code/app/",
    displayName: "app",
  });
  assert.deepEqual([same.id, env.calls], ["p2", []]);

  env = load({ refuse: true });
  await assert.rejects(
    env.projectForFolder({ serverPath: "/srv/x", displayName: "x" }),
    /not writable/,
  );
  assert.deepEqual(env.calls, [
    "create x - new",
    "folder new1 /srv/x",
    "delete new1 true",
  ]);
});

test("folders match by their own system's rules", () => {
  assert.equal(sameFolder("/", "/"), true);
  assert.equal(sameFolder("/srv/Repo", "/srv/repo"), false);
  assert.equal(sameFolder("C:\\", "c:/"), true);
  assert.equal(sameFolder("\\\\nas\\Code", "\\\\?\\UNC\\nas\\code\\"), true);
  assert.equal(sameFolder("C:\\Code", "D:\\Code"), false);
});

const row = readSrc("features/chat/components/composer-workspace-row.tsx");

test("the row sits under the composer; a started plain chat shows nothing, as before", () => {
  for (const pattern of [
    /if \(detached \|\| incognito \|\| \(!isNew && !project\)\) return null;/,
    // A loading existing chat reads empty; the open chat id rules it out.
    /const isNew = emptyThread && !openingChat;/,
    /\(state\.location\.search as \{ thread\?: unknown \}\)\.thread/,
    /runtime\.setActiveThreadId\(null\);\s*runtime\.setActiveProjectId\(id\);/,
    /onClick=\{openProjectFolderFiles\}/,
  ])
    assert.match(row, pattern);
  assert.doesNotMatch(row, /moveToProject/);
  assert.match(
    readSrc("components/assistant-ui/thread.tsx"),
    /disableQueue=\{disableQueue\}\s*\/>\s*<\/div>\s*<ComposerWorkspaceRow \/>/,
  );
});

test("device and project pills each have a searchable menu; New project and Open folder stay pinned", () => {
  for (const pattern of [
    /\{devicePill\}\s*\{projectPill\}/,
    /data-composer-device-picker=""/,
    /placeholder=\{t\("chatComposer\.workspace\.workIn"\)\}/,
    /placeholder=\{t\("chatComposer\.workspace\.searchProjects"\)\}/,
    /const deviceName = device\?\.name \|\| t\("chatComposer\.workspace\.host"\);/,
    /<NewProjectDialog open=\{true\} onOpenChange=\{setNewProjectOpen\} \/>/,
    // Typing in a menu's search stays in the box; Enter picks the first match.
    /if \(\["Escape", "Tab"\]\.includes\(event\.key\)\) return;\s*event\.stopPropagation\(\);/,
    /event\.key === "Enter" && value\.trim\(\)/,
    // A composer docked at the bottom has no room under its pills.
    /below < MIN_MENU_ROOM && rect\.top > below \? "top" : "bottom"/,
    /footer=\{\s*<>\s*<DropdownMenuItem onSelect=\{\(\) => setNewProjectOpen\(true\)\}>/,
    // Leaving a project is the X over the active project's icon, not a menu row.
    /data-leave-project=""[\s\S]*?onClick=\{\(\) => start\(null\)\}/,
    /className=\{cn\(PILL, !project && "text-muted-foreground\/60"\)\}/,
  ])
    assert.match(row, pattern);
  // Only this machine: tools run where Studio runs.
  assert.equal(row.match(/data-device-row=""/g)?.length, 1);
  assert.doesNotMatch(row, /data-no-project/);
});
