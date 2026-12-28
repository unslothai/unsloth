// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { folderName } from "../src/features/chat/lib/folder-path.ts";
import { isQueryDraftId } from "../src/features/chat/utils/composer-draft.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const UNUSED = `@/components/ui/button @/i18n @/i18n/en/surfaces @/lib/folder-icons @/lib/navigation-nonce @/lib/toast @hugeicons/react
  @tanstack/react-router ../utils/chat-uploads
  ../stores/active-chat-menu-store ../stores/chat-runtime-store ./chat-summary ./working-folder-picker
  ../utils/draft-project-pick ../utils/open-folder-as-project ../runtime-provider react/jsx-runtime`.split(/\s+/);

test("picking a folder creates or reuses its project in one request, by grant or by path", async () => {
  const calls: unknown[][] = [];
  const { projectForFolder } = loadWithStubs<{ projectForFolder: (selection: object) => Promise<unknown> }>(
    new URL("../src/features/chat/utils/open-folder-as-project.ts", import.meta.url),
    {
      react: {},
      "@/lib/toast": {},
      "../hooks/use-chat-projects": { createChatProject: async (...args: unknown[]) => calls.push(args) },
    },
  );
  await projectForFolder({ token: "lease", displayName: "repo" });
  await projectForFolder({ serverPath: "/srv/repo", displayName: "repo" });
  assert.deepEqual(calls, [
    ["repo", "lease", undefined, { reuseExisting: true, serverPath: undefined }],
    ["repo", undefined, undefined, { reuseExisting: true, serverPath: "/srv/repo" }],
  ]);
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

test("a picked path is named after its folder", () => {
  assert.equal(folderName("/srv/repo/"), "repo");
  assert.equal(folderName("C:\\Code\\App"), "App");
  assert.equal(folderName("/"), "/");
});
