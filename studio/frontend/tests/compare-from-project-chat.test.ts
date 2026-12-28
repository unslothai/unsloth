// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

function between(source: string, from: string, to: string): string {
  const start = source.indexOf(from);
  const end = source.indexOf(to, start);
  assert.ok(start >= 0 && end > start, `${from} .. ${to}`);
  return stripTypeScriptTypes(source.slice(start, end));
}

const startCompare = between(
  readSrc("components/assistant-ui/thread.tsx"),
  "const store = useChatRuntimeStore.getState();\n    store.setActiveThreadId(null);",
  "}, [navigate, projectId]);",
);
const resolveProjectId = between(
  readSrc("features/chat/chat-page.tsx"),
  "async function resolveProjectId(): Promise<void> {\n      if (search.project)",
  "void resolveProjectId();",
);

async function compareFromComposer(activeProjectId: string | null) {
  const state = {
    activeProjectId,
    activeThreadId: "chat-1" as string | null,
    setActiveThreadId: (id: string | null) => {
      state.activeThreadId = id;
    },
    setContextUsage: () => {},
    setActiveProjectId: (id: string | null) => {
      state.activeProjectId = id;
    },
  };
  const store = { getState: () => state };
  let search: Record<string, string> = {};
  new Function("useChatRuntimeStore", "projectId", "navigate", startCompare)(
    store,
    activeProjectId,
    (target: { search: Record<string, string> }) => {
      search = target.search;
    },
  );
  let viewProjectId: string | null = "unset";
  const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
  await new AsyncFunction(
    "search",
    "useChatRuntimeStore",
    "setCurrentProjectId",
    "listStoredChatThreads",
    "getStoredChatThread",
    "canceled",
    `${resolveProjectId}\nawait resolveProjectId();`,
  )(
    search,
    store,
    (id: string | null) => {
      viewProjectId = id;
    },
    async () => [],
    async () => null,
    false,
  );
  return { search, viewProjectId, activeProjectId: state.activeProjectId };
}

test("a Compare started from a project chat stays in that project", async () => {
  const result = await compareFromComposer("project-a");
  assert.equal(result.search.project, "project-a");
  assert.ok(result.search.compare);
  assert.equal(result.viewProjectId, "project-a");
  assert.equal(result.activeProjectId, "project-a");
});

test("a Compare started outside a project stays outside", async () => {
  const result = await compareFromComposer(null);
  assert.equal("project" in result.search, false);
  assert.equal(result.viewProjectId, null);
  assert.equal(result.activeProjectId, null);
});
