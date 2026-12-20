// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: stub the remote payload guard and target reader used by the count path.

import assert from "node:assert/strict";
import test from "node:test";

import * as messageOrder from "../src/features/chat/utils/message-order.ts";
import * as contextUsageReasoning from "../src/features/chat/utils/context-usage-reasoning.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type RefreshModule = {
  refreshContextUsage: (options?: { invalidate?: boolean }) => Promise<void>;
};

test("a prompt setting change clears local usage even during a run", async () => {
  const cleared: unknown[] = [];
  const state = {
    activeThreadId: "thread-1",
    contextUsage: { totalTokens: 42 },
    loadedContextLength: 4096,
    modelLoading: false,
    models: [],
    params: { checkpoint: "local-model" },
    runningByThreadId: { "thread-1": true },
    setContextUsage: (usage: unknown) => cleared.push(usage),
  };
  const refreshModule = loadWithStubs<RefreshModule>(
    new URL(
      "../src/features/chat/utils/refresh-context-usage.ts",
      import.meta.url,
    ),
    {
      "@/lib/api-base": { getApiTarget: () => ({ kind: "local", port: 0 }) },
      "../api/chat-adapter": {
        applyRemoteChatToolPolicy: (payload: Record<string, unknown>) => payload,
      },
      "../api/chat-api": {},
      "../api/mcp-server-mutation-tracker": {},
      "../external-providers": {
        isExternalModelId: () => false,
      },
      "../stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => state },
      },
      "./message-order": messageOrder,
      "./branch-head": { savedBranchHead: () => undefined },
      "./context-usage-reasoning": contextUsageReasoning,
      "./chat-history-storage": {},
    },
  );

  await refreshModule.refreshContextUsage({ invalidate: true });

  assert.deepEqual(cleared, [null]);
});

test("a prompt setting change leaves external usage intact", async () => {
  const cleared: unknown[] = [];
  const state = {
    activeThreadId: "thread-1",
    contextUsage: { totalTokens: 42 },
    loadedContextLength: 4096,
    modelLoading: false,
    models: [],
    params: { checkpoint: "external:model" },
    runningByThreadId: {},
    setContextUsage: (usage: unknown) => cleared.push(usage),
  };
  const refreshModule = loadWithStubs<RefreshModule>(
    new URL(
      "../src/features/chat/utils/refresh-context-usage.ts",
      import.meta.url,
    ),
    {
      "@/lib/api-base": { getApiTarget: () => ({ kind: "local", port: 0 }) },
      "../api/chat-adapter": {
        applyRemoteChatToolPolicy: (payload: Record<string, unknown>) => payload,
      },
      "../api/chat-api": {},
      "../api/mcp-server-mutation-tracker": {},
      "../external-providers": {
        isExternalModelId: () => true,
      },
      "../stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => state },
      },
      "./message-order": messageOrder,
      "./branch-head": { savedBranchHead: () => undefined },
      "./context-usage-reasoning": contextUsageReasoning,
      "./chat-history-storage": {},
    },
  );

  await refreshModule.refreshContextUsage({ invalidate: true });

  assert.deepEqual(cleared, []);
});
