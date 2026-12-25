// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import type * as Projects from "../src/features/chat/hooks/use-chat-projects.ts";

test("a dropped project list can be retried across views without losing cached rows", async (t) => {
  const previous = globalThis.window;
  Object.assign(globalThis, { window: new EventTarget() });
  const failure = Object.assign(new Error("offline"), { unslothTransportFailure: true });
  let calls = 0;
  let mounted = false;
  let index = 0;
  const state: boolean[] = [];
  const { useChatProjects } = loadWithStubs<typeof Projects>(
    new URL("../src/features/chat/hooks/use-chat-projects.ts", import.meta.url),
    {
      react: {
        useSyncExternalStore: (_: unknown, read: () => unknown) => read(),
        useState(initial: boolean) {
          const slot = index++;
          return [state[slot] ??= initial, (value: boolean) => { state[slot] = value; }];
        },
        useEffect: (mount: () => () => void) => {
          if (!mounted) t.after(mount());
        },
      },
      "@/components/assistant-ui/sandbox-files": {},
      "../api/chat-api": { CHAT_PROJECTS_UPDATED_EVENT: "projects", CHAT_HISTORY_UPDATED_EVENT: "history" },
      "../utils/chat-history-storage": {
        isExpectedBackgroundChatStorageError: (error: unknown) => error === failure,
        async listStoredChatProjects() {
          if (++calls !== 2) throw failure;
          return [{ id: "p", lastActivityAt: 42 }];
        },
      },
      "../stores/bookmarked-turns-store": {},
      "../utils/moved-files-toast": {},
      "../utils/offer-kept-sandbox-files": {},
      "./use-sidebar-row-pages": {},
    },
  );
  function render() {
    index = 0;
    const views = [useChatProjects(), useChatProjects()];
    mounted = true;
    return views;
  }
  assert.ok(render().every((v) => v.isLoading));
  t.after(() => { globalThis.window = previous; });
  await setImmediate();
  const failed = render();
  assert.equal(calls, 1);
  assert.deepEqual(failed.map((v) => v.loadFailed), [true, true]);
  assert.ok(failed.every((v) => v.hasLoaded && !v.isLoading));
  failed[0].retryProjects();
  await setImmediate();
  assert.deepEqual(render().map((v) => [v.loadFailed, v.projects[0]?.id]), [[false, "p"], [false, "p"]]);
  window.dispatchEvent(new Event("projects"));
  await setImmediate();
  assert.equal(calls, 3);
  assert.equal(render()[0].projects[0]?.id, "p");
});
