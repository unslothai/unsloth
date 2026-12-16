// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  closeChatSplit,
  openChatInSplit,
  splitThreadId,
  useChatSplitStore,
} from "../src/features/chat/stores/chat-split-store.ts";

test("opening, replacing and closing the split pane", () => {
  closeChatSplit();
  assert.equal(splitThreadId(), null);
  openChatInSplit({ threadId: "t1", projectId: null, title: "First" });
  assert.equal(splitThreadId(), "t1");
  openChatInSplit({ threadId: "t2", projectId: "p1", title: "Second" });
  assert.deepEqual(useChatSplitStore.getState().split, {
    threadId: "t2",
    projectId: "p1",
    title: "Second",
  });
  closeChatSplit();
  assert.equal(useChatSplitStore.getState().split, null);
});

test("the drag flag only notifies on a change", () => {
  const store = useChatSplitStore;
  store.getState().setDragging(false);
  let calls = 0;
  const stop = store.subscribe(() => {
    calls += 1;
  });
  store.getState().setDragging(true);
  store.getState().setDragging(true);
  store.getState().setDragging(false);
  stop();
  assert.equal(calls, 2);
});

test("the split pane's runtime leaves the store-wide syncs to the main view", async () => {
  const { readSrcAsync } = await import("./helpers/kit.ts");
  const provider = await readSrcAsync("features/chat/runtime-provider.tsx");
  // A second ThreadScopedSettingsSync would reset or pair the focused chat's settings twice.
  assert.match(
    provider,
    /\{splitPane \? null : \(\s*<>\s*<ThreadScopedSettingsSync/,
  );
  const pane = await readSrcAsync("features/chat/split-chat-pane.tsx");
  assert.match(pane, /splitPane=\{true\}/);
  assert.match(pane, /syncActiveThreadId=\{false\}/);
});

test("the base view is wrapped by an element that is always rendered", async () => {
  const { readSrcAsync } = await import("./helpers/kit.ts");
  const page = await readSrcAsync("features/chat/chat-page.tsx");
  // Wrapping only while split would remount the base runtime and cancel its reply (#8908).
  assert.match(page, /data-chat-split-root=""[\s\S]{0,200}: "contents"/);
  assert.doesNotMatch(page, /\{splitShown \? \(\s*<div[^>]*data-chat-split-root/);
});

test("only saved single chats can be dropped into the split", async () => {
  const { readSrcAsync } = await import("./helpers/kit.ts");
  const sidebar = await readSrcAsync("components/app-sidebar.tsx");
  assert.match(sidebar, /splittable: item\.type === "single"/);
  const drag = await readSrcAsync("features/chat/hooks/use-sidebar-drag.ts");
  assert.match(drag, /dragged\.kind !== "chat" \|\| !dragged\.splittable/);
});
