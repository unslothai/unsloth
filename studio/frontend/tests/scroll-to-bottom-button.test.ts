// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The .tsx cannot be imported by node type stripping, so its shape is pinned from source.

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { useChatPreferencesStore } = await import(
  "../src/features/chat/stores/chat-preferences-store.ts"
);
const { SETTINGS_SEARCH_INDEX } = await import(
  "../src/features/settings/settings-search.ts"
);

const BUTTON = readSrc("components/assistant-ui/thread-scroll-to-bottom.tsx");
const STORE = readSrc("features/chat/stores/chat-preferences-store.ts");

function button(): string {
  const start = BUTTON.indexOf("const ThreadScrollToBottom: FC");
  assert.notEqual(
    start,
    -1,
    "ThreadScrollToBottom is gone; this test needs rewriting",
  );
  return BUTTON.slice(start, BUTTON.indexOf("\n};", start));
}

test("the button always shows once you scroll up; there is no setting to turn it off", () => {
  const source = button();
  assert.doesNotMatch(source, /showScrollToBottomButton/);
  // Unmounting would read as a content change to the autoscroll observer.
  assert.match(source, /isAtBottom && "invisible pointer-events-none"/);
  assert.doesNotMatch(STORE, /showScrollToBottomButton/);
  assert.equal(
    "showScrollToBottomButton" in useChatPreferencesStore.getInitialState(),
    false,
  );
});

test("a smaller button with a larger arrow, lifted off the dark background", () => {
  const source = button();
  assert.match(source, /p-0 size-\[calc\(28px\*var\(--ui-space-scale,1\)\)\]/);
  assert.match(
    BUTTON,
    /ICON_SIZE = "size-\[calc\(var\(--ui-icon-size\)\*1\.125\)\]"/,
  );
  assert.equal(source.match(/ICON_SIZE/g)?.length, 2);
  assert.match(source, /dark:bg-muted dark:hover:bg-accent/);
  assert.doesNotMatch(source, /dark:bg-background/);
});

test("the button never selects the message list, so a streamed token does not render it", () => {
  const selectors = button().match(/useAuiState\([\s\S]*?\);/g) ?? [];
  assert.equal(selectors.length, 4);
  for (const selector of selectors) {
    assert.match(
      selector,
      /isRunning|newReplies\(|threadListItem\.(id|remoteId)/,
    );
  }
});

test("replies are watched again when a long chat mounts their rows anew", () => {
  assert.match(BUTTON, /const unsubscribe = subscribeMountedRows\(watch\);/);
  assert.match(BUTTON, /unsubscribe\(\);\s*observer\.disconnect\(\);/);
});

test("Chat settings no longer offer the switch", () => {
  const tab = readSrc("features/settings/tabs/chat-tab.tsx");
  assert.doesNotMatch(tab, /scrollToBottomButton/);
  assert.ok(
    !SETTINGS_SEARCH_INDEX.chat.some((key) => key.includes("scrollToBottom")),
  );
});
