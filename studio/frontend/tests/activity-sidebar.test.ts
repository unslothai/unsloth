// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";
import { withoutFolderFiles } from "../src/features/chat/lib/chat-summary.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("the sidebar gives way to run settings, the side panel and a small window", () => {
  let taken = "";
  const store = (select: (s: object) => unknown) => select({ [taken]: true });
  const { useActivitySidebarFits } = loadWithStubs<{ useActivitySidebarFits: () => boolean }>(
    new URL("../src/features/chat/stores/activity-sidebar-store.ts", import.meta.url),
    {
      zustand: { create: () => () => null },
      "@/hooks/use-mobile": { useIsCompact: () => taken === "compact" },
      "@/features/browser": { useBrowserStore: store },
      "./chat-runtime-store": { useChatRuntimeStore: store },
    },
  );
  for (taken of ["", "compact", "settingsPanelOpen", "open"]) assert.equal(useActivitySidebarFits(), !taken, taken);
});

test("a person's own files are not outputs of the chat", () => {
  const file = (name: string, messageId: string | null, sessionId = "folder") => ({ messageId, sandbox: { name, sessionId } }) as ChatFile;
  const kept = [file("notes.md", null), file("made.csv", "m1"), file("plot.png", null, "chat")];
  assert.deepEqual(withoutFolderFiles([file("README.md", null), ...kept], "folder", new Set(["notes.md"])), kept);
});
