// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createStore as create } from "zustand/vanilla";

import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";
import { withoutFolderFiles } from "../src/features/chat/lib/chat-summary.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("Activity and Run settings swap in one place, and Activity waits out the side panel", () => {
  const read = <T extends object>(store: { getState: () => T }) =>
    Object.assign((select: (state: T) => unknown) => select(store.getState()), store);
  const settings = create<object>((set) => ({
    settingsPanelOpen: false,
    setSettingsPanelOpen: (settingsPanelOpen: boolean) => set({ settingsPanelOpen }),
  }));
  const panel = create(() => ({ open: false }));
  const side = loadWithStubs<{ showActivitySidebar: (page: string) => void; useActivitySidebarShown: () => boolean }>(
    new URL("../src/features/chat/stores/activity-sidebar-store.ts", import.meta.url),
    {
      zustand: { create: (init: () => object) => read(create(init)) },
      "@/hooks/use-mobile": { useIsCompact: () => false },
      "@/features/browser": { useBrowserStore: read(panel) },
      "./chat-runtime-store": { useChatRuntimeStore: read(settings) },
    },
  );
  side.showActivitySidebar("summary");
  assert.equal(side.useActivitySidebarShown(), true);
  panel.setState({ open: true });
  assert.equal(side.useActivitySidebarShown(), false);
  panel.setState({ open: false });
  assert.equal(side.useActivitySidebarShown(), true);
  settings.setState({ settingsPanelOpen: true });
  settings.setState({ settingsPanelOpen: false });
  assert.equal(side.useActivitySidebarShown(), false);
});

test("a person's own files are not outputs of the chat", () => {
  const file = (name: string, messageId: string | null, sessionId = "folder") => ({ messageId, sandbox: { name, sessionId } }) as ChatFile;
  const kept = [file("notes.md", null), file("made.csv", "m1"), file("plot.png", null, "chat")];
  assert.deepEqual(withoutFolderFiles([file("README.md", null), ...kept], "folder", new Set(["notes.md"])), kept);
});
