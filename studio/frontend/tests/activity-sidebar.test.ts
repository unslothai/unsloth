// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createStore as create } from "zustand/vanilla";

import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";
import { withoutFolderFiles } from "../src/features/chat/lib/chat-summary.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function sidebars() {
  const settings = create<{ settingsPanelOpen: boolean; setSettingsPanelOpen: (open: boolean) => void }>((set) => ({
    settingsPanelOpen: false,
    setSettingsPanelOpen: (settingsPanelOpen) => set({ settingsPanelOpen }),
  }));
  const panel = create(() => ({ open: false }));
  const read = <T extends object>(store: { getState: () => T }) =>
    Object.assign((select: (state: T) => unknown) => select(store.getState()), store);
  let compact = false;
  const store = loadWithStubs<{
    useActivitySidebar: { getState: () => { open: boolean; page: string } };
    showActivitySidebar: (page: string) => void;
    useActivitySidebarFits: () => boolean;
    useActivitySidebarShown: () => boolean;
  }>(new URL("../src/features/chat/stores/activity-sidebar-store.ts", import.meta.url), {
    zustand: { create: (init: () => object) => read(create(init)) },
    "@/hooks/use-mobile": { useIsCompact: () => compact },
    "@/features/browser": { useBrowserStore: read(panel) },
    "./chat-runtime-store": { useChatRuntimeStore: read(settings) },
  });
  return { ...store, panel, setCompact: (next: boolean) => { compact = next; }, openSettings: settings.getState().setSettingsPanelOpen, settingsOpen: () => settings.getState().settingsPanelOpen };
}

test("Activity and Run settings swap in one place, and closing either leaves it empty", () => {
  const side = sidebars();
  side.showActivitySidebar("summary");
  assert.equal(side.useActivitySidebarShown(), true);
  side.openSettings(true);
  assert.equal(side.useActivitySidebarShown(), false);
  side.showActivitySidebar("files");
  assert.deepEqual([side.useActivitySidebarShown(), side.settingsOpen(), side.useActivitySidebar.getState().page], [true, false, "files"]);
  side.openSettings(true);
  side.openSettings(false);
  assert.equal(side.useActivitySidebarShown(), false);
});

test("Activity floats in a small window and beside the panel, and is back once the panel closes", () => {
  const side = sidebars();
  side.showActivitySidebar("summary");
  side.panel.setState({ open: true });
  assert.deepEqual([side.useActivitySidebarFits(), side.useActivitySidebarShown()], [false, false]);
  side.openSettings(true);
  side.openSettings(false);
  side.panel.setState({ open: false });
  assert.equal(side.useActivitySidebarShown(), true);
  side.setCompact(true);
  assert.equal(side.useActivitySidebarFits(), false);
});

test("a person's own files are not outputs of the chat", () => {
  const file = (name: string, messageId: string | null, sessionId = "folder") => ({ messageId, sandbox: { name, sessionId } }) as ChatFile;
  const kept = [file("notes.md", null), file("made.csv", "m1"), file("plot.png", null, "chat")];
  assert.deepEqual(withoutFolderFiles([file("README.md", null), ...kept], "folder", new Set(["notes.md"])), kept);
});
