// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ChatFile } from "../src/features/chat/lib/chat-files.ts";
import { summaryOutputs } from "../src/features/chat/lib/chat-summary.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("the sidebar gives way to run settings, the side panel and a small window", () => {
  const now = { compact: false, settings: false, panel: false };
  const { useActivitySidebarFits } = loadWithStubs<{
    useActivitySidebarFits: () => boolean;
  }>(
    new URL(
      "../src/features/chat/stores/activity-sidebar-store.ts",
      import.meta.url,
    ),
    {
      zustand: { create: () => () => null },
      "@/hooks/use-mobile": { useIsCompact: () => now.compact },
      "@/features/browser": {
        useBrowserStore: (select: (s: object) => unknown) =>
          select({ open: now.panel }),
      },
      "./chat-runtime-store": {
        useChatRuntimeStore: (select: (s: object) => unknown) =>
          select({ settingsPanelOpen: now.settings }),
      },
    },
  );
  assert.equal(useActivitySidebarFits(), true);
  for (const key of ["compact", "settings", "panel"] as const) {
    now[key] = true;
    assert.equal(useActivitySidebarFits(), false, key);
    now[key] = false;
  }
});

test("a person's own files are not outputs of the chat", () => {
  const file = (name: string, messageId: string | null) =>
    ({
      id: name,
      name,
      kind: "file",
      messageId,
      prompt: null,
      sandbox: { sessionId: "s", name },
    }) as ChatFile;
  const files = [
    file("README.md", null),
    file("notes.md", null),
    file("made.csv", "m1"),
  ];
  const names = (changed?: Set<string>) =>
    summaryOutputs(files, changed).map(({ name }) => name);
  assert.deepEqual(names(), ["made.csv", "README.md", "notes.md"]);
  assert.deepEqual(names(new Set(["notes.md"])), ["made.csv", "notes.md"]);
});
