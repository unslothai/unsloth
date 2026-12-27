// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";

import type { PromptEntry } from "../src/features/chat/api/prompts-api.ts";
import type * as Saved from "../src/features/create/saved-prompts.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

installLocalStorageFake();
const settled = () => new Promise((resolve) => setTimeout(resolve, 5));

test("a list read around a save never drops the prompt being saved", async () => {
  const server: PromptEntry[] = [];
  let reads = 0;
  let finishSave = () => {};
  let finishRead = () => {};
  const { useSavedPrompts } = loadWithStubs<typeof Saved>(
    new URL("../src/features/create/saved-prompts.ts", import.meta.url),
    {
      zustand,
      "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "signed-out" },
      "@/features/chat/api/prompts-api": {
        listPromptEntries: async () => {
          reads += 1;
          const found = [...server];
          if (reads === 1) await new Promise<void>((resolve) => (finishRead = resolve));
          return found;
        },
        savePromptEntry: async (entry: PromptEntry) => {
          await new Promise<void>((resolve) => (finishSave = resolve));
          server.unshift(entry);
        },
      },
      "@/features/library/api": {},
      "@/features/library/audio-items": {},
      "@/features/library/store": { useLibraryStore: { getState: () => ({ items: [] }) } },
      "@/lib/toast": { toast: { error: () => undefined } },
      "./saved-prompt-list": { nameFor: (text: string) => text },
      "./wall-items": {},
    },
  );
  const { load, save } = useSavedPrompts.getState();
  const names = () => useSavedPrompts.getState().entries.map(({ name }) => name);
  const before = load();
  await settled();
  const saving = save("a fox", "image");
  const during = load();
  finishRead();
  await settled();
  assert.deepEqual(names(), ["a fox"]);
  finishSave();
  await Promise.all([saving, before, during]);
  assert.deepEqual(names(), ["a fox"]);
  assert.equal(useSavedPrompts.getState().loaded, true);
});
