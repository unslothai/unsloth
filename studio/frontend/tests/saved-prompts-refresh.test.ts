// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";

import type { PromptEntry } from "../src/features/chat/api/prompts-api.ts";
import type * as Saved from "../src/features/create/saved-prompts.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { fireWindowEvent } = installLocalStorageFake();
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
          return entry;
        },
      },
      "@/features/library/api": {},
      "@/features/library/audio-items": {},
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

test("loading a full prompt reads it once and discards a save after sign-out", async () => {
  const item = { id: "image:a", media: { prompt: "a fox", promptCut: true } } as Parameters<typeof Saved.savePromptOf>[0];
  let reads = 0;
  const writes: string[] = [];
  const { useSavedPrompts, savePromptOf } = loadWithStubs<typeof Saved>(
    new URL("../src/features/create/saved-prompts.ts", import.meta.url),
    {
      zustand,
      "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "signed-out" },
      "@/features/chat/api/prompts-api": {
        listPromptEntries: async () => [],
        savePromptEntry: async (entry: PromptEntry) => {
          writes.push(entry.text);
          return { ...entry, promptKey: "full" };
        },
      },
      "@/features/library/api": {
        fullPrompt: async ({ id }: typeof item) => {
          reads++;
          if (id !== item.id) throw new Error("Item not found");
          return "a fox in snow";
        },
      },
      "@/features/library/audio-items": {},
      "@/lib/toast": { toast: Object.assign(() => {}, { error: () => {} }) },
      "./saved-prompt-list": { nameFor: String, savedAs: () => undefined },
      "./wall-items": { wallMedia: () => "image" },
    },
  );
  const { save, load } = useSavedPrompts.getState();
  await load();
  const pending = [save("a fox", "image", item), savePromptOf(item)];
  fireWindowEvent("signed-out", {});
  await Promise.all(pending);
  assert.deepEqual(writes, []);
  assert.deepEqual(useSavedPrompts.getState().entries, []);
  reads = 0;
  await savePromptOf(item);
  assert.equal(reads, 1);
  assert.deepEqual(writes, ["a fox in snow"]);
  const saved = useSavedPrompts.getState().entries;
  assert.equal(saved[0].promptKey, "full");
  assert.equal(await save("a fox", "image", { ...item, id: "image:gone" }), false);
  assert.deepEqual(useSavedPrompts.getState().entries, saved);
  assert.deepEqual(writes, ["a fox in snow"]);
});
