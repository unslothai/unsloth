// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import type { PromptEntry } from "../src/features/chat/api/prompts-api.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import type * as Saved from "../src/features/create/saved-prompts.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { pictureOf, savedAs } = await import(
  "../src/features/create/saved-prompt-list.ts"
);

const entry = (id: string, extra: Partial<PromptEntry> = {}): PromptEntry => ({
  id,
  name: id,
  text: `${id} text`,
  createdAt: 0,
  updatedAt: 0,
  ...extra,
});
const item = (id: string, prompt: string, extra: Partial<LibraryItem> = {}) =>
  ({
    id,
    name: id,
    createdAt: 0,
    archived: false,
    media: { prompt },
    ...extra,
  }) as LibraryItem;

test("a prompt is saved once, whatever space is around it", () => {
  const entries = [entry("a", { text: "a red fox" })];
  assert.equal(savedAs(entries, " a red fox\n")?.id, "a");
  assert.equal(savedAs(entries, "a red"), undefined);
  assert.equal(savedAs([entry("b", { text: "" })], "  "), undefined);
});

test("a shortened tile and its picture match the whole saved prompt", () => {
  const whole = `Line one.\n\n${"word ".repeat(200)}`;
  const listed = whole.trim().replace(/\s+/g, " ").slice(0, 500);
  const saved = entry("long", { text: whole, promptKey: "red" });
  const tile = (id: string, createdAt: number, promptKey?: string) =>
    item(id, listed, {
      createdAt,
      media: { prompt: listed, promptCut: true, promptKey } as LibraryItem["media"],
    });
  const red = tile("image:a", 1, "red");
  const yellow = tile("image:b", 2, "yellow");
  const unknown = tile("image:c", 3);
  assert.equal(savedAs([saved], listed, red), saved);
  assert.equal(savedAs([saved], listed, yellow), undefined);
  assert.equal(savedAs([saved], listed, unknown), undefined);
  assert.equal(savedAs([saved], listed), undefined);
  assert.equal(savedAs([saved], whole.replace(/\s+/g, " ")), saved);
  assert.equal(pictureOf(saved, [red, yellow, unknown]), red);
});

test("a saved prompt shows the picture it came from, or the latest made with it", () => {
  const items = [
    item("image:old", "a fox", { createdAt: 1 }),
    item("image:new", "a fox", { createdAt: 2 }),
    item("image:gone", "a fox", { createdAt: 3, archived: true }),
  ];
  const saved = entry("a", { text: "a fox", itemId: "image:old" });
  assert.equal(pictureOf(saved, items)?.id, "image:old");
  assert.equal(
    pictureOf({ ...saved, itemId: "image:deleted" }, items)?.id,
    "image:new",
  );
  assert.equal(pictureOf(entry("b", { text: "a cat" }), items), undefined);
});

test("long prompts that only start the same are two prompts", () => {
  const start = "word ".repeat(150);
  const entries = [entry("one", { text: `${start}one` })];
  assert.equal(savedAs(entries, `${start}two`), undefined);
  assert.equal(savedAs(entries, `${start}one`)?.id, "one");
});

test("a complete 499 or 500 character prompt never removes a longer bookmark", () => {
  for (const prefix of ["x".repeat(499), "x".repeat(500)]) {
    const saved = entry("long", { text: `${prefix} red` });
    assert.equal(savedAs([saved], prefix), undefined);
    assert.equal(savedAs([saved], `${prefix} blue`), undefined);
    assert.equal(savedAs([saved], `${prefix} red`), saved);
  }
});

test("a named Saved row removes itself, not the first entry with the same words", async () => {
  const newer = entry("single", { text: "NORTH STAR" });
  const older = entry("stacked", { text: "NORTH\nSTAR" });
  const removed: string[] = [];
  const state = {
    entries: [newer, older],
    remove: async (row: PromptEntry) => { removed.push(row.id); },
  };
  const { useSavedPrompt } = loadWithStubs<typeof Saved>(
    new URL("../src/features/create/saved-prompts.ts", import.meta.url),
    {
      zustand: {
        create: () => Object.assign(
          (pick: (s: typeof state) => unknown) => pick(state),
          { getState: () => state },
        ),
      },
      "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: "signed-out" },
      "@/features/chat/api/prompts-api": {},
      "@/features/library/api": {},
      "@/features/library/audio-items": {},
      "@/lib/toast": {},
      "./saved-prompt-list": { savedAs },
      "./wall-items": {},
    },
  );
  await useSavedPrompt(older.text, undefined, older).toggle("image");
  await useSavedPrompt(older.text).toggle("image"); // text-only button still matches by words
  assert.deepEqual(removed, ["stacked", "single"]);
});
