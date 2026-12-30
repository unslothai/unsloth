// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import type { PromptEntry } from "../src/features/chat/api/prompts-api.ts";
import type { LibraryItem } from "../src/features/library/api.ts";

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

test("a long prompt saved whole is known by its shortened tile", () => {
  const whole = `Line one.\n\n${"word ".repeat(200)}`;
  const listed = [...whole.trim().split(/\s+/).join(" ")]
    .slice(0, 500)
    .join("");
  const saved = entry("long", { text: whole });
  assert.equal(savedAs([saved], listed)?.id, "long");
  assert.equal(pictureOf(saved, [item("image:a", listed)])?.id, "image:a");
});

test("of two prompts that look the same in the list, the bookmark is that of the picture", () => {
  const start = "word ".repeat(150);
  const listed = start.slice(0, 499);
  const entries = [
    entry("one", { text: `${start}one`, itemId: "image:a" }),
    entry("two", { text: `${start}two`, itemId: "image:b" }),
  ];
  assert.equal(savedAs(entries, listed, "image:b")?.id, "two");
  assert.equal(savedAs(entries, listed, "image:a")?.id, "one");
  assert.equal(savedAs(entries, listed, "image:c")?.id, "one");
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
