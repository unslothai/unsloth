// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import type { PromptEntry } from "../src/features/chat/api/prompts-api.ts";
import type { LibraryItem } from "../src/features/library/api.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { nameFor, pictureOf, savedAs, savedFor } = await import(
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

test("a prompt nobody named is called by how it starts, cut between words", () => {
  assert.equal(nameFor("  a red\n fox "), "a red fox");
  const long = nameFor(
    "a quiet harbour town at blue hour with coloured houses mirrored in still water",
  );
  assert.ok(long.length <= 61 && long.endsWith("…"));
  assert.doesNotMatch(long, /\s…$/);
  assert.equal(nameFor("x".repeat(80)).length, 61);
});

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

test("the page's own prompts come first, and a search looks at names and words", () => {
  const entries = [
    entry("chat"),
    entry("fox", { kind: "image" }),
    entry("song", { kind: "music", text: "slow piano" }),
  ];
  const ids = (list: PromptEntry[]) => list.map(({ id }) => id);
  const all = savedFor(entries, "image", "");
  assert.deepEqual(
    [ids(all.own), ids(all.others)],
    [["fox"], ["chat", "song"]],
  );
  const found = savedFor(entries, "image", "PIANO");
  assert.deepEqual([ids(found.own), ids(found.others)], [[], ["song"]]);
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
