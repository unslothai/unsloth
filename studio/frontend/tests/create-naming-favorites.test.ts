// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { typedName } from "../src/components/typed-name.ts";
import type { LibraryItem } from "../src/features/library/api.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { wallName, wallPrompt } = await import(
  "../src/features/create/wall-items.ts"
);

const item = (extra: Partial<LibraryItem> = {}) =>
  ({
    id: "image:a",
    name: "a.png",
    source: "generated",
    archived: false,
    createdAt: 0,
    ...extra,
  }) as LibraryItem;

test("an empty or unchanged name keeps the old one", () => {
  assert.equal(typedName("  Harbour at dusk ", "a.png"), "Harbour at dusk");
  for (const value of ["", "   ", "a.png", ".png", ".PNG"])
    assert.equal(typedName(value, "a.png"), null, JSON.stringify(value));
});

test("a renamed picture shows its name and keeps its prompt", () => {
  const media = { prompt: "a harbour" } as LibraryItem["media"];
  assert.equal(wallName(item({ fileName: "a.png", media })), "a harbour");
  const renamed = item({ name: "Dusk.png", fileName: "a.png", media });
  assert.equal(wallName(renamed), "Dusk");
  assert.equal(wallPrompt(renamed), "a harbour");
  assert.equal(wallPrompt(item({ name: "Dusk", fileName: "a.png" })), "a");
  assert.equal(wallName(item({ name: "Dusk", fileName: "a" })), "Dusk");
});
