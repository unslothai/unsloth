// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { typedName } from "../src/components/typed-name.ts";
import { withSpoken } from "../src/features/create/spoken-text.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { hasFavoriteImages, wallName, wallPrompt } = await import(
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
  // Without a prompt the file's own name stands in, never the new one.
  assert.equal(wallPrompt(item({ name: "Dusk", fileName: "a.png" })), "a");
  assert.equal(wallName(item({ name: "Dusk", fileName: "a" })), "Dusk");
});

test("Favorites shows for a starred picture only", () => {
  const items = [item(), item({ id: "video:b", name: "b.mp4" })];
  assert.equal(hasFavoriteImages(items, new Set()), false);
  assert.equal(hasFavoriteImages(items, new Set(["video:b"])), false);
  assert.equal(hasFavoriteImages(items, new Set(["image:a"])), true);
  assert.equal(
    hasFavoriteImages([item({ archived: true })], new Set(["image:a"])),
    false,
  );
});

test("spoken words follow what was typed", () => {
  assert.equal(withSpoken("", "a cat"), "a cat");
  assert.equal(withSpoken("a cat", "asleep"), "a cat asleep");
  assert.equal(withSpoken("a cat ", "asleep"), "a cat asleep");
});

test("every prompt bar has the round arrow, the microphone and Select model", () => {
  for (const path of [
    "features/images/images-page.tsx",
    "features/video/video-page.tsx",
  ]) {
    const page = readSrc(path);
    assert.match(page, /<RunArrow\b/, path);
    assert.match(page, /<DictateButton\b/, path);
    assert.match(
      page,
      /triggerLabel=\{[a-zA-Z]+ \? "Select model" : undefined\}/,
      path,
    );
  }
  const composer = readSrc("features/create/composer.tsx");
  assert.match(composer, /aui-composer-send/);
  assert.doesNotMatch(composer, /Clear the prompt/);
  // The chevron is the trigger's last part, and only Select model keeps it.
  assert.match(
    readSrc("features/create/create-layout.tsx"),
    /COMPOSER_MODEL =\s*"[^"]*\[&>span:last-child\]:hidden"/,
  );
  assert.match(
    readSrc("features/create/dictate-button.tsx"),
    /<MicIcon className="size-4\.5" \/>/,
  );
});

test("a name is changed in the open picture, not from the wall", () => {
  for (const path of [
    "components/gallery-item-menu.tsx",
    "features/create/wall-tile-menu.tsx",
    "features/create/media-wall.tsx",
  ])
    assert.doesNotMatch(readSrc(path), /rename/i, path);
  const title = readSrc("components/media-title.tsx");
  assert.match(title, /onDoubleClick=\{onRename && /);
  assert.match(
    title,
    /aria-label=\{t\("common\.rename"\)\}[\s\S]{0,120}onClick=\{\(\) => onEditing\(true\)\}/,
  );
});
