// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { statSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";

import type { MediaSort } from "../src/features/create/wall-sort.ts";
import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { NEWEST_FIRST, inOrder, isNewestFirst, sizeOf, sortedBy } = await import(
  "../src/features/create/wall-sort.ts"
);

const files = [
  { name: "Part 10", size: 5 },
  { name: "part 9", size: 20 },
  { name: "Apple", size: 5 },
];
const sorted = (sort: MediaSort) =>
  inOrder(files, sort, ({ name }) => name, ({ size }) => size).map(({ name }) => name);

test("the first order is the one the list came in, also upside down", () => {
  assert.ok(isNewestFirst(NEWEST_FIRST));
  assert.deepEqual(sorted(NEWEST_FIRST), ["Part 10", "part 9", "Apple"]);
  assert.deepEqual(sorted({ by: "updated", ascending: true }), ["Apple", "part 9", "Part 10"]);
});

test("names count their numbers and ignore capitals; equal sizes keep their order", () => {
  assert.deepEqual(sorted({ by: "name", ascending: true }), ["Apple", "part 9", "Part 10"]);
  assert.deepEqual(sorted({ by: "size", ascending: false }), ["part 9", "Part 10", "Apple"]);
  assert.deepEqual(sorted({ by: "size", ascending: true }), ["Part 10", "Apple", "part 9"]);
});

test("a name starts at A, the rest at the newest or the largest; the same one keeps its way", () => {
  assert.deepEqual(sortedBy(NEWEST_FIRST, "name"), { by: "name", ascending: true });
  assert.deepEqual(sortedBy({ by: "name", ascending: true }, "size"), { by: "size", ascending: false });
  const down = { by: "name", ascending: false } as const;
  assert.equal(sortedBy(down, "name"), down);
});

test("a file without a size counts as nothing", () => {
  assert.equal(sizeOf([{ sizeBytes: 3 }, { sizeBytes: null }, {}]), 3);
});

test("versions are stacked before they are sorted, and only the first order can be dragged", () => {
  assert.match(readSrc("features/create/use-wall-stacks.ts"), /inOrder\(\s*wallStacks\(/);
  assert.match(readSrc("features/create/media-wall.tsx"), /\(\) => inOwnOrder && new Set\(order\.map\(wallMedia\)\)\.size === 1/);
});

test("the examples are sorted as your own pictures are, by the true size of their files", () => {
  assert.match(readSrc("features/create/media-wall.tsx"), /inOrder\(some, sort, \(\{ name \}\) => name, \(\{ bytes \}\) => bytes\)/);
  const index = readSrc("features/images/examples/index.ts");
  const files = Object.fromEntries([...index.matchAll(/import (\w+) from "\.\/([\w-]+\.webp)"/g)].map(([, name, file]) => [name, file]));
  const said = [...index.matchAll(/\n {4}src: (\w+),\n {4}size: [^\n]+\n {4}bytes: ([\d_]+),/g)];
  assert.ok(said.length > 5);
  for (const [, name, bytes] of said)
    assert.equal(statSync(new URL(`../src/features/images/examples/${files[name]}`, import.meta.url)).size, Number(bytes.replaceAll("_", "")), name);
});

const source = readSrc("features/create/single-stage.tsx");
const cut = source.slice(source.indexOf("const holds ="), source.indexOf("export function SingleMedia("));
const { stripTypeScriptTypes } = await import("node:module");
const { besideTheGone, singleLine, singleSubject } = new Function(
  "exampleKey",
  `${stripTypeScriptTypes(cut).replace(/export /g, "")}; return { besideTheGone, singleLine, singleSubject };`,
)(({ id }: { id: string }) => `example:${id}:0`);

const item = (id: string, createdAt: number) => ({ id, createdAt });
const stack = (...versions: ReturnType<typeof item>[]) => ({ item: versions[0], versions });
const entries = {
  pending: [] as { id: string }[],
  stacks: [stack(item("a", 1)), stack(item("b2", 5), item("b1", 2)), stack(item("c", 3))],
  examples: [] as { id: string }[],
};

test("one picture: the one asked for, else the one being made, else the newest", () => {
  assert.equal(singleSubject(entries, "b1"), "b1");
  assert.equal(singleSubject(entries, null), "b2");
  assert.equal(singleSubject(entries, "gone"), "b2");
  const running = { ...entries, pending: [{ id: "run" }] };
  assert.equal(singleSubject(running, null), "run");
  assert.equal(singleSubject(running, "c"), "c");
  assert.equal(singleSubject({ ...entries, stacks: [], examples: [{ id: "x" }] }, null), "example:x:0");
  assert.equal(singleSubject({ pending: [], stacks: [], examples: [] }, null), null);
});

test("the arrow keys go through the versions of the open one only", () => {
  assert.deepEqual(singleLine(entries, "a"), ["a", "b2", "c"]);
  assert.deepEqual(singleLine(entries, "b1"), ["a", "b2", "b1", "c"]);
});

test("after a deleted one comes the next, or the one before it at the end", () => {
  const line = ["a", "b", "c", "d"];
  assert.equal(besideTheGone(entries, { id: "b", line }), "c");
  assert.equal(besideTheGone(entries, { id: "d", line }), "c");
  assert.equal(besideTheGone(entries, { id: "a", line }), null);
  assert.equal(besideTheGone(entries, null), null);
});

test("the page and its player are in the middle of what the tools leave free", () => {
  const page = readSrc("features/audio/simple/simple-page.tsx");
  assert.equal(page.match(/\[var\(--rail-end,0px\)\]/g)?.length, 2);
  assert.doesNotMatch(page, /paddingRight/);
});

test("Song takes the words along as lyrics, and Podcast opens the page for a conversation", () => {
  const page = readSrc("features/audio/audio-page.tsx");
  assert.match(page, /songWords\.sing\(words\)/);
  assert.match(page, /onPodcast=\{\(\) => setStoryOpen\("podcast"\)\}/);
  assert.match(page, /setPrompt\(before, "music"\)/);
});

test("Favorites opens on the page it is asked from, with every kind and a choice of one", () => {
  const layout = readSrc("features/create/create-layout.tsx");
  assert.match(layout, /if \(!page \|\| page\.value === kind\) onAgain\(\)/);
  for (const name of ["All favorites", "Images", "Videos", "Audio"])
    assert.match(layout, new RegExp(`"${name}"`), name);
  assert.doesNotMatch(layout, /Include video/);
  assert.match(readSrc("features/create/use-wall-stacks.ts"), /tab \? s\.favoriteKind : page/);
  for (const page of ["audio/audio-page.tsx", "video/video-page.tsx"])
    assert.match(readSrc(`features/${page}`), /onExample=\{takeExample\}/, page);
});
