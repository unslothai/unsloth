// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type Pick = (slot: string | null, source: unknown, take: (url: string) => void) => Promise<void>;
type Hook = { busy: boolean; slots: string[]; note: string | null; pick: Pick; drop: (slot?: string) => void };

function arriving() {
  const cells: unknown[] = [];
  let at = 0;
  const reads = new Map<string, (url: string | null) => void>();
  const read = (name: string) => new Promise<string | null>((resolve) => reads.set(name, resolve));
  const { useArrivingPictures, arrivingNote } = loadWithStubs<{
    useArrivingPictures: () => Hook;
    arrivingNote: (slots: string[]) => string | null;
  }>(new URL("../src/features/video/arriving-pictures.ts", import.meta.url), {
    react: {
      useState: (initial: unknown) => {
        const i = at++;
        if (!(i in cells)) cells[i] = initial;
        return [cells[i], (v: unknown) => (cells[i] = typeof v === "function" ? v(cells[i]) : v)];
      },
      useRef: (initial: unknown) => {
        const i = at++;
        return (cells[i] ??= { current: initial });
      },
      useCallback: (fn: unknown) => fn,
      useEffect: () => {},
    },
    "@/features/create": { readPicture: (file: File) => read(file.name) },
    "@/features/library/actions": {
      openLibraryImage: async (
        item: { name: string },
        take: (url: string) => void,
        current: () => boolean,
      ) => {
        const url = await read(item.name);
        if (url && current()) take(url);
      },
    },
    "@/lib/image-fit": { MAX_UPLOAD_IMAGE_SIDE: 4096 },
  });
  const view = () => {
    at = 0;
    return useArrivingPictures();
  };
  const got: string[] = [];
  const pick = (slot: string | null, source: unknown) =>
    view().pick(slot, source, (url) => got.push(`${slot}:${url}`));
  const answer = async (name: string, url: string | null = name) => {
    reads.get(name)?.(url);
    await new Promise((resolve) => setTimeout(resolve, 0));
  };
  return { view, got, pick, answer, arrivingNote };
}

const file = (name: string) => new File([], name);

test("an End picked while the Start still arrives keeps the Start", async () => {
  for (const picture of [file, (name: string) => ({ name })]) {
    const { view, got, pick, answer } = arriving();
    void pick("start", picture("a"));
    void pick("end", picture("b"));
    assert.deepEqual(view().slots, ["start", "end"]);
    await answer("b");
    assert.deepEqual([view().busy, view().slots], [true, ["start"]]);
    await answer("a");
    assert.deepEqual(got, ["end:b", "start:a"]);
    assert.equal(view().busy, false);
  }
});

test("the newest Start wins, and a cancelled one never lands", async () => {
  const { view, got, pick, answer } = arriving();
  void pick("start", file("old"));
  void pick("start", { name: "new" });
  await answer("new");
  await answer("old");
  assert.deepEqual(got, ["start:new"]);
  void pick("end", file("late"));
  view().drop();
  assert.equal(view().busy, false);
  await answer("late");
  assert.deepEqual(got, ["start:new"]);
});

test("pictures without a slot all arrive, and one that cannot be read ends its wait", async () => {
  const { view, got, pick, answer } = arriving();
  void pick(null, file("a"));
  void pick(null, file("b"));
  void pick(null, file("broken"));
  assert.equal(view().slots.length, 3);
  await answer("broken", null);
  await answer("b");
  await answer("a");
  assert.deepEqual(got, ["null:b", "null:a"]);
  assert.equal(view().busy, false);
});

test("the note names what is still arriving", () => {
  const { arrivingNote } = arriving();
  assert.equal(arrivingNote([]), null);
  assert.equal(arrivingNote(["end"]), "Reading the end picture…");
  assert.equal(arrivingNote(["end", "start"]), "Reading the start and end pictures…");
  assert.equal(arrivingNote(["picture 1"]), "Reading the picture…");
  assert.equal(arrivingNote(["picture 1", "picture 2"]), "Reading 2 pictures…");
});
