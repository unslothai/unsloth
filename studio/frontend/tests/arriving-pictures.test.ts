// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";
import { effect, handler } from "./helpers/page-code.ts";

type Pick = (
  slot: string | null,
  source: unknown,
  take: (url: string) => void,
  after?: () => Promise<unknown>,
) => Promise<void>;
type Hook = { busy: boolean; slots: string[]; note: string | null; pick: Pick; drop: (slot?: string) => void };

function arriving(onLost?: () => void) {
  const cells: unknown[] = [];
  let at = 0;
  const reads = new Map<string, (url: string | null) => void>();
  const read = (name: string) => new Promise<string | null>((resolve) => reads.set(name, resolve));
  const { useArrivingPictures, arrivingNote } = loadWithStubs<{
    useArrivingPictures: (onLost?: () => void) => Hook;
    arrivingNote: (slots: string[]) => string | null;
  }>(new URL("../src/features/create/arriving-pictures.tsx", import.meta.url), {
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
    "react/jsx-runtime": {},
    "./composer": {},
    "./composer-pictures": { readPicture: (file: File) => read(file.name) },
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
    "@/lib/toast": { toast: { error: () => {} } },
  });
  const view = () => {
    at = 0;
    return useArrivingPictures(onLost);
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

function imagesPage(opens: "reference" | "create", extras = 9) {
  const { view, answer } = arriving();
  const page = {
    workflow: opens as string,
    initImage: null as string | null,
    refs: [] as string[],
  };
  // As in React, a change shows after a drawing: at once inside flushSync, else later.
  const drawn = { ...page };
  const draw = () => void Object.assign(drawn, page);
  const change = (next: Partial<typeof page>) => {
    Object.assign(page, next);
    setTimeout(draw, 0);
  };
  const PATH = "features/images/images-page.tsx";
  const scope: Record<string, unknown> = {
    get workflow() {
      return drawn.workflow;
    },
    get initImage() {
      return drawn.initImage;
    },
    get takesMoreImages() {
      return drawn.workflow === "reference" && drawn.refs.length < extras;
    },
    get arriving() {
      return view();
    },
    editRequest: { current: 0 },
    addedLast: { current: 0 },
    addedLanding: { current: Promise.resolve() },
    sourceLanding: { current: Promise.resolve() },
    flushSync: (update: () => void) => {
      update();
      draw();
    },
    pictureIdOf: () => undefined,
    setReferenceImages: (next: (prev: string[]) => string[]) => change({ refs: next(page.refs) }),
    withTypedWords: (open: () => void) => open(),
    setWorkflow: (tool: string) => change({ workflow: tool }),
    workOn: (url: string) => change({ initImage: url }),
    applyEditSource: (url: string) => change({ initImage: url, workflow: "reference" }),
  };
  scope.sourceLanded = handler(PATH, "sourceLanded", scope);
  scope.latestAddSource = { current: handler(PATH, "addSource", scope) };
  type Add = (source: unknown, tool?: string) => void;
  const add = handler<Add>(PATH, "addPicture", scope);
  const workOnPicked = handler<(source: unknown, onRead: unknown) => void>(PATH, "readSource", scope);
  scope.readSource = workOnPicked;
  scope.handleInitChange = scope.workOn;
  const stage = handler<(picture: { id: string; read: () => Promise<string> }) => void>(PATH, "takePicture", scope);
  return { page, answer, add, stage, work: (source: unknown) => workOnPicked(source, scope.workOn), view };
}

test("Images: a second reference picked while the first still loads keeps both, in the order picked", async () => {
  for (const [opens, tool] of [["reference"], ["create"], ["create", "reference"]] as const)
    for (const picture of [file, (name: string) => ({ name })]) {
      const { page, answer, add, view } = imagesPage(opens);
      for (const name of ["a", "b", "c"]) add(picture(name), tool);
      for (const name of ["c", "b"]) await answer(name);
      assert.deepEqual([page.initImage, view().busy], [null, true]);
      await answer("a");
      assert.deepEqual([page.initImage, page.refs], ["a", ["b", "c"]], `${opens} ${tool}`);
      assert.equal(view().busy, false);
    }
});

test("Images: a picture added while the picture to work on still loads comes after it", async () => {
  const { page, answer, add, work } = imagesPage("reference");
  work({ name: "source" });
  add({ name: "added" });
  await answer("added");
  await answer("source");
  assert.deepEqual([page.initImage, page.refs], ["source", ["added"]]);
  add(file("late"));
  work({ name: "newer" });
  await answer("newer");
  await answer("late");
  assert.deepEqual([page.initImage, page.refs], ["newer", ["added", "late"]]);
});

test("Images: a model that takes one picture works on the newest one", async () => {
  const one = imagesPage("reference", 0);
  one.add({ name: "a" });
  one.add({ name: "b" });
  await one.answer("b");
  await one.answer("a");
  assert.equal(one.page.initImage, "b");
  one.add({ name: "slow" });
  one.work({ name: "newer" });
  await one.answer("newer");
  await one.answer("slow");
  assert.equal(one.page.initImage, "newer", "an older pick does not replace a newer one");
});

const settled = () => new Promise((resolve) => setTimeout(resolve, 0));

test("Images: a reference that arrives before a newer picture to work on stays, also when that one fails", async () => {
  for (const [newer, init, refs] of [["newer", "newer", ["early"]], [null, "early", []]] as const) {
    const { page, answer, add, work, view } = imagesPage("reference");
    add({ name: "early" });
    work({ name: "newer" });
    await answer("early");
    assert.equal(view().busy, true);
    await answer("newer", newer);
    assert.deepEqual([page.initImage, page.refs, view().busy], [init, refs, false]);
  }
});

test("Images: a read that never answers holds nothing back once it is replaced or cancelled", async () => {
  const { page, answer, add, work, view } = imagesPage("reference");
  work({ name: "hangs" });
  add({ name: "added" });
  await answer("added");
  work({ name: "source" });
  await answer("source");
  assert.deepEqual([page.initImage, page.refs, view().busy], ["source", ["added"], false]);
  add({ name: "hangs too" });
  view().drop();
  add({ name: "next" });
  await answer("next");
  assert.deepEqual([page.refs, view().busy], [["added", "next"], false]);
});

test("Images: a finished picture taken as reference can be cancelled, and one added after it follows it", async () => {
  const { page, answer, add, stage, view } = imagesPage("reference");
  stage({ id: "hangs", read: () => new Promise(() => {}) });
  assert.equal(view().busy, true);
  view().drop();
  assert.equal(view().busy, false);
  let read = (_: string) => {};
  stage({ id: "made", read: () => new Promise((resolve) => (read = resolve)) });
  add({ name: "added" });
  await answer("added");
  read("made");
  await settled();
  assert.deepEqual([page.initImage, page.refs, view().busy], ["made", ["added"], false]);
  stage({ id: "gone", read: () => Promise.reject(new Error("404")) });
  await settled();
  assert.deepEqual([page.initImage, view().busy], ["made", false]);
});

test("a Generate that waits is told when a picture fails or all are cancelled, not when one is replaced", async () => {
  let lost = 0;
  const { view, pick, answer } = arriving(() => lost++);
  void pick("start", file("old"));
  void pick("start", file("new"));
  await answer("old", null);
  await answer("new");
  assert.equal(lost, 0);
  void pick(null, file("broken"));
  await answer("broken", null);
  assert.equal(lost, 1);
  void pick(null, file("slow"));
  view().drop();
  await answer("slow", null);
  assert.equal(lost, 2);
});

test("Images: Generate pressed while a picture is read draws once, as pressed, with that picture", () => {
  const drawn: unknown[] = [];
  const page: Record<string, unknown> = {
    pressedForm: { prompt: "a red kite", steps: 4, workflow: "create", initImage: null, referenceImages: [] },
    prompt: "the next one",
    pictureComing: true,
    busy: null,
    workflow: "reference",
    initImage: "photo",
    initSourceId: "id",
    maskImage: null,
    localizedLayer: null,
    referenceImages: ["second"],
    setPressedForm: (next: unknown) => (pressed = next),
    startGenerate: (form: unknown) => drawn.push(form),
  };
  let pressed = page.pressedForm;
  const draw = () => {
    page.pressedForm = pressed;
    effect("features/images/images-page.tsx", "if (!pressedForm || pictureComing", page)();
  };
  draw();
  page.pictureComing = false;
  page.busy = "unloading";
  draw();
  assert.deepEqual(drawn, []);
  page.busy = null;
  draw();
  draw();
  assert.deepEqual(drawn, [
    {
      prompt: "a red kite",
      steps: 4,
      workflow: "reference",
      initImage: "photo",
      initSourceId: "id",
      maskImage: null,
      localizedLayer: null,
      referenceImages: ["second"],
    },
  ]);
});
