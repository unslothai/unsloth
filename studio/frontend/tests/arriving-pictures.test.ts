// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";
import { effect, handler, passed } from "./helpers/page-code.ts";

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
  const toasts: unknown[] = [];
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
    "@/lib/toast": { toast: { error: (...said: unknown[]) => void toasts.push(said) } },
    "@/lib/utils": {},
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
  return { view, got, pick, answer, arrivingNote, toasts };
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
    get referenceImages() {
      return drawn.refs;
    },
    referencePlaces: { current: new Map() },
    setReferenceImages: (next: (prev: string[]) => string[]) => change({ refs: next(page.refs) }),
    withTypedWords: (open: () => void) => open(),
    setWorkflow: (tool: string) => change({ workflow: tool }),
    workOn: (url: string) => change({ initImage: url }),
    applyEditSource: (url: string) => change({ initImage: url, workflow: "reference" }),
  };
  scope.filledOrRead = handler(PATH, "filledOrRead", scope);
  scope.keepReferences = handler(PATH, "keepReferences", scope);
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

test("Images: a reference that cannot be read does not let a later one pass an earlier one", async () => {
  const { page, answer, add } = imagesPage("reference");
  for (const name of ["first", "a", "broken", "c"]) add(file(name));
  await answer("first");
  await answer("broken", null);
  await answer("c");
  await answer("a");
  assert.deepEqual([page.initImage, page.refs], ["first", ["a", "c"]]);
});

const VIDEO = "features/video/video-page.tsx";

test("Video: Continue waits for its frame like a Start picture, and the newest choice wins", async () => {
  const pages = (action: string) => {
    const { view, pick, got, answer, toasts } = arriving();
    const held: { clipId?: string }[] = [];
    const frames = new Map<string, (url: string) => void>();
    const run = handler<(item: { id: string }) => void>(VIDEO, "continueClip", {
      get arriving() {
        return view();
      },
      videoRecord: async (id: string) => {
        if (id === "gone") throw new Error("This video is no longer in the gallery");
        return { id, prompt: "kite", joined_from: action === "joined" ? ["a", "b"] : null };
      },
      galleryVideoFrame: (id: string) => new Promise<string>((resolve) => frames.set(id, resolve)),
      holdStart: (start: { clipId?: string }) => held.push(start),
      toast: { success: () => {} },
    });
    return { view, pick, got, answer, toasts, held, frames, choose: (id: string) => run({ id: `video:${id}` }) };
  };
  for (const action of ["continue", "joined"]) {
    const { view, held, frames, choose } = pages(action);
    choose("one");
    assert.deepEqual([view().slots, view().busy], [["start"], true], "claimed before the clip is looked up");
    await settled();
    frames.get("one")?.("last");
    await settled();
    assert.deepEqual(held, [{ dataUrl: "last", prompt: action === "joined" ? undefined : "kite", clipId: "one" }]);
    assert.equal(view().busy, false);
  }
  const replaced = pages("replace");
  replaced.choose("one");
  void replaced.pick("start", file("new"));
  await replaced.answer("new");
  replaced.frames.get("one")?.("late");
  await settled();
  assert.deepEqual([replaced.got, replaced.held], [["start:new"], []], "a Start picture chosen later stays");

  const twice = pages("twice");
  twice.choose("one");
  twice.choose("two");
  await settled();
  twice.frames.get("two")?.("second");
  twice.frames.get("one")?.("first");
  await settled();
  assert.deepEqual(twice.held.map(({ clipId }) => clipId), ["two"]);

  const stopped = pages("cancel");
  stopped.choose("one");
  stopped.view().drop();
  await settled();
  stopped.frames.get("one")?.("late");
  await settled();
  assert.deepEqual([stopped.held, stopped.view().busy], [[], false]);

  const gone = pages("gone");
  gone.choose("gone");
  await settled();
  assert.deepEqual([gone.held.length, gone.toasts.length, gone.view().busy], [0, 1, false]);
});

test("Video: a remembered press waits until the last frame is the first frame and is measured", () => {
  const waits = (heldStart: object | null, supportsFirstFrame: boolean, canvasSource: string | null, measuredSource: string | null) =>
    handler<boolean>(VIDEO, "measuringPicture", { heldStart, supportsFirstFrame, canvasSource, measuredSource });
  assert.equal(waits({}, true, "before", "before"), true);
  assert.equal(waits(null, true, "last", "before"), true);
  assert.equal(waits(null, true, "last", "last"), false);
  assert.equal(waits({}, false, null, null), false, "a model without a start picture says so instead of waiting");
});

test("Video: a start handed over from another page replaces one that still arrives", () => {
  const dropped: string[] = [];
  const held: unknown[] = [];
  const hold = handler<(start: object) => void>(VIDEO, "holdStart", {
    dropArriving: (slot: string) => dropped.push(slot),
    setHeldStart: (start: unknown) => held.push(start),
  });
  hold({ dataUrl: "animate" });
  assert.deepEqual([dropped, held], [["start"], [{ dataUrl: "animate" }]]);
});

test("Video: a start that replaces an uploaded clip to continue keeps the remembered press", () => {
  for (const supportsFirstFrame of [true, false]) {
    const page: Record<string, unknown> = {
      supportsFirstFrame,
      heldStart: null,
      firstFrame: null,
      lastFrame: null,
      continuationClip: { dataUrl: "uploaded" },
      referenceImages: [],
      referenceVideos: [],
      referenceAudios: [],
      continued: { current: null },
      setHeldStart: (start: unknown) => (page.heldStart = start),
      setFirstFrame: (url: unknown) => (page.firstFrame = url),
      dropContinuationClip: () => (page.continuationClip = null),
    };
    const count = () => handler<number>(VIDEO, "inputCount", page);
    handler<(start: object) => void>(VIDEO, "holdStart", page)({ dataUrl: "last" });
    const drawn = count();
    effect(VIDEO, "continued.current = heldStart", page)();
    assert.equal(count(), drawn, "a lower count would forget the press");
    assert.equal(page.continuationClip === null, supportsFirstFrame);
  }
});

test("Video: every clip of one press keeps the clip it continues, also when another is chosen meanwhile", async () => {
  for (const generating of [true, false]) {
    const sent: [string | undefined, string | undefined, number][] = [];
    const continued = { current: { dataUrl: "dock", clipId: "dock-id" } };
    const generate = handler<(confirmed?: boolean) => Promise<void>>(VIDEO, "handleGenerate", {
      clipForm: { prompt: "waves", negativePrompt: "", seed: "7", runs: 3, steps: 8, guidance: 1, numFrames: 121, fps: 24 },
      admitting: { current: false },
      isSecondClick: () => false,
      submittedAt: { current: 0 },
      heldStart: null,
      hosted: null,
      supportsReferences: false,
      referenceVideos: [],
      supportsContinuation: false,
      continuationClip: null,
      continuationRequest: () => ({}),
      supportsFirstFrame: true,
      firstFrame: "dock",
      supportsLastFrame: false,
      lastFrame: null,
      generateCanvas: {},
      continued,
      generating,
      fixedNote: null,
      runSeeds: (first: number, runs: number) => Array.from({ length: runs }, (_, i) => first + i),
      newRequestId: () => "id",
      unanswered: { current: null },
      requestToSend: (request: unknown) => request,
      sendClip: (request: unknown, post: (request: unknown) => unknown) => post(request),
      generateVideo: async ({ first_frame, continued_from, seed }: { first_frame?: string; continued_from?: string; seed: number }) => {
        sent.push([first_frame, continued_from, seed]);
        continued.current = { dataUrl: "tower", clipId: "tower-id" };
        return { status: "queued", video_id: `clip-${seed}` };
      },
      runsStopped: { current: false },
      allStopped: { current: 0 },
      cancelOnAdmit: { current: false },
      runsQueued: { current: null },
      isMounted: { current: true },
    });
    await generate();
    for (let i = 0; i < 5; i++) await settled();
    assert.deepEqual(sent, [7, 8, 9].map((seed) => ["dock", "dock-id", seed]), `generating: ${generating}`);
  }
});

test("Images: a picture chosen while Enhance or Vary looks its image up is the newer choice", async () => {
  const PATH = "features/images/images-page.tsx";
  const editRequest = { current: 0 };
  const found: ((image: unknown) => void)[] = [];
  const used: string[] = [];
  const scope: Record<string, unknown> = {
    editRequest,
    imageRecord: () => new Promise((resolve) => found.push(resolve)),
  };
  scope.withImage = handler(PATH, "withImage", scope);
  const run = handler<(item: { id: string }, use: (image: string) => void) => void>(PATH, "runFrom", scope);
  run({ id: "image:a" }, (image) => used.push(image));
  editRequest.current += 1;
  found[0]("a");
  await settled();
  assert.equal(used.length, 0);
  run({ id: "image:b" }, (image) => used.push(image));
  run({ id: "image:c" }, (image) => used.push(image));
  found[2]("c");
  found[1]("b");
  await settled();
  assert.deepEqual(used, ["c"]);
});

test("Video: references are numbered in the order picked, also when one between them cannot be read", async () => {
  for (const broken of [false, true]) {
    const { view, answer } = arriving();
    let refs: string[] = [];
    const scope: Record<string, unknown> = {
      get arriving() {
        return view();
      },
      referenceLanding: { current: Promise.resolve() },
      liveInputs: { current: { refusesReferences: false } },
      hasReferenceRoom: true,
      stageReferenceImage: (url: string) => url,
      setReferenceImages: (next: (prev: string[]) => string[]) => void (refs = next(refs)),
    };
    const add = handler<(source: unknown) => void>(VIDEO, "addReference", scope);
    add({ name: "a" });
    add(file("b"));
    add(file("c"));
    await answer("b", broken ? null : "b");
    await answer("c");
    assert.deepEqual([refs, view().busy], [[], true]);
    await answer("a");
    assert.deepEqual([refs, view().busy], [broken ? ["a", "c"] : ["a", "b", "c"], false]);
  }
});

test("Video: a reference that arrives after a switch to a model without references is left out", async () => {
  const { view, answer } = arriving();
  let refs: string[] = [];
  const liveInputs = { current: { refusesReferences: false } };
  const add = handler<(source: unknown) => void>(VIDEO, "addReference", {
    arriving: view(),
    referenceLanding: { current: Promise.resolve() },
    liveInputs,
    hasReferenceRoom: true,
    stageReferenceImage: (url: string) => url,
    setReferenceImages: (next: (prev: string[]) => string[]) => void (refs = next(refs)),
  });
  add(file("a"));
  await answer("a");
  add(file("late"));
  liveInputs.current = { refusesReferences: true };
  await answer("late");
  assert.deepEqual([refs, view().busy], [["a"], false]);
});

test("Video: a picture put into the settings panel is one the page waits for", async () => {
  const { view } = arriving();
  let start: string | null = null;
  const scope: Record<string, unknown> = {
    get arriving() {
      return view();
    },
    supportsFirstFrame: true,
    setFirstFrame: (url: string) => (start = url),
  };
  scope.startOn = handler(VIDEO, "startOn", scope);
  let read: (url: string) => void = () => {};
  passed<(read: () => Promise<string>) => void>(VIDEO, "ImageDropzone", "onRead", scope)(
    () => new Promise((resolve) => (read = resolve)),
  );
  assert.deepEqual([view().busy, view().slots, start], [true, ["start"], null]);
  read("cat");
  await settled();
  assert.deepEqual([view().busy, start], [false, "cat"]);
});

test("the picture field hands its read to the page, or keeps the newest one itself", async () => {
  const ZONE = "components/image-dropzone.tsx";
  type Take = (read: () => Promise<string>, id?: string) => Promise<void>;
  const got: unknown[] = [];
  const scope: Record<string, unknown> = {
    onRead: undefined,
    selection: { current: 0 },
    mounted: { current: true },
    onChange: (url: string, id?: string) => got.push([url, id]),
  };
  const take = handler<Take>(ZONE, "take", scope);
  let slow: (url: string) => void = () => {};
  const old = take(() => new Promise((resolve) => (slow = resolve)));
  await take(async () => "new", "id");
  slow("old");
  await old;
  assert.deepEqual(got, [["new", "id"]]);
  const handed: unknown[] = [];
  scope.onRead = (read: unknown) => handed.push(read);
  const read = async () => "mine";
  await handler<Take>(ZONE, "take", scope)(read);
  assert.deepEqual([handed, got.length], [[read], 1]);
});

test("a read handed over by the picture field says why it failed, unless it was given up", async () => {
  const { view, got, pick, toasts } = arriving();
  const refuse = async () => Promise.reject(new Error("Try a JPEG or PNG."));
  await pick("start", refuse);
  assert.deepEqual(toasts, [["Could not read the image", { description: "Try a JPEG or PNG." }]]);
  void pick("start", refuse);
  view().drop();
  await settled();
  assert.deepEqual([toasts.length, got], [1, []]);
});

test("the same file can be picked again after Cancel", () => {
  const picked: unknown[] = [];
  const target = { files: ["cat.png"], value: "cat.png" };
  passed<(e: unknown) => void>("components/image-dropzone.tsx", "input", "onChange", {
    readFile: (one: unknown) => picked.push(one),
  })({ target });
  assert.deepEqual([picked, target.value], [["cat.png"], ""]);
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

test("a slot emptied while its picture is read forgets the press, one that got its picture keeps it", async () => {
  let lost = 0;
  const { view, pick, answer, got } = arriving(() => lost++);
  void pick("start", file("a"));
  view().drop("end");
  await answer("a");
  view().drop("start");
  assert.deepEqual([lost, got], [0, ["start:a"]]);
  void pick("start", file("b"));
  view().drop("start");
  await answer("b");
  assert.deepEqual([lost, got, view().busy], [1, ["start:a"], false]);
});

const IMAGES = "features/images/images-page.tsx";

test("opening a restored edit in a fresh viewer starts with the clean picture", () => {
  const loaded: string[] = [];
  handler<() => void>(IMAGES, "openStagePicture", {
    stageUpload: "marked",
    input: { image: "original", viewerEdit: { marked: "marked" } },
    onExample: false,
    openImageViewer: ([item]: { load: () => string }[]) => loaded.push(item.load()),
    urlToBlob: (url: string) => url,
  })();
  assert.deepEqual(loaded, ["original"]);
});

function imagesPress(toQueue: boolean) {
  const runs: unknown[] = [];
  const page: Record<string, unknown> = {
    pressed: { form: { prompt: "a red kite", steps: 4, workflow: "create", input: null, referenceImages: [] }, toQueue },
    prompt: "the next one",
    pictureComing: true,
    busy: null,
    canQueue: true,
    queueWaiting: false,
    compareRun: null,
    workflow: "reference",
    input: { image: "clean", galleryId: "id", viewerEdit: { marked: "photo", instruction: "a red kite", title: "red kite" } },
    maskImage: null,
    localizedLayer: null,
    referenceImages: ["second"],
    controlImage: "map",
    inputCount: 1,
    inputsBefore: { current: 0 },
    pageMode: "create",
    dropPress: () => (pressed = null),
    startGenerate: (form: unknown) => runs.push(["generate", form]),
    handleQueue: (form: unknown) => runs.push(["queue", form]),
  };
  let pressed = page.pressed;
  const draw = (next: Record<string, unknown> = {}) => {
    Object.assign(page, next, { pressed });
    effect(IMAGES, "if (!pressed || pictureComing", page)();
  };
  return { runs, draw, held: () => pressed };
}

const pressedImage = {
  prompt: "a red kite",
  steps: 4,
  workflow: "reference",
  input: { image: "clean", galleryId: "id", viewerEdit: { marked: "photo", instruction: "a red kite", title: "red kite" } },
  maskImage: null,
  localizedLayer: null,
  referenceImages: ["second"],
  controlImage: "map",
};

test("Images: Generate pressed while a picture is read draws once, as pressed, with that picture", () => {
  const { runs, draw } = imagesPress(false);
  draw();
  draw({ pictureComing: false, busy: "unloading" });
  assert.deepEqual(runs, []);
  draw({ busy: null });
  draw();
  assert.deepEqual(runs, [["generate", pressedImage]]);
});

test("Images: Queue pressed while a picture is read queues once with it, or starts when the run is over", () => {
  for (const [after, way] of [
    [{ busy: "generating" }, "queue"],
    [{ busy: null, queueWaiting: true }, "queue"],
    [{ busy: null }, "generate"],
  ] as const) {
    const { runs, draw } = imagesPress(true);
    draw({ busy: "generating" });
    assert.deepEqual(runs, []);
    draw({ pictureComing: false, ...after });
    draw();
    assert.deepEqual(runs, [[way, pressedImage]]);
  }
});

test("Images: the Queue arrow remembers one press while a picture is read", () => {
  const calls: unknown[] = [];
  const queue = (scope: Record<string, unknown>) =>
    handler<() => void>(IMAGES, "queueAnother", {
      isSecondClick: () => false,
      startedAt: { current: 0 },
      canQueueNow: true,
      generateForm: "form",
      press: (kept: unknown) => calls.push(kept),
      handleQueue: () => calls.push("queued"),
      ...scope,
    })();
  queue({ pictureComing: true });
  queue({ pictureComing: true, canQueueNow: false });
  queue({ pictureComing: false });
  assert.deepEqual(calls, [{ form: "form", toQueue: true }, "queued"]);
});

function videoPage() {
  const runs: unknown[] = [];
  const page: Record<string, unknown> = {
    arriving: { busy: true },
    pressed: null,
    pressModel: "wan",
    runHeld: false,
    measuringPicture: false,
    inputCount: 0,
    inputsBefore: { current: 0 },
    pageMode: "create",
    clipForm: { prompt: "a red kite" },
    admitting: { current: false },
    submittedAt: { current: 0 },
    isSecondClick: () => false,
    press: (next: unknown) => (pressed = next),
    dropPress: () => (pressed = null),
    handleGenerate: (confirmed: boolean, form: unknown) => runs.push([confirmed, form, page.size]),
  };
  let pressed: unknown = null;
  const draw = (next: Record<string, unknown> = {}) => {
    Object.assign(page, next, { pressed });
    effect(VIDEO, "if (!pressed || arriving.busy", page)();
  };
  const press = () => handler<() => void>(VIDEO, "runOrRemember", page)();
  return { runs, draw, press, held: () => pressed };
}

test("Video: Generate or Queue pressed while a picture is read runs once, as pressed, at the picture's size", () => {
  const { runs, draw, press } = videoPage();
  press();
  draw({ clipForm: { prompt: "typed after the press" }, size: "chosen" });
  draw({ arriving: { busy: false }, measuringPicture: true });
  draw({ measuringPicture: false, runHeld: true });
  draw({ runHeld: false });
  assert.deepEqual(runs, [], "the size follows the picture one drawing later");
  draw({ size: "the picture's" });
  draw();
  assert.deepEqual(runs, [[false, { prompt: "a red kite" }, "the picture's"]]);
});

test("Video: a press is forgotten with its picture or when another model is loaded, and is not kept without a picture", () => {
  const { runs, draw, press, held } = videoPage();
  press();
  draw({ arriving: { busy: false }, pressModel: "ltx" });
  assert.deepEqual([held(), runs], [null, []]);
  press();
  assert.deepEqual([held(), runs.length], [null, 1]);
});

test("removing a picture that is already there forgets the press, another one landing keeps it", () => {
  const video = videoPage();
  video.press();
  video.draw({ inputCount: 1 });
  assert.notEqual(video.held(), null);
  video.draw({ inputCount: 0 });
  assert.equal(video.held(), null);
  video.draw({ inputCount: 1, arriving: { busy: false } });
  video.draw();
  assert.deepEqual(video.runs, []);

  const images = imagesPress(true);
  images.draw({ inputCount: 2 });
  assert.notEqual(images.held(), null);
  images.draw({ inputCount: 1 });
  images.draw({ inputCount: 2, pictureComing: false });
  assert.deepEqual([images.held(), images.runs], [null, []]);
});

test("a picture removed while it is measured does not run the press", () => {
  const { runs, draw, press, held } = videoPage();
  press();
  draw({ arriving: { busy: false }, inputCount: 1, measuringPicture: true });
  draw({ inputCount: 0, measuringPicture: false });
  draw();
  assert.deepEqual([held(), runs], [null, []]);
});

test("Video: restoring any clip, a restyled one too, drops the pictures still read and the press", () => {
  for (const clip of [{ conditioning: "restyle" }, { generator: "cloud" }]) {
    const calls: string[] = [];
    const nothing = () => {};
    const restore = handler<(video: unknown) => void>(VIDEO, "restoreSettings", {
      useCallback: (fn: unknown) => fn,
      dropArriving: () => calls.push("dropped"),
      restoredClip: {},
      pickRecipeSuperseded: {},
      connectedVideoForRestore: () => null,
      connectedRestoreNote: () => "",
      CONDITIONING_INPUTS: {},
      toast: { success: () => calls.push("restored") },
      ...Object.fromEntries(
        "setRestyleRecipe setPageMode showComposer setNegativePrompt setConnectedSettings setHeldStart setFirstFrame setLastFrame"
          .split(" ")
          .map((name) => [name, nothing]),
      ),
    });
    restore(clip);
    assert.deepEqual(calls, ["dropped", "restored"]);
  }
});

test("leaving Create for another tool drops the press on both pages", () => {
  const video = videoPage();
  video.press();
  for (const page of [video, imagesPress(false)]) {
    assert.notEqual(page.held(), null);
    page.draw({ pageMode: "train" });
    page.draw({ pageMode: "create", arriving: { busy: false }, pictureComing: false });
    assert.deepEqual([page.held(), page.runs], [null, []]);
  }
});

function imagesPanel(refs: string[]) {
  let lost = 0;
  const { view, answer } = arriving(() => lost++);
  const page = { refs, control: null as string | null, source: "source" as string | null };
  const scope: Record<string, unknown> = {
    get arriving() {
      return view();
    },
    get referenceImages() {
      return page.refs;
    },
    get initImage() {
      return page.source;
    },
    referencePlaces: { current: new Map() },
    flushSync: (update: () => void) => update(),
    usesExtras: true,
    takesMoreImages: true,
    workflow: "reference",
    latestPrompts: { current: { reference: "" } },
    latestReferences: { get current() { return page.refs; } },
    isWorkflowEnabled: () => true,
    dropArriving: view().drop,
    setReferenceImages: (next: string[] | ((prev: string[]) => string[])) =>
      void (page.refs = typeof next === "function" ? next(page.refs) : next),
    setControlImage: (url: string) => void (page.control = url),
    handleInitChange: (url: string | null) => void (page.source = url),
  };
  for (const name of ["filledOrRead", "keepReferences", "removeReference"]) scope[name] = handler(IMAGES, name, scope);
  const reads = new Map<string, (url: string) => void>();
  const read = (name: string) => () => new Promise<string>((resolve) => void reads.set(name, resolve));
  const land = async (name: string) => {
    reads.get(name)?.(name);
    await settled();
  };
  return {
    page,
    view,
    answer,
    land,
    lost: () => lost,
    handoff: (pictures: string[]) =>
      handler<(...args: unknown[]) => void>(IMAGES, "applyEditSource", scope)("new", undefined, "reference", "", pictures),
    put: (place: number, name: string) => handler<(place: number, read: unknown) => void>(IMAGES, "readReference", scope)(place, read(name)),
    remove: scope.removeReference as (place: number) => void,
    removeAtPrompt: handler<(index: number) => void>(IMAGES, "removePicture", scope),
    addAtPrompt: (name: string) =>
      handler<(url: string, id: undefined, how: object) => void>(IMAGES, "addSource", scope)(name, undefined, { claimed: 0, from: "reference" }),
    control: (name: string) => handler<(read: unknown) => void>(IMAGES, "controlOn", scope)(read(name)),
  };
}

test("Images: an older read cannot append a picture to a viewer draft", async () => {
  const { page, put, control, handoff, land } = imagesPanel([""]);
  put(0, "late");
  control("guide");
  handoff(["blue"]);
  await land("late");
  await land("guide");
  assert.deepEqual(page.refs, ["blue"]);
  assert.equal(page.control, "guide");
});

test("Images: a second picture put into the settings panel is one the page waits for, in its own place", async () => {
  const { page, view, put, land } = imagesPanel(["", ""]);
  put(0, "large");
  put(1, "small");
  await land("small");
  assert.deepEqual([page.refs, view().busy], [["", "small"], true]);
  put(0, "other");
  await land("large");
  await land("other");
  assert.deepEqual([page.refs, view().busy], [["other", "small"], false]);
});

test("Images: removing a picture from the panel gives up its read and moves the later ones up", async () => {
  const { page, view, put, remove, land, lost } = imagesPanel(["", "kept", ""]);
  put(2, "late");
  remove(1);
  assert.equal(lost(), 0);
  put(0, "gone");
  remove(0);
  assert.equal(lost(), 1);
  await land("gone");
  await land("late");
  assert.deepEqual([page.refs, view().busy], [["late"], false]);
});

test("Images: a picture whose place was taken meanwhile replaces nothing", async () => {
  const { page, put, land } = imagesPanel([""]);
  put(0, "late");
  page.refs = ["added"];
  await land("late");
  assert.deepEqual(page.refs, ["added", "late"]);
});

test("Images: a control picture is one the page waits for", async () => {
  const { page, view, control, land } = imagesPanel([]);
  control("map");
  assert.deepEqual([view().busy, view().slots, page.control], [true, ["control"], null]);
  await land("map");
  assert.deepEqual([view().busy, page.control], [false, "map"]);
});

test("Images: a picture still read keeps its place when one is added or removed at the prompt", async () => {
  const { page, view, put, addAtPrompt, removeAtPrompt, land } = imagesPanel(["", "b", "", "c"]);
  put(2, "late");
  addAtPrompt("d");
  assert.deepEqual(page.refs, ["b", "", "c", "d"]);
  removeAtPrompt(0);
  assert.deepEqual([page.source, page.refs, view().busy], ["b", ["", "c", "d"], true]);
  await land("late");
  assert.deepEqual([page.refs, view().busy], [["late", "c", "d"], false]);
});
