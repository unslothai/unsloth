// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadedCheckpointKey, otherH3Mode } from "../src/lib/loaded-checkpoint.ts";
import { effect, handler } from "./helpers/page-code.ts";

const PAGE = "features/video/video-page.tsx";
type Size = [number, number];

test("a picture's own size is not stored as the size of the form", () => {
  for (const keepsCanvas of [true, false]) {
    const stored = handler<() => { width: number; height: number }>(PAGE, "videoPresetParams", {
      videoSize: [928, 928],
      matchedResolution: [704, 1280],
      sourceSized: true,
      keepsCanvas,
      pendingPresetFps: null,
      status: null,
      fpsOptions: null,
    })();
    assert.deepEqual([stored.width, stored.height], [928, 928]);
  }
});

function openPage(remembered: string) {
  const store = { hand: remembered };
  const chosen = { current: false };
  const handSize = { current: remembered as string | null };
  const apply = handler<(params: object) => unknown>(PAGE, "applyVideoPresetParams", {
    restoredClip: { current: null },
    restoredSizeRef: { current: false },
    durationChosen: { current: false },
    resolutionChosen: chosen,
    sizeOfClip: { current: null },
    handSize,
    heldVideoSize: (width: number, height: number) => [width, height],
    presetFps: () => null,
    presetDurationOptions: () => [],
    closestDurationIndex: () => 0,
    videoSizeAspect: () => ({ key: "1:1", portrait: false }),
  });
  const remember = (videoSize: Size, hydrated = true) =>
    effect(PAGE, "storeHandSize(", {
      videoPresets: { hydrated },
      resolutionChosen: chosen,
      videoSize,
      storeHandSize: (size: string) => (store.hand = size),
    })();
  return { store, chosen, apply, remember };
}

test("a size chosen by hand is still the user's when the page opens again, an automatic one is not", () => {
  const first = openPage("");
  first.chosen.current = true;
  first.remember([928, 928]);
  assert.equal(first.store.hand, "928x928");

  const again = openPage(first.store.hand);
  again.remember([768, 512], false);
  assert.equal(again.store.hand, "928x928", "nothing is written before the stored form is read");
  again.apply({ width: 928, height: 928 });
  again.remember([928, 928]);
  assert.deepEqual([again.chosen.current, again.store.hand], [true, "928x928"]);
  again.apply({ width: 928, height: 928 });
  assert.equal(again.chosen.current, false, "a preset picked later sets the size itself");

  const other = openPage("928x928");
  other.apply({ width: 1280, height: 704 });
  other.remember([1280, 704]);
  assert.deepEqual([other.chosen.current, other.store.hand], [false, ""]);
});

function landing(form: Size, clip: object | null = null, limit = Number.POSITIVE_INFINITY) {
  const shown: Size[] = [];
  const said: string[] = [];
  const page: Record<string, unknown> = {
    prevFamilyRef: { current: null },
    prevFpsRef: { current: 24 },
    sizedModel: { current: "" },
    sizeOfClip: { current: clip },
    loadedCheckpointKey,
    otherH3Mode,
    familySeeded: { current: true },
    durationChosen: { current: true },
    resolutionChosen: { current: clip !== null },
    resolutionIntentRef: { current: form },
    pickRecipeSuperseded: { current: null },
    videoPresets: { storedRecipe: false },
    shouldApplyModelDefaults: () => true,
    restoredClipLanded: () => false,
    fps: 24,
    residentWidth: undefined,
    familyFirstRenderResolution: () => [1280, 704],
    showResolution: (size: Size) => shown.push(size),
    toast: { info: (title: string) => said.push(title) },
  };
  page.heldVideoSize = (width: number, height: number) =>
    width * height > limit ? [Math.floor(width / 2), Math.floor(height / 2)] : [width, height];
  const load = (loadedFamily: string | null, model: object = {}) =>
    effect(PAGE, "const familyChanged = loadedFamily", {
      ...page,
      loadedFamily,
      status: { loaded: loadedFamily !== null, defaults: {}, ...model },
    })();
  return { page, shown, said, load };
}

const H3 = { repo_id: "unsloth/MiniMax-H3-GGUF", h3_task: "fl2va", gguf_filename: "minimax_h3_fl2va-Q4_K_M.gguf" };
const REF = { ...H3, h3_task: "ref2va", gguf_filename: "minimax_h3_ref2va-Q4_K_M.gguf" };
const WAN = { repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers" };

test("a new model brings its size, the same one loaded again and a size chosen by hand keep theirs", () => {
  const { page, shown, load } = landing([864, 480]);
  load("minimax-h3", H3);
  assert.equal(shown.length, 1);
  load(null);
  load("minimax-h3", H3);
  load("minimax-h3", { ...H3, gguf_filename: "minimax_h3_fl2va-Q8_0.gguf" });
  assert.equal(shown.length, 1, "Reapply and another precision");
  load("minimax-h3", REF);
  assert.equal(shown.length, 2, "the other mode is another model");
  load("wan2.2-ti2v-5b", WAN);
  assert.equal(shown.length, 3);
  (page.resolutionChosen as { current: boolean }).current = true;
  load("ltx-2", { repo_id: "Lightricks/LTX-2" });
  assert.equal(shown.length, 3);
});

test("a restored clip's size stays over a model pick, for comparing two models at one size", () => {
  const clip = { model: H3.repo_id, conditioning: "t2va" };
  const { page, shown, load } = landing([960, 544], clip);
  load("minimax-h3", H3);
  load("wan2.2-ti2v-5b", WAN);
  load("minimax-h3", H3);
  assert.deepEqual([shown, page.resolutionChosen], [[], { current: true }]);
  load("minimax-h3", REF);
  assert.deepEqual([shown.length, page.resolutionChosen], [1, { current: false }], "the other mode gives the clip up");

  const wan = landing([960, 544], { model: WAN.repo_id, conditioning: "t2va" });
  wan.load("minimax-h3", REF);
  assert.deepEqual(wan.shown, [], "only a MiniMax-H3 clip has the other mode");
});

test("a model that cannot draw a restored clip's size starts with its own and says so", () => {
  const { shown, said, load } = landing([1920, 1088], { model: H3.repo_id, conditioning: "t2va" }, 1280 * 704);
  load("wan2.2-ti2v-5b", WAN);
  assert.deepEqual([shown, said], [[[1280, 704]], ["Video size set to 1280x704"]]);
});
