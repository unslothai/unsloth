// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadedCheckpointKey } from "../src/lib/loaded-checkpoint.ts";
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

test("a new model brings its size, the same one loaded again and a size chosen by hand keep theirs", () => {
  const shown: Size[] = [];
  const page: Record<string, unknown> = {
    prevFamilyRef: { current: null },
    prevFpsRef: { current: 24 },
    sizedModel: { current: "" },
    loadedCheckpointKey,
    familySeeded: { current: true },
    durationChosen: { current: true },
    resolutionChosen: { current: false },
    pickRecipeSuperseded: { current: null },
    videoPresets: { storedRecipe: false },
    shouldApplyModelDefaults: () => true,
    restoredClipLanded: () => false,
    fps: 24,
    residentWidth: undefined,
    familyFirstRenderResolution: () => [1280, 704],
    showResolution: (size: Size) => shown.push(size),
  };
  const load = (loadedFamily: string | null, model: object = {}) =>
    effect(PAGE, "const familyChanged = loadedFamily", {
      ...page,
      loadedFamily,
      status: { loaded: loadedFamily !== null, defaults: {}, ...model },
    })();
  const h3 = { repo_id: "unsloth/MiniMax-H3-GGUF", h3_task: "fl2va" };
  load("minimax-h3", { ...h3, gguf_filename: "minimax_h3_fl2va-Q4_K_M.gguf" });
  assert.equal(shown.length, 1);
  load(null);
  load("minimax-h3", { ...h3, gguf_filename: "minimax_h3_fl2va-Q4_K_M.gguf" });
  load("minimax-h3", { ...h3, gguf_filename: "minimax_h3_fl2va-Q8_0.gguf" });
  assert.equal(shown.length, 1, "Reapply and another precision keep the size of a restored clip");
  load("minimax-h3", { ...h3, h3_task: "ref2va", gguf_filename: "minimax_h3_ref2va-Q4_K_M.gguf" });
  assert.equal(shown.length, 2, "the other mode is another model");
  load("wan2.2-ti2v-5b", { repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers" });
  assert.equal(shown.length, 3);
  (page.resolutionChosen as { current: boolean }).current = true;
  load("ltx-2", { repo_id: "Lightricks/LTX-2" });
  assert.equal(shown.length, 3);
});
