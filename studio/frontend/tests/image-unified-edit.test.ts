// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { DiffusionConditioning } from "../src/features/images/api.ts";
import {
  additionalImageNumber,
  conditionedRequestFields,
  maxAdditionalImages,
  presetsWithin,
  processorEditNote,
  raiseToEditResolution,
  resolveEditSize,
  restoreInputsNote,
  seedMatchResolution,
  seedReferenceResolution,
  type SizeChange,
  sizeForModel,
  smallEditStart,
  withLocalizedHint,
  withTransparencyPrompt,
} from "../src/features/images/edit-conditioning.ts";
import { defaultsFor } from "../src/features/images/image-generation-defaults.ts";
import {
  DEFAULT_SIZE_LIMITS,
  fitSize,
  matchSourceSize,
  restorableSize,
  sizeLimitsFrom,
  snapDim,
} from "../src/features/images/image-size.ts";

import { readSrc } from "./helpers/kit.ts";
import { seedServerRecipes } from "./helpers/media-recipes.ts";

seedServerRecipes();

const QWEN21: DiffusionConditioning = {
  max_condition_images: 10,
  alpha: true,
  dimension_multiple: 32,
  max_output_side: 2752,
  max_output_pixels: 2400 * 1792,
  reference_resolutions: [512, 1024, 2048],
  unified_edit: true,
  localized_edit_modes: ["annotate", "paint", "mask"],
};
const LIMITS = sizeLimitsFrom(QWEN21);

test("match-source sizes agree with the backend's match_source_size", () => {
  // Same pairs the backend tests pin.
  assert.deepEqual(matchSourceSize(300, 200, 1024, LIMITS), {
    width: 1248,
    height: 832,
  });
  assert.deepEqual(matchSourceSize(64, 32, 1024, LIMITS), {
    width: 1440,
    height: 736,
  });
  const big = matchSourceSize(4000, 1000, 2048, LIMITS);
  assert.ok(
    big.width <= 2752 && big.width * big.height <= 2400 * 1792,
    JSON.stringify(big),
  );
  assert.equal(big.width % 32, 0);
  assert.equal(big.height % 32, 0);
});

test("an elongated source still matches to a size the request accepts", () => {
  // 4096x256 at the 512 tier rounded to 2048x128, which the API refuses (both sides >= 256).
  for (const [w, h, r] of [
    [4096, 256, 512],
    [256, 4096, 512],
    [20000, 10, 1024],
  ]) {
    for (const limits of [LIMITS, DEFAULT_SIZE_LIMITS]) {
      const out = matchSourceSize(w, h, r, limits);
      assert.ok(Math.min(out.width, out.height) >= 256, JSON.stringify(out));
      assert.ok(
        Math.max(out.width, out.height) <= limits.maxSide,
        JSON.stringify(out),
      );
      assert.equal(out.width % limits.multiple, 0);
      assert.equal(out.height % limits.multiple, 0);
    }
  }
  assert.deepEqual(matchSourceSize(4096, 256, 512, LIMITS), {
    width: 2752,
    height: 256,
  });
});

test("the grid and bounds follow the loaded model, and default to the historical ones", () => {
  assert.deepEqual(sizeLimitsFrom(null), DEFAULT_SIZE_LIMITS);
  assert.equal(snapDim(1040), 1040);
  assert.equal(snapDim(1040, LIMITS), 1056);
  assert.equal(snapDim(2752), 2048);
  assert.equal(snapDim(2752, LIMITS), 2752);
  const fitted = fitSize(2752, 2752, LIMITS);
  assert.ok(fitted.width * fitted.height <= LIMITS.maxPixels);
  assert.equal(fitted.width, fitted.height);
  assert.deepEqual(restorableSize(2752, 1536, "txt2img", LIMITS), {
    width: 2752,
    height: 1536,
  });
  const elsewhere = restorableSize(2752, 1536, "txt2img");
  assert.ok(elsewhere.width <= 2048);
});

test("official 2K presets are offered only where they fit", () => {
  assert.equal(presetsWithin(LIMITS).length, 7);
  assert.equal(presetsWithin(DEFAULT_SIZE_LIMITS).length, 1); // only 2048 x 2048
});

test("the unified edit sends the size it shows", () => {
  const source = { width: 1536, height: 1024 };
  assert.deepEqual(
    resolveEditSize(
      "source",
      source,
      1024,
      { width: 512, height: 512 },
      LIMITS,
    ),
    { width: 1248, height: 832 },
  );
  assert.deepEqual(
    resolveEditSize(
      "custom",
      source,
      1024,
      { width: 1040, height: 768 },
      LIMITS,
    ),
    fitSize(1040, 768, LIMITS),
  );
});

test("Qwen-Image-Edit matches a photo at its makers' size, or takes a custom one", () => {
  const limits = sizeLimitsFrom({
    max_condition_images: 3,
    alpha: false,
    dimension_multiple: 32,
    max_output_side: 2048,
    max_output_pixels: 2048 * 2048,
    reference_resolutions: [],
    unified_edit: true,
    localized_edit_modes: [],
  });
  const size = (sizing: "source" | "custom", w: number, h: number) =>
    resolveEditSize(sizing, { width: w, height: h }, 1024, { width: 1920, height: 1088 }, limits, "qwen-image-edit");
  assert.deepEqual(size("source", 4032, 3024), { width: 1184, height: 896 });
  assert.deepEqual(size("source", 1920, 1080), { width: 1376, height: 768 });
  assert.deepEqual(size("custom", 1920, 1080), { width: 1920, height: 1088 });
});

test("slots count the mask, and additional images are numbered after it", () => {
  assert.equal(maxAdditionalImages(QWEN21, null), 9);
  assert.equal(maxAdditionalImages(QWEN21, "mask"), 8);
  assert.equal(maxAdditionalImages(null, null), 3);
  assert.equal(additionalImageNumber(0, null), 2);
  assert.equal(additionalImageNumber(0, "mask"), 3);
});

test("reference detail seeds from the build tier and never picks 2048 on its own", () => {
  assert.equal(seedReferenceResolution([512, 1024, 2048], 512), 512);
  assert.equal(seedReferenceResolution([512, 1024, 2048], 1024), 1024);
  assert.equal(seedReferenceResolution([512, 1024, 2048], 768), 1024);
  assert.equal(seedReferenceResolution([], 1024), null);
});

test("an edit's Match Image 1 size seeds from the family's edit resolution, not the build tier", () => {
  assert.equal(seedMatchResolution(1024, 2048, 2752), 2048);
  assert.equal(seedMatchResolution(512, 2048, 2752), 2048);
  assert.equal(seedMatchResolution(1024, 2048, 1536), 1536);
  assert.equal(seedMatchResolution(1024, null, 2048), 1024);
  assert.equal(seedMatchResolution(512, undefined, 2048), 512);
});

type EditingStatus = NonNullable<Parameters<typeof smallEditStart>[0]>;
const onProcessor = (family: string, editResolution: number | null = 512, small = true): EditingStatus => ({
  loaded: true,
  device: "cpu",
  family,
  default_size: small ? { width: 512, height: 512 } : null,
  conditioning: { edit_output_resolution: editResolution } as EditingStatus["conditioning"],
});

test("on the processor an edit starts at 512, on a card at the model's own edit size", () => {
  const start = (status: EditingStatus) =>
    seedMatchResolution(smallEditStart(status) ?? 1024, status.conditioning?.edit_output_resolution, 2752);
  const onCard = (family: string, editResolution: number | null) => ({
    ...onProcessor(family, editResolution, false),
    device: "cuda",
  });
  assert.equal(start(onProcessor("flux.3-klein")), 512);
  assert.equal(start(onProcessor("qwen-image-2.1")), 512);
  assert.equal(start(onProcessor("qwen-image-edit", null, false)), 1024);
  assert.equal(start(onCard("flux.3-klein", null)), 1024);
  assert.equal(start(onCard("qwen-image-2.1", 2048)), 2048);
  assert.equal(smallEditStart(onProcessor("minimax-h3-image", null)), null);
});

test("the page says before the run how long an edit takes, only on the processor", () => {
  const note = (status: EditingStatus, width: number, height: number) => processorEditNote(status, { width, height });
  assert.match(note(onProcessor("flux.3-klein"), 448, 576)?.title ?? "", /start small, at about 512 px/);
  assert.match(note(onProcessor("flux.3-klein"), 1024, 1024)?.description ?? "", /At 1024x1024 an edit takes roughly 6 times/);
  assert.match(note(onProcessor("qwen-image-2.1"), 2048, 2048)?.description ?? "", /roughly 37 times .* more memory/);
  assert.match(note(onProcessor("minimax-h3-image", null), 2048, 2048)?.description ?? "", /always edits at a large size/);
  assert.match(note(onProcessor("qwen-image-edit", null, false), 1024, 1024)?.description ?? "", /smaller picture is much quicker/);
  assert.equal(note({ ...onProcessor("flux.3-klein"), device: "cuda" }, 1024, 1024), null);
  assert.equal(note({ ...onProcessor("flux.3-klein"), loaded: false }, 512, 512), null);
});

test("Reference raises a size below the family's edit resolution once, keeping the aspect", () => {
  const limits = { multiple: 32, maxSide: 2752, maxPixels: 2400 * 1792 };
  assert.deepEqual(raiseToEditResolution(1024, 1024, 2048, limits), { width: 2048, height: 2048 });
  const wide = raiseToEditResolution(1024, 768, 2048, limits);
  assert.ok(wide && wide.width > wide.height && wide.width * wide.height <= limits.maxPixels);
  assert.equal(raiseToEditResolution(2048, 2048, 2048, limits), null);
  assert.equal(raiseToEditResolution(2400, 1792, 2048, limits), null);
  assert.equal(raiseToEditResolution(1024, 1024, null, limits), null);
  assert.equal(raiseToEditResolution(512, 512, 512, limits), null);
});

type Open = Parameters<typeof sizeForModel>[2];

/** The form and the page's own pass over it, as each render of the page makes it. */
function sizes(start: [number, number]) {
  let form = { width: start[0], height: start[1], aspect: "own", portrait: false };
  let change: SizeChange | null = null;
  let limits = "";
  return {
    now: () => [form.width, form.height],
    from: () => form.aspect,
    byHand: (width: number, height: number, inReference: boolean) => {
      form = { width, height, aspect: "own", portrait: false };
      change = { key: change?.key ?? null, byHand: inReference };
    },
    open: (model: Pick<Open, "editOutputResolution" | "limits"> & { name: string }, reference: boolean) => {
      const pass = () => {
        const refit = limits !== JSON.stringify(model.limits);
        limits = JSON.stringify(model.limits);
        return sizeForModel(form, change, { ...model, key: reference ? model.name : null, refit });
      };
      for (let next = pass(), left = 3; next; next = pass()) {
        assert.ok(left--, "the page settles");
        ({ change } = next);
        form = { aspect: "fitted", portrait: false, ...next.size };
      }
      return [form.width, form.height];
    },
  };
}

const TO_2048 = { multiple: 16, maxSide: 2048, maxPixels: 2048 * 2048 };
const QWEN_LIMITS = { multiple: 32, maxSide: 2752, maxPixels: 2400 * 1792 };
const KLEIN = { name: "klein", editOutputResolution: null, limits: TO_2048 };
const QWEN = { name: "qwen", editOutputResolution: 2048, limits: QWEN_LIMITS };
const TURBO = { ...QWEN, name: "turbo" };

test("leaving Reference puts back the Create size, also after another model was loaded there", () => {
  const large = [2048, 2048];
  for (const others of [[], [KLEIN], [TURBO], [TURBO, KLEIN], [KLEIN, QWEN], [KLEIN, TURBO, KLEIN]]) {
    for (const start of [[1024, 1024], [768, 512], [512, 768]] as [number, number][]) {
      const page = sizes(start);
      assert.deepEqual(page.open(QWEN, false), start);
      assert.notDeepEqual(page.open(QWEN, true), start);
      for (const model of others) {
        const shown = page.open(model, true);
        if (model === KLEIN) assert.deepEqual(shown, start);
        else if (start[0] === start[1]) assert.deepEqual(shown, large);
      }
      assert.deepEqual(page.open(others.at(-1) ?? QWEN, false), start);
      assert.equal(page.from(), "own");
      assert.notDeepEqual(page.open(QWEN, true), start, "opening Reference again raises it again");
    }
  }
});

test("a size picked by hand in Reference is raised by no other model, and Create keeps it", () => {
  const page = sizes([1024, 1024]);
  page.open(QWEN, true);
  page.byHand(768, 768, true);
  for (const [model, reference] of [[QWEN, true], [TURBO, true], [KLEIN, true], [QWEN, true], [QWEN, false], [QWEN, true]] as const) {
    assert.deepEqual(page.open(model, reference), [768, 768], `${model.name} ${reference}`);
  }
  // The very size of the raise, picked by hand.
  const same = sizes([1024, 1024]);
  same.open(QWEN, true);
  same.byHand(2048, 2048, true);
  assert.deepEqual(same.open(QWEN, false), [2048, 2048]);
});

test("a size that a model's limits changed comes back with a model that takes it", () => {
  const page = sizes([1040, 768]);
  page.open(KLEIN, false);
  assert.deepEqual(page.open(QWEN, false), [1056, 768]);
  assert.deepEqual(page.open(KLEIN, false), [1040, 768]);
  assert.equal(page.from(), "own");
  const wide = sizes([2400, 1792]);
  wide.open(QWEN, false);
  assert.deepEqual(wide.open(KLEIN, false), [2048, 1792]);
  wide.byHand(1024, 1024, false);
  assert.deepEqual(wide.open(QWEN, false), [1024, 1024]);
});

test("a reopened page gets the size from before a raise", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /\{ \.\.\.imagePresetParams, width: ownSize\.width, height: ownSize\.height \}/);
  assert.match(page, /currentParams: imagePresetParams,\s+keptParams,/);
  assert.match(readSrc("features/generation-presets/use-media-generation-presets.ts"), /currentParams: keptParams,/);
});

test("the request keeps order, drops empty slots and only sends what the model takes", () => {
  const fields = conditionedRequestFields({
    workflow: "edit",
    initImage: "SRC",
    extras: ["A", "", "B"],
    referenceResolution: 2048,
    conditioning: QWEN21,
    localized: { mode: "mask", image: "M" },
  });
  assert.deepEqual(fields, {
    workflow: "edit",
    init_image: "SRC",
    reference_images: ["A", "B"],
    reference_resolution: 2048,
    localized_edit: { mode: "mask", image: "M" },
  });
  const flux = conditionedRequestFields({
    workflow: "reference",
    initImage: "SRC",
    extras: ["A"],
    referenceResolution: 1024,
    conditioning: { ...QWEN21, reference_resolutions: [], unified_edit: false },
    localized: { mode: "paint", image: "P" },
  });
  assert.equal(flux.reference_resolution, undefined);
  assert.equal(flux.localized_edit, undefined);
  assert.deepEqual(flux.reference_images, ["A"]);
});

test("prompt helpers edit the visible instruction idempotently", () => {
  const once = withTransparencyPrompt("A red apple.");
  assert.match(
    once,
    /^This is an RGBA image with transparency\. A red apple\. The image has alpha channel/,
  );
  assert.equal(withTransparencyPrompt(once), once);
  const marked = withLocalizedHint("Change the hair to black.", "annotate", [
    "red",
    "blue",
  ]);
  assert.match(
    marked,
    /Do not render the red and blue annotation lines in the image\.$/,
  );
  assert.equal(withLocalizedHint(marked, "annotate", ["red", "blue"]), marked);
  assert.match(
    withLocalizedHint("add a diver", "paint"),
    /^In the area marked with white paint, add a diver$/,
  );
});

test("Qwen-Image-2.1 samples at 25 steps without guidance under every artifact name", () => {
  for (const id of [
    "Qwen/Qwen-Image-2.1",
    "unsloth/Qwen-Image-2.1-GGUF",
    "unsloth/Qwen-Image-2.1-FP8",
  ]) {
    assert.deepEqual(defaultsFor(id), { steps: 25, guidance: 1 }, id);
  }
  assert.deepEqual(defaultsFor("Qwen/Qwen-Image-2512"), {
    steps: 50,
    guidance: 4,
  });
});

test("a restored edit names every input it needs again", () => {
  assert.equal(
    restoreInputsNote({
      workflow: "edit",
      reference_image_count: 2,
      localized_edit: "mask",
    }),
    "the source image, the mask and 2 additional images in the same order",
  );
  assert.equal(
    restoreInputsNote({ workflow: "reference" }),
    "the source image",
  );
  assert.equal(restoreInputsNote({ workflow: "img2img" }), null);
});

test("restoreSettings reopens Edit and Reference instead of Create", () => {
  // Structural: the page component is not renderable under node:test.
  const src = readSrc("features/images/images-page.tsx");
  const body = src.slice(src.indexOf("const restoreSettings = useCallback"));
  assert.match(
    body,
    /const reopened = recipeWorkflowTab\(image\.workflow\)/,
  );
  assert.match(body, /handleInitChange\(null\)/);
  assert.match(body, /setReferenceImages\(/);
  assert.match(src, /usesInit && !initImage/);
  assert.match(src, /is empty\. Add it, or remove that slot\./);
});

test("the Reference raise starts from the size fitted to the loaded model's limits", () => {
  const limits = { multiple: 32, maxSide: 4096, maxPixels: 4096 * 4096 };
  const fitted = fitSize(1040, 768, limits);
  const raised = raiseToEditResolution(fitted.width, fitted.height, 2048, limits);
  assert.ok(raised && raised.width > raised.height, "landscape stays landscape");
  assert.ok(raised.width * raised.height >= 0.9 * 2048 * 2048);
  const page = sizes([1040, 768]);
  assert.deepEqual(page.open({ name: "large", editOutputResolution: 2048, limits }, true), [raised.width, raised.height]);
});
