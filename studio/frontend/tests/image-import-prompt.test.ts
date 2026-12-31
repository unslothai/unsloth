// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  completeImport,
  importedRecipe,
  importNotApplied,
  notAppliedNote,
  recipeSettings,
  unknownRecipeKeys,
} from "../src/features/images/lib/image-metadata.ts";
import { fullRecipeOf } from "../src/features/images/lib/draft-recipe.ts";

type Nodes = Record<string, [string, Record<string, unknown>]>;
const DEFAULTS = { width: 1024, height: 1024, steps: 8, guidance: 3.5 };
const TEXT: Nodes = {
  "6": ["CLIPTextEncode", { text: "make the sails blue", clip: ["38", 0] }],
  "7": ["CLIPTextEncode", { text: "blurry", clip: ["38", 0] }],
};
const read = (nodes: Nodes) =>
  importedRecipe(
    { comfyPrompt: JSON.stringify(Object.fromEntries(Object.entries(nodes).map(([id, [class_type, inputs]]) => [id, { class_type, inputs }]))) },
    "flux.2-klein",
  )!;
const sampled = (positive: unknown, negative: unknown, nodes: Nodes, more = {}) =>
  read({ ...TEXT, ...nodes, "3": ["KSampler", { seed: 18, steps: 20, cfg: 4, denoise: 1, positive, negative, ...more }] });
const words = (r: ReturnType<typeof read>) => [r.prompt, r.negative_prompt];

const PUBLISHED: Record<string, () => ReturnType<typeof read>> = {
  "FLUX.2 klein edit": () =>
    read({
      ...TEXT,
      "64": ["SamplerCustomAdvanced", { guider: ["63", 0], noise: ["73", 0], latent_image: ["66", 0] }],
      "63": ["CFGGuider", { positive: ["123", 0], negative: ["121", 0], cfg: 5 }],
      "73": ["RandomNoise", { noise_seed: 18 }],
      "66": ["EmptyFlux2LatentImage", { width: 1024, height: 768 }],
      "123": ["ReferenceLatent", { conditioning: ["6", 0], latent: ["122", 0] }],
      "121": ["ReferenceLatent", { conditioning: ["7", 0], latent: ["122", 0] }],
      "122": ["VAEEncode", {}],
    }),
  "Qwen edit 2511": () =>
    sampled(["48", 0], ["49", 0], {
      "48": ["FluxKontextMultiReferenceLatentMethod", { reference_latents_method: "index_timestep_zero", conditioning: ["46", 0] }],
      "49": ["FluxKontextMultiReferenceLatentMethod", { reference_latents_method: "index_timestep_zero", conditioning: ["47", 0] }],
      "46": ["TextEncodeQwenImageEditPlus", { prompt: "make the sails blue", clip: ["38", 0], vae: ["39", 0], image1: ["41", 0] }],
      "47": ["TextEncodeQwenImageEditPlus", { prompt: "blurry", clip: ["38", 0], vae: ["39", 0], image1: ["41", 0] }],
      "41": ["LoadImage", { image: "boat.png" }],
    }),
  "Qwen edit 2.1": () =>
    sampled(["74", 0], ["74", 1], {
      "74": ["TextEncodeQwenImage21", { prompt: ["80", 0], negative_prompt: "blurry", clip: ["38", 0], "images.image_1": ["41", 0] }],
      "80": ["PreviewAny", { source: ["84", 0] }],
      "84": ["ComfySwitchNode", { switch: ["85", 0], on_false: ["86", 0], on_true: ["87", 0] }],
      "85": ["PrimitiveBoolean", { value: false }],
      "86": ["PrimitiveStringMultiline", { value: "make the sails blue" }],
      "87": ["TextGenerate", { prompt: ["86", 0], clip: ["38", 0], max_length: 512 }],
      "41": ["LoadImage", { image: "boat.png" }],
    }),
  "a control picture": () =>
    sampled(["108", 0], ["108", 1], {
      "108": ["ControlNetInpaintingAliMamaApply", { positive: ["6", 0], negative: ["7", 0], control_net: ["84", 0], image: ["41", 0], mask: ["41", 1] }],
      "84": ["ControlNetLoader", { control_net_name: "control-inpainting.safetensors" }],
      "41": ["LoadImage", { image: "boat.png" }],
    }),
  "inpainting": () =>
    sampled(["38", 0], ["38", 1], {
      "38": ["InpaintModelConditioning", { positive: ["26", 0], negative: ["7", 0], pixels: ["17", 0], mask: ["17", 1] }],
      "26": ["FluxGuidance", { guidance: 12, conditioning: ["6", 0] }],
      "17": ["LoadImage", { image: "boat.png" }],
    }),
};
for (const [name, imported] of Object.entries(PUBLISHED))
  test(`an imported picture brings its prompt: ${name}`, () => {
    const r = imported();
    assert.deepEqual(words(r), ["make the sails blue", "blurry"]);
    assert.equal(r.seed, 18);
    assert.equal(r.reference_image_count, name.includes("edit") ? 0 : undefined);
    assert.equal(r.guidance, name === "inpainting" ? 12 : name.includes("klein") ? 5 : 4);
    assert.equal(r.controlnet, name.includes("control") ? "control-inpainting.safetensors" : undefined);
    assert.deepEqual(importNotApplied(r), []);
  });

test("a prompt written in several places comes over joined, and the note says so", () => {
  const add = (kind: string, inputs: Record<string, unknown>) => sampled(["9", 0], ["7", 0], { "9": [kind, inputs], "8": ["CLIPTextEncode", { text: "at dusk", clip: ["38", 0] }] });
  for (const r of [
    add("ConditioningCombine", { conditioning_1: ["6", 0], conditioning_2: ["8", 0] }),
    add("ConditioningConcat", { conditioning_to: ["6", 0], conditioning_from: ["8", 0] }),
  ]) {
    assert.equal(r.prompt, "make the sails blue\nat dusk");
    assert.deepEqual(importNotApplied(r), ["prompt (joined from 2 texts of the workflow)"]);
  }
  assert.equal(add("ConditioningCombine", { conditioning_1: ["6", 0], conditioning_2: ["6", 0] }).prompt, "make the sails blue");
  const text = { string_a: ["10", 0], string_b: "at dusk", delimiter: ", " };
  const joined = sampled(["9", 0], ["7", 0], { "9": ["CLIPTextEncode", { text: ["11", 0], clip: ["38", 0] }], "11": ["StringConcatenate", text], "10": ["PrimitiveString", { value: "a boat" }] });
  assert.equal(joined.prompt, "a boat, at dusk");
  const shown = sampled(["9", 0], ["7", 0], { "9": ["CLIPTextEncode", { text: ["11", 0], clip: ["38", 0] }], "11": ["ShowText|pysssss", { text: ["10", 0], text_0: "an older text" }], "10": ["PrimitiveString", { value: "a boat" }] });
  assert.equal(shown.prompt, "a boat");
});

test("a prompt that is not certain is not set, and never the negative one in its place", () => {
  const encoder = (text: unknown): Nodes => ({ "9": ["CLIPTextEncode", { text, clip: ["38", 0] }] });
  const lost: ReturnType<typeof read>[] = [
    sampled(["9", 0], ["7", 0], { ...encoder(["10", 0]), "10": ["TextGenerate", { prompt: "expand: a boat", clip: ["38", 0], max_length: 512 }] }),
    sampled(["9", 0], ["7", 0], { ...encoder(["10", 0]), "10": ["StringReplace", { string: "a boat", find: "boat", replace: "ship" }] }),
    sampled(["9", 0], ["7", 0], { ...encoder(["10", 0]), "10": ["StringSubstring", { string: "a boat", start: 0, end: 1 }] }),
    sampled(["9", 0], ["7", 0], { "9": ["SomeConditioning", { strength: 1 }] }),
    sampled(["9", 0], ["7", 0], { "9": ["SomeConditioning", "damaged" as never] }),
    sampled(["9", 2], ["7", 0], { "9": ["InpaintModelConditioning", { positive: ["6", 0], negative: ["7", 0] }] }),
    sampled(["9", 0], ["7", 0], { "9": ["ReferenceLatent", { conditioning: ["9", 0] }] }),
    sampled(["9", 0], ["7", 0], { "9": ["ConditioningZeroOut", { conditioning: ["6", 0] }] }),
  ];
  for (const r of lost) assert.deepEqual(words(r), ["", "blurry"]);
  const swapped = sampled(["6", 0], ["9", 1], { "9": ["TextEncodeQwenImageEditPlus", { prompt: "make the sails blue", clip: ["38", 0] }] });
  assert.deepEqual(words(swapped), ["make the sails blue", undefined]);
  assert.deepEqual(importNotApplied(swapped), ["negative prompt (could not be read)"]);
});

const TOLD = "prompt (no text could be read, the text in the box is kept)";
const complete = (r: ReturnType<typeof read>, offers: string[], shown = "") =>
  completeImport(r, recipeSettings(r, DEFAULTS), (tool) => offers.includes(tool), shown, (tool) => `typed in ${tool ?? "create"}`);

test("an import without a prompt keeps the text in the box and says so", () => {
  const { settings, missed } = complete(sampled(["6", 0], ["7", 0], { "6": ["CLIPTextEncode", { text: "", clip: ["38", 0] }] }), []);
  assert.deepEqual([settings.prompt, missed], ["typed in create", [TOLD]]);
  assert.equal(notAppliedNote(missed), `Not applied: ${TOLD}.`);
  const pasted = importedRecipe({ parameters: "Steps: 20, Sampler: Euler, CFG scale: 7, Seed: 5, Size: 512x512" })!;
  assert.deepEqual(complete(pasted, []).missed, [TOLD]);
  const own = complete({ prompt: "", schema_version: 1, workflow: "upscale" }, []);
  assert.deepEqual([own.settings.prompt, own.missed], ["", []]);
});

test("the kept text moves along when the import opens another tool", () => {
  const unread = sampled(["9", 0], ["7", 0], { "9": ["ReferenceLatent", { conditioning: ["8", 0], latent: ["12", 0] }], "8": ["SomeConditioning", {}], "12": ["VAEEncode", {}] });
  const { settings, missed } = complete(unread, ["reference"], "my own words");
  assert.deepEqual([settings.workflow, settings.prompt, missed], ["reference", "my own words", [TOLD]]);
});

test("the pictures of an imported edit open the tool that takes them", () => {
  const two = sampled(["46", 0], ["7", 0], {
    "46": ["TextEncodeQwenImageEditPlus", { prompt: "swap the hats", clip: ["38", 0], image1: ["41", 0], image2: ["42", 0] }],
    "41": ["LoadImage", { image: "a.png" }],
    "42": ["LoadImage", { image: "b.png" }],
  });
  const seen = (offers: string[]) => {
    const { settings, missed } = complete(two, offers);
    return [settings.workflow, settings.reference_image_count, missed];
  };
  assert.deepEqual(seen(["reference", "edit"]), ["reference", 1, []]);
  assert.deepEqual(seen(["edit"]), ["edit", 1, []]);
  assert.deepEqual(seen([]), [undefined, 1, ["2 reference pictures"]]);
});

test("a picture that two combined texts share is asked for once", () => {
  const r = sampled(["9", 0], ["7", 0], {
    "9": ["ConditioningCombine", { conditioning_1: ["10", 0], conditioning_2: ["11", 0] }],
    "10": ["ConditioningSetTimestepRange", { conditioning: ["12", 0], start: 0, end: 0.5 }],
    "11": ["ConditioningSetTimestepRange", { conditioning: ["12", 0], start: 0.5, end: 1 }],
    "12": ["ReferenceLatent", { conditioning: ["6", 0], latent: ["13", 0] }],
    "13": ["VAEEncode", {}],
  });
  assert.deepEqual([r.prompt, r.reference_image_count], ["make the sails blue", 0]);
});

test("the file of a draft brings the size and steps it is to be finished at", () => {
  const drawn = { prompt: "harbor", workflow: "txt2img", width: 384, height: 384, steps: 8, draft: { width: 512, height: 512, steps: 16 } };
  const { width, height, steps, draft } = fullRecipeOf(recipeSettings(drawn, DEFAULTS));
  assert.deepEqual({ width, height, steps }, drawn.draft);
  assert.deepEqual(draft, drawn.draft);
  assert.deepEqual(unknownRecipeKeys(drawn), []);
  assert.equal(recipeSettings({ ...drawn, draft: { width: 1e9, height: 512, steps: 16 } }, DEFAULTS).draft, undefined);
});
