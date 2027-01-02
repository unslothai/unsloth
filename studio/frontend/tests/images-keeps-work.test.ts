// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { cellDone, keepGrids, useCompareStore } from "../src/features/images/compare/compare-store.ts";
import { fitSize } from "../src/features/images/image-size.ts";
import { controlnetFromRecipe } from "../src/features/images/lib/controlnet-record.ts";
import { fullRecipeOf } from "../src/features/images/lib/draft-recipe.ts";
import { draftEnhancement, draftSettings } from "../src/features/images/lib/quality-tiers.ts";
import { lorasFromRecipe } from "../src/features/images/lib/recipe-loras.ts";
import { DEFAULT_SIZE_LIMITS } from "../src/features/images/image-size.ts";
import { recipeModelToReload } from "../src/lib/recipe-precision.ts";
import { runGgufRepoPick } from "../src/lib/diffusion-gguf-pick.ts";
import { negativeFromRecord, requestedNegative } from "../src/lib/negative-prompt-choice.ts";
import { readSrc } from "./helpers/kit.ts";
import { effect, handler } from "./helpers/page-code.ts";

const PAGE = "features/images/images-page.tsx";

test("a ControlNet and its picture wait while no model is loaded", () => {
  const cleared: string[] = [];
  effect(PAGE, "listDiffusionControlNets(", {
    controlnetSupported: false,
    setAvailableControlNets: () => cleared.push("list"),
    setControlnetId: () => cleared.push("id"),
    setControlImage: () => cleared.push("picture"),
  })();
  assert.deepEqual(cleared, ["list"]);

  const types: string[] = [];
  const keepType = (available: number) =>
    effect(PAGE, "controlTypeOptions.includes(controlType)", {
      availableControlNets: { length: available },
      controlTypeOptions: ["passthrough", "canny"],
      controlType: "depth",
      setControlType: (type: string) => types.push(type),
    })();
  keepType(0);
  assert.deepEqual(types, []);
  keepType(1);
  assert.deepEqual(types, ["passthrough"]);
});

test("a restored ControlNet the loaded model does not offer is not sent", () => {
  const offered = (ids: string[], id: string) =>
    handler<(id: string) => boolean>(PAGE, "controlnetOffered", { availableControlNets: ids.map((id) => ({ id })) })(id);
  assert.deepEqual([offered(["a"], "a"), offered([], "a"), offered(["b"], "a"), offered([], "")], [true, true, false, false]);
});

test("a size is fitted to a model's limits, never to the lack of a model", () => {
  const page = readSrc(PAGE);
  assert.match(page, /const limitsKey =\s*external \|\| status\?\.loaded \? `[^`]+` : null;/);
  assert.match(page, /const refit = limitsKey !== null && limitsKey !== fittedLimits;/);
  assert.deepEqual(fitSize(1024, 1024, DEFAULT_SIZE_LIMITS), { width: 1024, height: 1024 });
});

test("what Vary and Enhance ask for once ends with a refused run", async () => {
  for (const refusal of [{ computerProblem: "That computer is off" }, { quantRevert: { current: {} } }]) {
    const exactCaption = { current: "the old picture" };
    const varyOnce = { current: { seed: 1 } };
    await handler<() => Promise<void>>(PAGE, "handleGenerate", {
      generateForm: { loras: [] },
      loraReloadFor: () => null,
      exactCaption,
      varyOnce,
      sdCaps: { variation_seed: true },
      computerProblem: null,
      external: null,
      quantRevert: { current: null },
      ...refusal,
    })();
    assert.deepEqual([exactCaption.current, varyOnce.current], [null, null]);
  }
});

const DRAFT = {
  id: "d1",
  url: "/d1",
  model: "org/one",
  prompt: "a fox",
  guidance: 4,
  loras: ["me/style:0.6"],
  width: 768,
  height: 768,
  steps: 14,
  draft: { width: 1024, height: 1024, steps: 28 },
};

async function enhance(loaded: string, draft: object = DRAFT, file?: string) {
  let queued: Record<string, unknown> = {};
  const touched: string[] = [];
  const touch = (name: string) => () => touched.push(name);
  await handler<(image: object) => Promise<void>>(PAGE, "enhanceDraft", {
    busy: null,
    draftEnhancement,
    sizeLimits: DEFAULT_SIZE_LIMITS,
    editRequest: { current: 0 },
    fetchGalleryBlob: async () => new Blob(),
    blobToDataUrl: async () => "data:draft",
    fitImageDataUrl: async (url: string) => url,
    status: { loaded: true, repo_id: loaded, model_kind: file && "single_file", gguf_filename: file },
    recipeModelToReload,
    ggufQuantLabel: (name: string) => name,
    negativeFromRecord,
    familyNegative: "watermark",
    negativeSource: { default_negative_prompt_workflows: ["txt2img"] },
    lorasFromRecipe,
    loraReloadFor: () => null,
    exactCaption: { current: null },
    setEnhanceQueued: (form: Record<string, unknown>) => (queued = form),
    handleInitChange: touch("source"),
    setPromptFor: touch("prompt"),
    setSteps: touch("steps"),
    setGuidance: touch("guidance"),
    setUpscaleModel: touch("upscaler"),
    setCount: touch("count"),
  })(draft);
  return { queued, touched };
}

test("Enhance runs on a form of its own, so uploads and settings stay", async () => {
  const own = await enhance("org/one");
  assert.deepEqual(own.touched, []);
  assert.deepEqual(own.queued.input, { image: "data:draft", galleryId: "d1" });
  assert.deepEqual([own.queued.steps, own.queued.guidance, own.queued.loras], [28, 4, [{ id: "me/style", weight: 0.6 }]]);

  const other = await enhance("org/turbo");
  assert.deepEqual(["steps" in other.queued, "guidance" in other.queued, "loras" in other.queued], [false, false, false]);

  const local = { ...DRAFT, model: "/models", model_kind: "single_file", gguf_filename: "flux1-schnell.safetensors" };
  for (const [file, steps] of [["flux1-schnell.safetensors", 28], ["flux1-dev.safetensors", undefined]] as const) {
    const { queued } = await enhance("/models", local, file);
    assert.deepEqual([queued.steps, "guidance" in queued, "loras" in queued], [steps, steps === 28, steps === 28]);
  }

  let sent: unknown;
  effect(PAGE, "...generateForm, ...enhanceQueued", {
    enhanceQueued: { workflow: "upscale", steps: 28 },
    busy: null,
    generateForm: { workflow: "create", steps: 9, seed: "7" },
    handleGenerate: (_queue: boolean, form: unknown) => (sent = form),
  })();
  assert.deepEqual(sent, { workflow: "upscale", steps: 28, seed: "7" });
});

test("Enhance pairs both prompts from the draft without editing the next picture", async () => {
  for (const [recorded, expected, guidance = 4, negativeCapable = true] of [
    ["cars, crowds", "cars, crowds"],
    ["", ""],
    [null, ""],
    ["watermark", undefined],
    ["cars", undefined, 1],
    ["cars", undefined, 4, false],
  ] as const) {
    const { queued } = await enhance(DRAFT.model, { ...DRAFT, negative_prompt: recorded, guidance });
    const generateForm = { prompt: "a town", negativeChoice: "animals, foxes" };
    let request: Record<string, unknown> = {};
    effect(PAGE, "...generateForm, ...enhanceQueued", {
      enhanceQueued: queued,
      busy: null,
      generateForm,
      handleGenerate: (_queue: boolean, form: Record<string, unknown>) => {
        request = handler<(index: number) => Record<string, unknown>>(PAGE, "requestFor", {
          ...form,
          cfg: form.guidance,
          effectiveSteps: form.steps,
          draft: null,
          usesInit: true,
          negativeEngaged: handler<(cfg: number, form: object) => boolean>(PAGE, "negativeEngagedFor", {
            negativeCapable,
            negativeMinGuidance: 1,
            hiresEngagesNegative: () => false,
            detailerEngagesNegative: () => false,
            detailerReady: false,
            hiresCapability: null,
          })(guidance, form),
          requestedNegative,
          compare: null,
          compareRequest: (_c: unknown, _i: number, _b: unknown, r: unknown) => r,
          exact: form.prompt,
          loraCapable: false,
          controlnetCapable: false,
          external: false,
          viewerEdit: null,
        })(0);
      },
    })();
    assert.equal(request.prompt, DRAFT.prompt);
    assert.equal(request.source_image_id, DRAFT.id);
    assert.equal(request.negative_prompt, expected);
    assert.deepEqual(generateForm, { prompt: "a town", negativeChoice: "animals, foxes" });
  }
  assert.equal((await enhance(DRAFT.model, { ...DRAFT, negative_prompt: null, guidance: 1 })).queued.negativeChoice, null);
  const other = (await enhance("org/other", { ...DRAFT, negative_prompt: "cars" })).queued;
  assert.deepEqual([other.negativeChoice, "steps" in other, "guidance" in other], ["cars", false, false]);
  const typed = (await enhance("org/other", { ...DRAFT, negative_prompt: "watermark" })).queued;
  assert.equal(typed.negativeChoice, "watermark", "the loaded model's default says nothing about another model's draft");
  for (const missing of [null, "  "]) {
    const unknown = (await enhance(DRAFT.model, { ...DRAFT, model: missing, negative_prompt: "watermark" })).queued;
    assert.deepEqual([unknown.negativeChoice, "steps" in unknown, "guidance" in unknown], ["watermark", false, false]);
  }
  assert.equal((await enhance(DRAFT.model, { ...DRAFT, workflow: "", negative_prompt: "watermark" })).queued.negativeChoice, null);
  assert.equal((await enhance(DRAFT.model, { ...DRAFT, workflow: "controlnet", negative_prompt: "watermark" })).queued.negativeChoice, "watermark");
});

test("a restored draft asks for the draft again, not for a draft of it", () => {
  const full = fullRecipeOf(DRAFT);
  const again = draftSettings({ ...full, guidance: 4 }, DEFAULT_SIZE_LIMITS);
  assert.deepEqual([again.width, again.height, again.steps], [768, 768, 14]);
  const plain = { width: 512, height: 512, steps: 9 };
  assert.equal(fullRecipeOf(plain), plain);
});

test("a recipe's ControlNet and LoRAs are read back, also with a colon in the id", () => {
  assert.deepEqual(controlnetFromRecipe("hub:org/depth:canny:0.7"), { id: "hub:org/depth", type: "canny", strength: 0.7 });
  for (const none of [null, undefined, "", "qwen-union", "a:b:c"]) assert.equal(controlnetFromRecipe(none), null);
  assert.deepEqual(lorasFromRecipe(["hub:a/b:0.8", "broken", ":1"]), [{ id: "hub:a/b", weight: 0.8 }]);
  assert.deepEqual(lorasFromRecipe(null), []);
});

test("a model run from the Hub does not stop the picture being made", () => {
  for (const [busy, action, starts] of [["generating", "load", false], ["loading", "load", false], ["generating", "download", true], [null, "load", true]] as const) {
    const claimed: string[] = [];
    let left = 0;
    effect(PAGE, "const wanted = routeSearch?.model;", {
      active: true,
      busy,
      generateProbed: true,
      imagePresets: { hydrated: true },
      routeSearch: { model: "org/new" },
      handledRouteModel: { current: null },
      modelLinkedFromOutside: () => false,
      modelSelectionAction: action,
      navigateSelf: () => (left += 1),
      setFamilyOverride: () => claimed.push("model"),
      loadOrStage: async () => claimed.push("load"),
      diffusionRoutePick: () => ({ repoId: "org/new", opts: { kind: "pipeline" } }),
      quantRevert: { current: null },
    })();
    assert.equal(claimed.includes("load"), starts, `${busy} ${action}`);
    assert.equal(left, 1);
  }
});

test("a model run from the Hub waits until the page knows of a run", () => {
  let touched = 0;
  effect(PAGE, "const wanted = routeSearch?.model;", {
    active: true,
    busy: null,
    generateProbed: false,
    imagePresets: { hydrated: true },
    routeSearch: { model: "org/new" },
    navigateSelf: () => (touched += 1),
    loadOrStage: async () => (touched += 1),
  })();
  assert.equal(touched, 0);
});

test("a compare grid outlives its panel, and the grid before it is let go", (t) => {
  const revoked: string[] = [];
  t.mock.method(URL, "revokeObjectURL", (url: string) => revoked.push(url));
  const grid = (url: string) => ({ title: "", url, blob: new Blob(), width: 1, height: 1 });
  useCompareStore.setState({ running: { done: 0, cells: 2 } });
  cellDone();
  assert.deepEqual(useCompareStore.getState().running, { done: 1, cells: 2 });
  keepGrids([grid("blob:1")]);
  assert.deepEqual(revoked, []);
  keepGrids([grid("blob:2")]);
  assert.deepEqual(revoked, ["blob:1"]);
  const panel = readSrc("features/images/compare/compare-panel.tsx");
  assert.match(panel, /if \(made\.length && root\.current\?\.offsetParent\) set\(\{ open: true \}\);\s*else if \(made\.length\)\s*toast\.success\(/);
  assert.match(readSrc(PAGE), /^ {6}<CompareGridDialog \/>$/m);
});

test("a pick taken back before its load gives the connected model back", () => {
  for (const started of [false, true]) {
    let picked: string | null = "cloud:gpt-image";
    const cloudBeforePick = { current: null as string | null };
    const quantRevert = { current: null as object | null };
    const setExternalModelId = (id: string | null) => (picked = id);
    const leave = () =>
      handler<() => void>(PAGE, "leaveCloud", { externalModelId: picked, cloudBeforePick, quantRevert, setExternalModelId })();
    leave();
    quantRevert.current = {};
    leave();
    assert.equal(picked, null);
    if (started) cloudBeforePick.current = null;
    handler<(revert: object) => void>(PAGE, "revertPick", {
      returnToCloud: handler(PAGE, "returnToCloud", {
        cloudBeforePick,
        setExternalModelId,
      }),
      restoredRecipe: { current: null },
      pickRecipeSuperseded: { current: () => true },
    })({ prev: null });
    assert.equal(picked, started ? null : "cloud:gpt-image");
  }
  assert.match(readSrc(PAGE), /cloudBeforePick\.current = null;\s*setExternalModelId\(null\);/);
});

test("a model that cannot be loaded here gives the connected model back", () => {
  for (const inFlight of [false, true]) {
    const done: string[] = [];
    handler<() => void>(PAGE, "abandonPick", {
      quantRevert: { current: inFlight ? {} : null },
      revertPick: () => done.push("revert"),
      returnToCloud: () => done.push("cloud"),
    })();
    assert.deepEqual(done, [inFlight ? "revert" : "cloud"]);
  }
});

test("a file name that cannot be found gives the connected model back", async () => {
  for (const newer of [false, true]) {
    let returned = 0;
    await handler<(repo: string, quant: null) => Promise<boolean>>(PAGE, "loadGgufRepoPick", {
      pickGuard: { claim: () => 1, holds: () => !newer, isLatest: () => !newer },
      isMounted: { current: true },
      quantRevert: { current: null },
      modelSelectionAction: "load",
      runGgufRepoPick,
      resolveDiffusionGgufFilename: async () => null,
      returnToCloud: () => (returned += 1),
    })("org/new-GGUF", null);
    assert.equal(returned > 0, !newer);
  }
});
