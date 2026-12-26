// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The pages cannot load under stubs, so their own callbacks and effects run here against plain state.

import assert from "node:assert/strict";
import test from "node:test";

import * as imageDefaults from "../src/features/images/image-generation-defaults.ts";
import { loraPresetRecipe, pickRecipe } from "../src/features/images/lib/lora-preset.ts";
import { shouldApplyModelDefaults } from "../src/features/generation-presets/preset-policy.ts";
import { keptNumFrames, videoDurationOptions, videoFpsOptions } from "../src/features/video/video-fps.ts";
import * as recipes from "../src/lib/recipe-precision.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- the page's own closure, untyped here
type Scope = Record<string, any>;

/** Runs the page's own declarations; a setter the scope lacks stores its value in it. */
function openPage(path: string, declared: RegExp, effects: Record<string, string>, known: Scope): Scope {
  const tree = ts.createSourceFile(path, readSrc(path), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const code: string[] = [];
  const found: string[] = [];
  const visit = (node: ts.Node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && declared.test(node.name.text)) {
      code.push(`const ${node.getText(tree)};`);
      found.push(node.name.text);
    } else if (ts.isCallExpression(node) && node.expression.getText(tree) === "useEffect") {
      const name = Object.keys(effects).find((key) => node.getText(tree).includes(effects[key]!));
      if (name) {
        code.push(`const ${name} = ${node.arguments[0]!.getText(tree)};`);
        found.push(name);
      }
    }
    ts.forEachChild(node, visit);
  };
  visit(tree);
  const { outputText } = ts.transpileModule(`${code.join("\n")}\nreturn { ${found.join(", ")} };`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  });
  Object.assign(known, {
    useCallback: (fn: unknown) => fn,
    useRef: (current: unknown) => ({ current }),
    toast: { success() {}, info() {}, warning() {} },
    ...recipes,
  });
  const scope = new Proxy(known, {
    has: (target, key) => typeof key === "string" && (key in target || !(key in globalThis)),
    get: (target, key: string) =>
      key in target || typeof key === "symbol"
        ? target[key]
        : (next: unknown) => {
            const field = key.match(/^set([A-Z])(.*)/);
            if (!field) return;
            const name = field[1]!.toLowerCase() + field[2];
            target[name] = typeof next === "function" ? next(target[name]) : next;
          },
  });
  return new Function("scope", `with (scope) { ${outputText} }`)(scope);
}

function formClaims() {
  let id = 0;
  return {
    claimId: () => id,
    claim: () => {
      const before = id;
      const mine = ++id;
      return { commit() {}, release: () => void (id === mine && (id = before)) };
    },
  };
}

const { DEFAULT_GEN, defaultsFor } = imageDefaults;
const SDXL = "stabilityai/stable-diffusion-xl-base-1.0";
const FLUX = "black-forest-labs/FLUX.1-dev";
const image = { model: SDXL, model_kind: "pipeline", steps: 12, guidance: 5, width: 1024, height: 1024 };

function images() {
  const claims = formClaims();
  const form: Scope = {
    steps: 9,
    guidance: 0,
    status: null,
    supported: null,
    samplerOptions: [],
    loras: [],
    loraCapable: true,
    lorasRef: { current: [] },
    sortedLorasRef: { current: [] },
    quantRevert: { current: null },
    modelSelectionAction: "load",
    familyOverride: "auto",
    claimImageRecipe: claims.claim,
    imageFormClaimId: claims.claimId,
    isWorkflowEnabled: () => true,
    recipeWorkflowTab: () => "create",
    restorableSize: (width: number, height: number) => ({ width, height }),
    hiresBaseSize: () => null,
    xyGridCellSize: () => null,
    fastCfgEndFromRecipe: () => null,
    matchAspect: () => ({ key: "1:1", portrait: false }),
    restoredDetailer: () => ({ enabled: false }),
    restoredInpaintMaskOptions: () => ({}),
    enhanceRestoreFor: () => ({ prompt: "", enhance: null }),
    restoreInputsNote: () => null,
    CONDITIONED_WORKFLOW_INPUTS: {},
    literalPromptNotApplied: () => null,
    detailerNotApplied: () => [],
    sdControlsNotRestored: () => [],
    fastCfgNotApplied: () => [],
    clipPrecisionSelection: () => null,
    clipTextEncoderPrecisionSelection: () => null,
    ...imageDefaults,
    defaultSizeFor: () => null,
    cancelSeq: { current: 0 },
    statusTicket: { current: 0 },
    lastLoad: { current: null },
    pendingEvicted: { current: [] },
    lastLoadRevert: { current: null },
    pendingDeploy: { current: null },
    listDiffusionLoras: () => new Promise(() => {}),
    getDiffusionLoadProgress: async () => ({ phase: "ready" }),
    ownDiffusionStatus: (status: unknown) => status,
    loraPresetRecipe,
    pickRecipe,
  };
  const page = openPage(
    "features/images/images-page.tsx",
    /^(restoredRecipe|pickDefaults|heldLoraRecipe|pickRecipeSuperseded|revertPick|applyImagePresetParams|applyImageModelDefaults|restoreSettings|pollLoadProgress|prevLoraFamilyRef)$/,
    { familyLanded: "prevLoraFamilyRef.current = fam", cutSteps: "setSteps(maxSteps)" },
    form,
  );
  const values = () => ({ steps: form.steps, guidance: form.guidance });
  return {
    form,
    values,
    preset: page.applyImagePresetParams,
    restore: page.restoreSettings,
    pick(id: string, filename: string | null = null) {
      form.quantRevert.current ??= { prev: null, ...values() };
      page.applyImageModelDefaults(id, "auto", false, filename);
      return values();
    },
    async loaded(status: Scope = {}) {
      form.getDiffusionStatus = async () => ({ loaded: true, ...status });
      await page.pollLoadProgress();
      form.status = { loaded: true, ...status };
      page.familyLanded();
      assert.equal(form.quantRevert.current, null);
    },
    failed() {
      page.revertPick(form.quantRevert.current);
      form.quantRevert.current = null;
    },
    show(maxSteps: number | null) {
      form.maxSteps = maxSteps;
      page.cutSteps();
    },
  };
}

const RESTORED = { steps: 12, guidance: 5 };

test("Images: loading the restored picture's model keeps its steps and guidance", async () => {
  const { form, restore, pick } = images();
  form.lorasRef.current = [{ id: "org/lightning" }];
  form.sortedLorasRef.current = [{ id: "org/lightning", recommended_steps: 4, recommended_guidance: 1 }];
  restore(image);
  assert.deepEqual(pick(SDXL), RESTORED);

  // A model no table knows is loaded with the fallback recipe, then takes the one its status names.
  const unknown = images();
  const mine = { ...image, model: "/models/mine", steps: DEFAULT_GEN.steps };
  unknown.restore(mine);
  unknown.pick("/models/mine");
  await unknown.loaded({ repo_id: "/models/mine", base_repo: SDXL });
  assert.deepEqual(unknown.values(), { steps: DEFAULT_GEN.steps, guidance: 5 });
});

test("Images: a loaded model that runs fewer steps does not shorten the restored picture", async () => {
  for (const [typed, steps] of [[null, 12], [4, 4]]) {
    const page = images();
    page.restore(image);
    page.show(6);
    if (typed !== null) page.form.steps = typed;
    page.pick(SDXL);
    page.show(6);
    await page.loaded({ repo_id: SDXL });
    page.show(null);
    assert.equal(page.form.steps, steps);
  }
});

test("Images: any other model, and a second pick, still get their own defaults", async () => {
  const other = images();
  other.restore(image);
  assert.deepEqual(other.pick(FLUX), defaultsFor(FLUX));
  await other.loaded();
  assert.deepEqual(other.pick(SDXL), defaultsFor(SDXL));

  const again = images();
  again.restore(image);
  again.pick(SDXL);
  await again.loaded();
  assert.deepEqual(again.pick(SDXL), defaultsFor(SDXL));

  const preset = images();
  preset.restore(image);
  preset.preset({ steps: 20, guidance: 2 });
  assert.deepEqual(preset.pick(SDXL), defaultsFor(SDXL));

  const resident = images();
  resident.form.status = { loaded: true, repo_id: SDXL };
  resident.restore(image);
  assert.deepEqual(resident.pick(SDXL), defaultsFor(SDXL));
});

test("Images: the restored LoRAs outlive a model of another family being replaced", async () => {
  for (const [picked, family, kept] of [[SDXL, "sdxl", true], ["Qwen/Qwen-Image", "qwen-image", false]] as const) {
    const { form, restore, pick, loaded } = images();
    pick(FLUX);
    await loaded({ repo_id: FLUX, family: "flux.1" });
    restore({ ...image, loras: ["someone/style:0.8"] });
    pick(picked);
    await loaded({ repo_id: picked, family });
    assert.deepEqual(form.loras, kept ? [{ id: "someone/style", weight: 0.8 }] : [], picked);
  }
});

test("Images: a local GGUF picked by its full path keeps the restored recipe, its neighbour does not", () => {
  const local = { ...image, model: "/models", model_kind: "gguf", gguf_filename: "sdxl-mine.gguf" };
  const { restore, pick } = images();
  restore(local);
  assert.deepEqual(pick("/models/sdxl-mine.gguf", "sdxl-mine.gguf"), RESTORED);
  restore(local);
  assert.deepEqual(pick("/models/sdxl-other.gguf", "sdxl-other.gguf"), defaultsFor("/models/sdxl-other.gguf"));
});

test("Images: a load that failed or was cancelled can be picked again with the restored recipe", () => {
  const { restore, pick, failed, values } = images();
  restore(image);
  for (const id of [SDXL, FLUX, SDXL]) {
    pick(id);
    failed();
    assert.deepEqual(values(), RESTORED, id);
  }
  assert.deepEqual(pick(SDXL), RESTORED);
});

test("Images: choosing the restored picture's model again while it downloads keeps the recipe", async () => {
  const { restore, pick, loaded } = images();
  restore(image);
  pick(SDXL);
  assert.deepEqual(pick(SDXL), RESTORED);
  await loaded({ repo_id: SDXL });
  assert.deepEqual(pick(SDXL), defaultsFor(SDXL));
});

test("Images: the rollback of an earlier pick never lands on the restored recipe", () => {
  const { restore, pick, failed, values } = images();
  pick(FLUX);
  const mine = { ...image, ...defaultsFor(FLUX) };
  restore(mine);
  pick(SDXL);
  failed();
  assert.deepEqual(values(), { steps: mine.steps, guidance: mine.guidance });
});

const WAN = {
  steps: 50,
  guidance: 5,
  num_frames: 81,
  fps: 16,
  fps_choices: [10, 16, 24, 30],
  frame_step: 4,
  frame_offset: 1,
  duration_presets: [1, 2, 3, 4, 5],
  flow_shift: 3,
};
const LTX = { ...WAN, steps: 40, guidance: 4, num_frames: 121, fps: 24, fps_choices: [24, 25], flow_shift: 5 };
const clip = {
  model: "/cache/wan-snapshot",
  model_kind: "pipeline",
  steps: 7,
  guidance: 4,
  num_frames: 21,
  fps: 10,
  width: 832,
  height: 480,
};

function video() {
  const claims = formClaims();
  const form: Scope = {
    steps: 30,
    guidance: 3,
    numFrames: 25,
    durationIntentSeconds: 1,
    flowShift: null,
    familyOverride: "auto",
    quantRevert: { current: null },
    modelSeeded: { current: true },
    familySeeded: { current: true },
    resolutionChosen: { current: true },
    resolutionIntentRef: { current: [832, 480] },
    prevFamilyRef: { current: null },
    prevFpsRef: { current: 24 },
    prevLoadedModelRef: { current: null },
    videoPresets: { storedRecipe: false },
    claimVideoRecipe: claims.claim,
    videoFormClaimId: claims.claimId,
    ASPECT_RATIOS: {},
    CONDITIONING_INPUTS: {},
    fitVideoSize: (width: number, height: number) => [width, height],
    videoSizeAspect: () => ({ key: "16:9", portrait: false }),
    clipPrecisionSelection: () => null,
    clipTextEncoderPrecisionSelection: () => null,
    restoredClipDuration: () => null,
    explicitFamily: () => undefined,
    videoDefaultsKeyFor: (id: string) => id,
    videoDefaultsFor: (id: string) => (id.includes("wan") ? WAN : LTX),
    residentSteps: null,
    residentGuidance: null,
    formSettings: { current: null },
    sameSettings: () => true,
    closestDurationIndex: (options: { seconds: number }[], seconds: number) =>
      options.findIndex((o) => o.seconds === options.reduce((a, b) =>
        Math.abs(b.seconds - seconds) < Math.abs(a.seconds - seconds) ? b : a).seconds),
    keptNumFrames,
    shouldApplyModelDefaults,
  };
  const page = openPage(
    "features/video/video-page.tsx",
    /^(restoredClip|pickRecipeSuperseded|revertPick|applyVideoModelDefaults|restoreSettings)$/,
    { familyLanded: "prevFamilyRef.current = loadedFamily", modelLanded: "prevLoadedModelRef.current = loadedModelKey" },
    form,
  );
  const land = (family: string | null, defaults: typeof WAN | null) => {
    form.restoreStatusRef = { current: family ? { loaded: true, repo_id: family } : null };
    form.status = form.restoreStatusRef.current;
    form.loadedFamily = family;
    form.loadedModelKey = family;
    form.fpsOptions = videoFpsOptions(defaults as never);
    form.statusKnown = defaults !== null;
    form.familyDefaultFrames = defaults?.num_frames;
    form.defaultSteps = defaults?.steps;
    form.defaultGuidance = defaults?.guidance;
    form.defaultFlowShift = defaults?.flow_shift ?? null;
    form.defaultAudioFlowShift = null;
    form.fps = defaults?.fps ?? 24;
    form.setPickedFps = (fps: number) => void (form.fps = fps);
    const render = () => {
      form.durationOptions = videoDurationOptions([1, 2, 3, 4, 5], form.fps, 4, 1);
      page.familyLanded();
    };
    render();
    page.modelLanded();
    render();
    form.quantRevert.current = null;
  };
  const values = () => ({ steps: form.steps, guidance: form.guidance, frames: form.numFrames, fps: form.fps });
  land(null, null);
  return {
    form,
    land,
    values,
    restore: page.restoreSettings,
    pick(id: string, loadId = id) {
      form.quantRevert.current ??= { prev: null, steps: form.steps, guidance: form.guidance };
      page.applyVideoModelDefaults(id, "auto", loadId);
    },
  };
}

const CLIP = { steps: 7, guidance: 4, frames: 21, fps: 10 };

for (const [before, status] of [["nothing", null], ["another family", LTX]] as const) {
  test(`Video: with ${before} loaded, the restored clip's recipe outlives the load of its model`, () => {
    const { form, land, restore, pick, values } = video();
    if (status) land("ltx", status);
    restore(clip);
    pick("Wan-AI/wan", clip.model);
    assert.deepEqual([form.steps, form.guidance], [7, 4]);
    land(clip.model, WAN);
    assert.deepEqual(values(), CLIP);
    assert.equal(form.flowShift, WAN.flow_shift, "a shift the clip did not record follows the model");
  });
}

test("Video: a clip restored while its model is loading keeps its recipe too", () => {
  const { form, land, restore, pick, values } = video();
  land("ltx", LTX);
  land(null, null);
  pick("Wan-AI/wan", clip.model);
  restore(clip);
  land(clip.model, WAN);
  assert.deepEqual(values(), CLIP);
  assert.equal(form.flowShift, WAN.flow_shift);
  pick("Wan-AI/wan", clip.model);
  assert.deepEqual([form.steps, form.guidance], [50, 5], "a pick after the load is a new one");
});

test("Video: choosing the restored clip's model again while it downloads keeps the recipe", () => {
  const { land, restore, pick, values } = video();
  restore(clip);
  pick("Wan-AI/wan", clip.model);
  pick("Wan-AI/wan", clip.model);
  land(clip.model, WAN);
  assert.deepEqual(values(), CLIP);
});

test("Video: any other model, and a second pick, still get their own defaults", () => {
  const { land, restore, pick, values } = video();
  restore(clip);
  pick("Lightricks/ltx");
  land("ltx", LTX);
  assert.deepEqual(values(), { steps: 40, guidance: 4, frames: 121, fps: 24 });
  pick("Wan-AI/wan", clip.model);
  land(clip.model, WAN);
  assert.deepEqual(values(), { steps: 50, guidance: 5, frames: 81, fps: 16 });
});
