// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The pages cannot load under stubs, so their own callbacks and effects run here against plain state.

import { pickReleasedWhileNewest } from "../src/features/images/lib/generate-gate.ts";
import { createPickGuard } from "../src/lib/diffusion-gguf-pick.ts";
import assert from "node:assert/strict";
import test from "node:test";

import { seedMatchResolution, seedReferenceResolution, sizeForModel, smallEditStart } from "../src/features/images/edit-conditioning.ts";
import * as imageDefaults from "../src/features/images/image-generation-defaults.ts";
import { DEFAULT_SIZE_LIMITS, fitSize, sizeLimitsFrom } from "../src/features/images/image-size.ts";
import { loraPresetRecipe, pickRecipe, recipeForLoras } from "../src/features/images/lib/lora-preset.ts";
import { withModelDefaults } from "../src/features/images/lib/submitted-form.ts";
import { overrideAfterFamilyChange, promptUpsamplerCapability } from "../src/features/images/lib/prompt-enhance.ts";
import { controlnetFromRecipe } from "../src/features/images/lib/controlnet-record.ts";
import { fullRecipeOf } from "../src/features/images/lib/draft-recipe.ts";
import { loadedSpeedControls } from "../src/features/images/lib/loaded-controls.ts";
import { recipeForm } from "../src/features/images/lib/recipe-form.ts";
import { lorasFromRecipe } from "../src/features/images/lib/recipe-loras.ts";
import { EMPTY_SHIFT, shiftFromRecipe } from "../src/features/images/lib/shift-choice.ts";
import { shouldApplyModelDefaults } from "../src/features/generation-presets/preset-policy.ts";
import * as loadedControls from "../src/features/images/lib/loaded-controls.ts";
import { clipLorasNotLoaded } from "../src/features/video/video-lora.ts";
import { keptNumFrames, videoDurationOptions, videoFpsOptions } from "../src/features/video/video-fps.ts";
import { reseedAction } from "../src/lib/failed-load-reseed.ts";
import { resolvedSelectValue } from "../src/lib/resolved-precision.ts";
import { clipPrecisionSelection, clipTextEncoderPrecisionSelection } from "../src/lib/clip-precision.ts";
import * as recipes from "../src/lib/recipe-precision.ts";
import { readSrc } from "./helpers/kit.ts";
import { restoredPrecisionOver } from "./helpers/restored-precision.ts";
import ts from "./helpers/typescript.mjs";

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- the page's own closure, untyped here
type Scope = Record<string, any>;

/** Runs the page's own declarations; a setter the scope lacks stores its value in it. */
function openPage(
  path: string, declared: RegExp, effects: Record<string, string>, known: Scope, rendered: string[] = [],
): Scope {
  const tree = ts.createSourceFile(path, readSrc(path), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const code: string[] = [];
  const found: string[] = [];
  const visit = (node: ts.Node) => {
    if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && declared.test(node.name.text)) {
      code.push(`const ${node.getText(tree)};`);
      found.push(node.name.text);
    } else if (ts.isIfStatement(node) && rendered.includes(node.expression.getText(tree))) {
      code.push(node.getText(tree));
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
    pageSize: { current: null },
    setPageSize: (size: unknown) => (form.pageSize.current = size),
    modelSelectionAction: "load",
    familyOverride: "auto",
    claimImageRecipe: claims.claim,
    imageFormClaimId: claims.claimId,
    isWorkflowEnabled: () => true,
    recipeWorkflowTab: () => "create",
    recipeForm,
    controlnetFromRecipe,
    fullRecipeOf,
    lorasFromRecipe,
    loadedSpeedControls,
    sourceEpoch: { current: 0 },
    sizeLimits: DEFAULT_SIZE_LIMITS,
    sizeLimitsFrom,
    fitSize,
    promptUpsamplerCapability,
    formSize: { get current() { return { width: form.width, height: form.height }; } },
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
    clipPrecisionSelection,
    clipTextEncoderPrecisionSelection,
    transformerQuant: "auto",
    textEncoderQuant: "auto",
    restoredFrom: { current: null },
    usedPrompts: { current: {} },
    ...imageDefaults,
    defaultSizeFor: () => null,
    cancelSeq: { current: 0 },
    statusTicket: { current: 0 },
    lastLoad: { current: null },
    seededModel: { current: { ref: null, restored: null } },
    pendingEvicted: { current: [] },
    lastLoadRevert: { current: null },
    pendingDeploy: { current: null },
    listDiffusionLoras: () => new Promise(() => {}),
    getDiffusionLoadProgress: async () => ({ phase: "ready" }),
    ownDiffusionStatus: (status: unknown) => status,
    loraPresetRecipe,
    pickRecipe,
    recipeForLoras,
    withModelDefaults,
    pendingRecalledGeneration: { current: null },
    imagePresetParams: {},
    ownSize: {},
    useMemo: (fn: unknown) => fn,
  };
  Object.assign(form, restoredPrecisionOver(form));
  const page = openPage(
    "features/images/images-page.tsx",
    /^(restoredRecipe|pickDefaults|samplerKeyOf|buildKeyOf|openModelKey|setStatusIfNewest|keepRestoredOn|heldLoraRecipe|followLoras|applyLoraRecipe|keptParams|pickRecipeSuperseded|revertPick|applyImagePresetParams|applyImageModelDefaults|restoreSettings|pollLoadProgress|prevLoraFamilyRef|bakedLorasFor|currentLoadAdvanced)$/,
    { familyLanded: "prevLoraFamilyRef.current = fam", lorasListed: "lorasRef.current = loras", loraRows: "followLoras()", otherModel: "[residentKey]", reseed: "handledFailedLoadReseed.current = failedLoadReseed" },
    form,
  );
  const values = () => ({ steps: form.steps, guidance: form.guidance });
  return {
    form,
    values,
    seededModel: form.seededModel,
    preset: page.applyImagePresetParams,
    loadOptions: page.currentLoadAdvanced,
    restore: page.restoreSettings,
    reseed: page.reseed,
    lorasListed: page.lorasListed,
    /** What a change of the LoRA rows does; an added row also applies its own recipe. */
    rows(next: Scope[], added?: Scope) {
      form.loras = next;
      if (added) page.applyLoraRecipe(added);
      page.lorasListed();
      page.loraRows();
      return values();
    },
    stored() {
      Object.assign(form.imagePresetParams, values());
      const { steps, guidance } = page.keptParams();
      return { steps, guidance };
    },
    pick(id: string, filename: string | null = null) {
      form.quantRevert.current ??= { prev: null, ...values() };
      page.applyImageModelDefaults(id, "auto", false, filename);
      return values();
    },
    async loaded(status: Scope = {}) {
      form.getDiffusionStatus = async () => ({ loaded: true, ...status });
      await page.pollLoadProgress();
      form.status = { loaded: true, ...status };
      form.residentPrecision();
      form.residentKey = JSON.stringify(status);
      page.otherModel();
      page.familyLanded();
      assert.equal(form.quantRevert.current, null);
    },
    failed() {
      page.revertPick(form.quantRevert.current);
      form.quantRevert.current = null;
    },
  };
}

test("Images: Ideogram 4.6 restores Match Image 1, not a custom size with the same dimensions", () => {
  const { form, restore } = images();
  form.recipeWorkflowTab = () => "edit";
  form.externalModelId = null;
  form.sizeLimits = { maxSide: 6272, maxPixels: 4096 ** 2 };
  const edit = { ...image, model: "ideogram-ai/Ideogram-4.6-dev", workflow: "edit", width: 768, height: 432 };
  restore({ ...edit, edit_match_source: true });
  assert.equal(form.editSizing, "source");
  restore(edit);
  assert.equal(form.editSizing, "custom");
});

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

test("Images: steps typed after a restore stay when its model is loaded", async () => {
  const page = images();
  page.restore(image);
  page.form.steps = 4;
  page.pick(SDXL);
  await page.loaded({ repo_id: SDXL });
  assert.equal(page.form.steps, 4);
});

test("Images: the seeding of a model loaded elsewhere is told that the restored picture's model landed", async () => {
  const { restore, loaded, seededModel, values } = images();
  restore(image);
  await loaded({ repo_id: SDXL, model_ref: SDXL });
  assert.equal(seededModel.current.restored, SDXL);
  assert.deepEqual(values(), RESTORED);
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

const PLAIN = { steps: 50, guidance: 4 };
const EIGHT = { steps: 8, guidance: 1 };
const FOUR = { steps: 4, guidance: 1 };
const speed = { id: "org/lightning", weight: 1 };
const four = { id: "Qwen-Image-Lightning-4steps", weight: 1 };
const style = { id: "me/style", weight: 1 };

async function qwenPage() {
  const page = images();
  const repo_id = "Qwen/Qwen-Image-2512";
  const status = { repo_id, family: "qwen-image", supports_lora: true, generation_defaults: PLAIN };
  page.form.sortedLoras = [{ id: speed.id, recommended_steps: 8 }];
  const load = async (change: Scope = {}) => {
    page.pick(repo_id);
    await page.loaded({ ...status, ...change });
    return page.values();
  };
  assert.deepEqual(await load(), PLAIN);
  return { ...page, status, load, repo_id };
}

test("Images: a speed LoRA that is taken out gives the steps and guidance back", async () => {
  const { form, rows, restore, preset, values } = await qwenPage();
  assert.deepEqual(rows([speed], speed), EIGHT);
  assert.deepEqual(rows([]), PLAIN, "trash");
  rows([speed], speed);
  assert.deepEqual(rows([{ ...speed, weight: 0 }]), PLAIN, "weight 0");
  assert.deepEqual(rows([{ ...speed, weight: 0.5 }]), EIGHT, "weight back up");
  assert.deepEqual(rows([style]), PLAIN, "another id");

  rows([style, speed], speed);
  assert.deepEqual(rows([speed]), EIGHT, "only the style LoRA left");
  rows([speed, four], four);
  assert.deepEqual(values(), FOUR);
  assert.deepEqual(rows([speed]), EIGHT, "the other speed LoRA is still there");
  assert.deepEqual(rows([]), PLAIN);

  Object.assign(form, { steps: 30, guidance: 3 });
  rows([speed], speed);
  assert.deepEqual(rows([]), { steps: 30, guidance: 3 }, "what was typed before");
  rows([speed], speed);
  form.steps = 12;
  assert.deepEqual(rows([]), { steps: 12, guidance: 3 }, "what was typed since stays");

  for (const own of [() => restore({ ...image, ...EIGHT, loras: ["org/lightning:1"] }), () => preset({ ...EIGHT, width: 1024, height: 1024 })]) {
    rows([speed], speed);
    own();
    assert.deepEqual(rows([]), EIGHT, "a restored picture or a preset");
  }
});

test("Images: the model's steps come back after a pick, a canceled pick and a reload with a speed LoRA in", async () => {
  const { form, rows, load, loaded, pick, failed, values, status, repo_id, lorasListed } = await qwenPage();
  rows([speed], speed);
  assert.deepEqual(await load(), EIGHT);
  assert.deepEqual(rows([]), PLAIN);

  rows([speed], speed);
  pick(repo_id);
  rows([]);
  await loaded(status);
  assert.deepEqual(values(), PLAIN, "taken out while the model loads");

  form.steps = 30;
  rows([speed], speed);
  pick(FLUX);
  rows([]);
  assert.deepEqual(values(), defaultsFor(FLUX));
  failed();
  assert.deepEqual(values(), { steps: 30, guidance: 4 }, "the model that stays");
  rows([speed], speed);
  pick(FLUX);
  failed();
  assert.deepEqual(values(), EIGHT);
  assert.deepEqual(rows([]), { steps: 30, guidance: 4 });

  // The same model comes back on an engine without LoRAs, then on one with them.
  rows([speed], speed);
  await loaded({ ...status, supports_lora: false });
  assert.deepEqual(values(), { steps: 30, guidance: 4 });
  form.loras = [speed];
  lorasListed();
  pick(FLUX);
  failed();
  assert.deepEqual(values(), { steps: 30, guidance: 4 });
  await loaded(status);
  assert.deepEqual(values(), EIGHT);
});

test("Images: a page that reopens without its speed LoRA does not keep that LoRA's steps", async () => {
  const { form, rows, stored, restore } = await qwenPage();
  rows([speed], speed);
  assert.deepEqual(stored(), PLAIN);
  form.steps = 12;
  assert.deepEqual(stored(), { ...PLAIN, steps: 12 });
  restore({ ...image, ...EIGHT, loras: ["org/lightning:1"] });
  assert.deepEqual(stored(), EIGHT);
});

test("Images: the steps of a speed LoRA stay only while that LoRA can run", async () => {
  const QWEN = "Qwen/Qwen-Image";
  const HUNYUAN = "hunyuanvideo-community/HunyuanImage-2.1-Diffusers";
  const FAST = { steps: 4, guidance: 1 };
  const own = { steps: 50, guidance: 3.5 };
  const start = () => {
    const page = images();
    page.form.loras = page.form.lorasRef.current = [{ id: "org/lightning", weight: 1 }];
    page.form.sortedLorasRef.current = [{ id: "org/lightning", recommended_steps: 4, recommended_guidance: 1 }];
    const land = async (repo_id: string, family: string, supports_lora: boolean) => {
      page.form.loraCapable = supports_lora;
      await page.loaded({ repo_id, family, supports_lora, ...(supports_lora ? {} : { generation_defaults: own }) });
      return page.values();
    };
    return { ...page, land };
  };

  const page = start();
  page.pick(QWEN);
  assert.deepEqual(await page.land(QWEN, "qwen-image", true), FAST);
  for (const round of ["first", "the same model again"]) {
    page.pick(HUNYUAN);
    assert.deepEqual(await page.land(HUNYUAN, "hunyuan-image", false), own, round);
    page.form.sortedLoras = [];
    page.lorasListed();
  }
  page.pick(QWEN);
  assert.deepEqual(await page.land(QWEN, "qwen-image", true), FAST);
  assert.equal(page.form.loras.length, 1);
  page.pick(FLUX);
  assert.deepEqual(await page.land(FLUX, "flux.1", true), defaultsFor(FLUX));
  assert.deepEqual(page.form.loras, []);

  const fresh = start();
  fresh.pick(HUNYUAN);
  assert.deepEqual(await fresh.land(HUNYUAN, "hunyuan-image", false), own);

  const restored = start();
  restored.pick(HUNYUAN);
  restored.restore({ ...image, ...FAST });
  assert.deepEqual(await restored.land(HUNYUAN, "hunyuan-image", false), FAST);

  const typed = start();
  typed.pick(HUNYUAN);
  typed.form.steps = 7;
  assert.deepEqual(await typed.land(HUNYUAN, "hunyuan-image", false), { ...own, steps: 7 });
});

const OTHER = { repo_id: "org/other", family: "other", supports_prompt_upsampler: true, conditioning: { max_output_side: 2048, max_output_pixels: 2048 * 2048, reference_resolutions: [512, 1024] } };
const OWN = { repo_id: SDXL, family: "own", supports_prompt_upsampler: true, conditioning: { dimension_multiple: 32, max_output_side: 2752, max_output_pixels: 2400 * 1792, reference_resolutions: [512, 1024, 2048] } };
const BIG_EDIT = { ...image, workflow: "edit", width: 2752, height: 1536, reference_resolution: 2048, max_shift: 1.5 };

async function modelBound(next: Scope, before: Scope | null, change: Scope = {}) {
  const { form, restore, pick, loaded } = images();
  Object.assign(form, {
    status: before && { loaded: true, ...before },
    sizeLimits: sizeLimitsFrom(before?.conditioning),
    shiftFromRecipe,
    recipeWorkflowTab: () => "edit",
    enhanceRestoreFor: () => ({ prompt: "", enhance: false }),
    seedReferenceResolution,
    seedMatchResolution,
    overrideAfterFamilyChange,
    EMPTY_SHIFT,
    keepReferenceDetail: false,
    seededBuild: null,
    shiftState: { key: "", value: EMPTY_SHIFT },
  });
  const page = () => {
    form.enhanceFamilyKey = form.status?.family ?? "";
    form.enhanceTrackKey = form.enhanceFamilyKey;
    return openPage(
      "features/images/images-page.tsx",
      /^(buildKeyOf|buildKey|samplerKeyOf|samplerModelKey|shiftValue|setShiftValue|setEnhanceOverride)$/,
      { familyChanged: "overrideAfterFamilyChange(prev, enhanceTrackKey)" },
      form,
      ["buildKey !== seededBuild", "keepReferenceDetail"],
    );
  };
  const start = page();
  Object.assign(form, { setShiftValue: start.setShiftValue, setEnhanceOverride: start.setEnhanceOverride });
  restore(BIG_EDIT);
  if (change.maxShift) form.setShiftValue({ ...EMPTY_SHIFT, maxShift: change.maxShift });
  Object.assign(form, change.form);
  pick(next.repo_id);
  await loaded(next);
  const now = page();
  now.familyChanged();
  return {
    size: `${form.width}x${form.height}`,
    sizing: form.editSizing,
    maxShift: now.shiftValue.maxShift,
    enhance: form.enhanceOverrideState?.on ?? null,
    detail: form.referenceResolution,
  };
}

test("Images: what was fitted to the model loaded before comes back with the restored picture's own model", async () => {
  const kept = { size: "2752x1536", sizing: "custom", maxShift: "1.5", enhance: false, detail: 2048 };
  assert.deepEqual(await modelBound(OWN, OTHER), kept);
  assert.deepEqual(await modelBound(OWN, null), kept);
});

test("Images: a restored Reference picture keeps its size on a model that raises small ones", async () => {
  const raising = (repo_id: string) => ({ ...OWN, loaded: true, repo_id, conditioning: { ...OWN.conditioning, edit_output_resolution: 2048 } });
  const opened = (form: Scope) => {
    form.workflow = "reference";
    form.conditioning = form.status.conditioning;
    openPage("features/images/images-page.tsx", /^(buildKeyOf|openModelKey|openModel|resized)$/, {}, form, ["resized"]);
    return [form.width, form.height];
  };
  const picture = { ...image, workflow: "reference", width: 512, height: 512 };
  for (const before of [raising(SDXL), raising("org/other"), null]) {
    const { form, restore, loaded } = images();
    Object.assign(form, { status: before, recipeWorkflowTab: () => "reference", sizeForModel, sizeChange: null, refit: false, external: null });
    restore(picture);
    if (before) assert.deepEqual(opened(form), [512, 512]);
    await loaded(raising(SDXL));
    assert.deepEqual(opened(form), [512, 512]);
    form.status = raising("org/third");
    assert.deepEqual(opened(form), [2048, 2048], "another model still raises it");
  }
  for (const [model_kind, via, picked] of [["connection", "restore", null], ["pipeline", "vary", "pc/qwen"], ["pipeline", "restore", "pc/qwen"]] as const) {
    const { form, restore } = images();
    Object.assign(form, {
      status: raising(SDXL), recipeWorkflowTab: () => "reference", sizeForModel, sizeChange: null, refit: false,
      externalModelId: picked, external: picked && {}, connectionForRestore: () => ({}), connectedModelId: () => "pc/qwen",
      connectedConditioning: () => null, offeredWorkflows: () => null, isCloudRun: () => false,
    });
    restore({ ...picture, model_kind }, false, via);
    form.external = form.externalModelId && {};
    assert.deepEqual(opened(form), [512, 512], `${model_kind} ${via}`);
  }
});

test("Images: a value changed after the restore stays, and what the model cannot do stays out", async () => {
  const form = { width: 1024, height: 768, referenceResolution: 512 };
  assert.deepEqual(await modelBound(OWN, OTHER, { maxShift: "1.7", form }), {
    size: "1024x768", sizing: "custom", maxShift: "1.7", enhance: false, detail: 512,
  });
  const small = { ...OWN, conditioning: { ...OTHER.conditioning, reference_resolutions: [1024] } };
  assert.deepEqual(await modelBound(small, OTHER), {
    size: "2048x1136", sizing: "source", maxShift: "1.5", enhance: false, detail: 1024,
  });
});

test("Images: a Match size and a Reference detail picked by hand stay with every model that has them", () => {
  const seed = (picks: { chosenMatch: number | null; chosenDetail: number | null }, maxSide: number, details: number[]) => {
    const form: Record<string, unknown> = {
      ...picks,
      seededBuild: null,
      keepReferenceDetail: false,
      referenceResolution: 1024,
      status: { loaded: true, conditioning: { reference_resolutions: details, max_output_side: maxSide, edit_output_resolution: 2048 } },
      resolutionFor: () => ({ width: 1024 }),
      sizeLimitsFrom: () => ({ maxSide }),
      smallEditStart,
      seedMatchResolution,
      seedReferenceResolution,
    };
    openPage("features/images/images-page.tsx", /^(buildKeyOf|buildKey)$/, {}, form, ["buildKey !== seededBuild"]);
    return [form.matchResolution, form.referenceResolution];
  };
  assert.deepEqual(seed({ chosenMatch: null, chosenDetail: null }, 2752, [512, 1024]), [2048, 1024]);
  assert.deepEqual(seed({ chosenMatch: 512, chosenDetail: 512 }, 2752, [512, 1024]), [512, 512]);
  assert.deepEqual(seed({ chosenMatch: 2048, chosenDetail: 2048 }, 1536, [512, 1024]), [1536, 1024]);
});

test("Images: a third model takes its own values, not the restored ones", async () => {
  const third = { ...OWN, repo_id: "org/third", family: "third" };
  const { maxShift, enhance, detail } = await modelBound(third, OTHER);
  assert.deepEqual({ maxShift, enhance, detail }, { maxShift: "", enhance: null, detail: 1024 });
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

const A_GGUF = {
  ...image, model: "org/a-GGUF", model_kind: "gguf", gguf_filename: "a-Q4_K_M.gguf",
  transformer_quant: null, text_encoder_quant: null, sampler: "euler",
};
const Q4 = { filename: "a-Q4_K_M.gguf" };
const sent = (options: Scope) => [options.transformer_quant, options.text_encoder_quant];

function restoredOverOther(status: Scope | null) {
  const page = images();
  const { form } = page;
  const saved: string[] = [];
  Object.assign(form, {
    status,
    splitComponentFileList: () => [],
    vaeFile: "",
    selectedGpu: "auto",
    gpuChoices: [],
    fastCfgOn: true,
    snapback: true,
    recipeWorkflowTab: () => "edit",
    samplerOptions: status ? [{ id: "euler" }] : [],
    setFastCfgOn: () => saved.push("fast CFG"),
    setSnapback: () => saved.push("snapback"),
    setDetailerOptions: () => saved.push("detailer"),
    changeSamplerChoice: () => saved.push("sampler"),
    showFastCfg: (on: boolean | null) => (form.fastCfgOn = on ?? true),
    showSnapback: (on: boolean | null) => (form.snapback = on ?? true),
    restoredDetailer: () => ({ enabled: true, options: {} }),
    readDetailerOptions: () => ({}),
  });
  page.restore(A_GGUF);
  return { ...page, saved };
}

test("Images: a restored picture's precision is sent for its own model and no other", async () => {
  const { form, loadOptions, loaded, pick, failed } = restoredOverOther(null);
  assert.deepEqual([form.transformerQuant, form.textEncoderQuant], ["none", "none"]);
  assert.deepEqual(sent(loadOptions("org/a-GGUF", true, false, Q4)), ["none", "none"]);
  for (const [repo, file] of [[FLUX], ["org/a-GGUF", { filename: "a-Q8_0.gguf" }]] as const)
    assert.deepEqual(sent(loadOptions(repo, true, false, file)), [undefined, undefined], repo);
  pick(FLUX);
  failed();
  assert.deepEqual(sent(loadOptions("org/a-GGUF", true, false, Q4)), ["none", "none"]);
  assert.equal(form.fastCfgOn, false);
  pick(FLUX);
  form.lastLoad.current = { repoId: FLUX };
  await loaded({ repo_id: FLUX });
  assert.deepEqual([form.transformerQuant, form.textEncoderQuant], ["auto", "auto"]);
  assert.deepEqual([form.fastCfgOn, form.snapback, form.restoredSampler], [true, true, null]);
  form.transformerQuant = "none";
  assert.equal(loadOptions(SDXL).transformer_quant, "none", "a choice made after that is the user's");
});

test("Images: the restored picture's own model keeps the restored settings once it is loaded", async () => {
  const { form, loaded, pick } = restoredOverOther(null);
  pick("org/a-GGUF", Q4.filename);
  form.lastLoad.current = { repoId: "org/a-GGUF", ...Q4 };
  await loaded({ repo_id: "org/a-GGUF", model_kind: "gguf", gguf_filename: Q4.filename });
  assert.deepEqual([form.transformerQuant, form.fastCfgOn, form.snapback], ["none", false, false]);
  assert.equal(form.restoredSampler.sampler, "euler");
});

test("Images: a restore changes no saved setting while another model is loaded", () => {
  const { saved, form } = restoredOverOther({ loaded: true, repo_id: FLUX });
  assert.deepEqual(saved, []);
  assert.equal(form.restoredSampler.sampler, "euler");
  assert.deepEqual(form.residentPrecision(), { transformerQuant: "auto", textEncoderQuant: "auto" }, "no reload is offered");
  const own = restoredOverOther({ loaded: true, repo_id: "org/a-GGUF", model_kind: "gguf", gguf_filename: Q4.filename });
  assert.deepEqual(own.saved, ["sampler"]);
});

function reseedAfterFailure(form: Scope, reseed: () => void) {
  Object.assign(form, {
    reseedAction,
    resolvedSelectValue,
    resolvedFamilyOverrideSelection: () => null,
    resolvedRequestSelectValue: () => null,
    int8AttentionSelection: () => null,
    loraFuseSelection: () => null,
    failedLoadReseed: (form.failedLoadReseed ?? 0) + 1,
    handledFailedLoadReseed: { current: 0 },
  });
  reseed();
}
const requested = (value: string) => ({ value, source: "requested", requested: value });

test("Images: a precision set back by hand to the restored value is the user's own", () => {
  const { form, loadOptions } = restoredOverOther(null);
  form.transformerQuant = "int8";
  form.residentPrecision();
  form.transformerQuant = "none";
  assert.deepEqual(sent(loadOptions(FLUX)), ["none", undefined]);
  assert.deepEqual(sent(loadOptions("org/a-GGUF", true, false, Q4)), ["none", "none"]);
});

test("Images: a failed load of another model keeps the restored precision", () => {
  for (const resident of [null, { loaded: true, repo_id: SDXL, resolved: { transformer_quant: requested("int8"), text_encoder_quant: requested("fp8") } }]) {
    const { form, loadOptions, reseed } = restoredOverOther(resident);
    form.status ??= { loaded: false };
    reseedAfterFailure(form, reseed);
    assert.deepEqual([form.transformerQuant, form.textEncoderQuant], ["none", "none"]);
    assert.deepEqual(sent(loadOptions("org/a-GGUF", true, false, Q4)), ["none", "none"]);
    assert.deepEqual(sent(loadOptions(FLUX)), resident ? ["int8", "fp8"] : [undefined, undefined]);
  }
  const { form, reseed } = images();
  Object.assign(form, { transformerQuant: "fp8", status: { loaded: false } });
  reseedAfterFailure(form, reseed);
  assert.equal(form.transformerQuant, "auto");
});

test("Images: another model shows the saved detailer options again, also after a connection's picture", async () => {
  const { form, pick, loaded, restore } = restoredOverOther(null);
  restore({ ...A_GGUF, model_kind: "connection" });
  Object.assign(form, { readDetailerOptions: () => ({ saved: true }), detailerOptionsState: {} });
  pick(FLUX);
  form.lastLoad.current = { repoId: FLUX };
  await loaded({ repo_id: FLUX });
  assert.deepEqual([form.detailerOptionsState, form.fastCfgOn, form.snapback], [{ saved: true }, true, true]);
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
    durationChosen: { current: false },
    resolutionIntentRef: { current: [832, 480] },
    prevFamilyRef: { current: null },
    prevFpsRef: { current: 24 },
    prevLoadedModelRef: { current: null },
    videoPresets: { storedRecipe: false },
    claimVideoRecipe: claims.claim,
    videoFormClaimId: claims.claimId,
    selectedGpu: "auto",
    gpuChoices: [],
    oversizedLoadOnce: { current: false },
    ASPECT_RATIOS: {},
    CONDITIONING_INPUTS: {},
    fitVideoSize: (width: number, height: number) => [width, height],
    videoSizeAspect: () => ({ key: "16:9", portrait: false }),
    clipPrecisionSelection,
    clipTextEncoderPrecisionSelection,
    transformerQuant: "auto",
    textEncoderQuant: "auto",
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
    clipLorasNotLoaded,
    ...loadedControls,
    cloudBeforePick: { current: "" },
  };
  Object.assign(form, restoredPrecisionOver(form));
  const page = openPage(
    "features/video/video-page.tsx",
    /^(restoredClip|restoredClipLanded|pickRecipeSuperseded|revertPick|applyVideoModelDefaults|restoreSettings|loadControlsRef|currentLoadAdvanced)$/,
    { familyLanded: "prevFamilyRef.current = loadedFamily", modelLanded: "prevLoadedModelRef.current = loadedModelKey", reseed: "handledFailedLoadReseed.current = failedLoadReseed" },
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
    reseed: page.reseed,
    loadOptions: page.currentLoadAdvanced,
    loaded(status: Scope) {
      form.status = { loaded: true, ...status };
      form.residentPrecision();
    },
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

test("Video: a clip keeps its recipe when another window loads its model", () => {
  for (const resident of [LTX, null]) {
    const { form, land, restore, values } = video();
    if (resident) land("ltx", resident);
    restore(clip);
    land(clip.model, WAN);
    assert.deepEqual(values(), CLIP);
    assert.equal(form.flowShift, WAN.flow_shift);
  }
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

test("Video: a length the user chose outlives a change of the model family, an untouched one does not", () => {
  for (const chosen of [true, false]) {
    const { form, land, values } = video();
    land("ltx", LTX);
    assert.equal(values().frames, 121);
    Object.assign(form, { durationIntentSeconds: 2, numFrames: 49, durationChosen: { current: chosen } });
    form.familySeeded = { current: false };
    land("wan", WAN);
    assert.equal(values().frames, chosen ? 33 : 81);
    form.familySeeded = { current: false };
    land("ltx", LTX);
    assert.equal(values().frames, chosen ? 49 : 121);
  }
  assert.match(readSrc("features/video/video-page.tsx"), /durationChosen\.current = true;\s*setDurationIntentSeconds\(frames \/ fps\);/);
});

test("Video: a restored clip's precision is sent for its own model and no other", () => {
  const { form, restore, loadOptions, loaded } = video();
  restore({ ...clip, transformer_quant: "int8", text_encoder_quant: "fp8" });
  assert.deepEqual(sent(loadOptions("Wan-AI/wan", { kind: "pipeline", displayRepoId: clip.model })), ["int8", "fp8"]);
  assert.deepEqual(sent(loadOptions("Lightricks/ltx", { kind: "pipeline" })), [undefined, undefined]);
  loaded({ repo_id: "Lightricks/ltx" });
  assert.deepEqual([form.transformerQuant, form.textEncoderQuant], ["auto", "auto"]);
});

test("Video: a GGUF from an MP4 keeps its recipe when picking the same file, including in distilled/", () => {
  const model = "unsloth/LTX-2.5-GGUF";
  const gguf_filename = "ltx-2.5-22b-distilled-UD-Q4_K_XL";
  const saved = { ...clip, model, model_kind: "gguf", gguf_filename, text_encoder_quant: "int8" };
  for (const folder of ["", "distilled/"]) {
    const filename = folder + gguf_filename + ".gguf";
    const resident = { loaded: true, repo_id: model, model_kind: "gguf", gguf_filename: filename };
    assert.equal(recipes.recipeModelToReload(saved, resident), null);
    const { restore, pick, values, loadOptions, land } = video();
    restore(saved);
    pick(model + "/" + filename);
    assert.equal(values().steps, saved.steps);
    assert.equal(values().guidance, saved.guidance);
    assert.equal(loadOptions(model, { kind: "gguf", filename }).text_encoder_quant, "int8");
    land(model, LTX);
    assert.equal(values().steps, saved.steps);
    assert.equal(values().guidance, saved.guidance);
    assert.match(recipes.recipeModelReloadNote(saved, "clip"), /UD-Q4_K_XL\.gguf is not loaded/);
    assert.equal(recipes.recipeModelToReload(saved, { ...resident, gguf_filename: "other.gguf" }), model);
    assert.equal(recipes.pickRunsRecipe(saved, model + "/other.gguf"), false);
    assert.equal(recipes.pickRunsRecipe(saved, model + "-other/" + filename), false);
    assert.equal(recipes.pickRunsRecipe(saved, "other/repo/" + filename), false);
    assert.equal(recipes.pickRunsRecipe({ ...saved, gguf_filename: filename }, model + "/other/" + filename), false);
  }
});

test("Video: a safetensors file from an MP4 is found in its folder, an ending is never invented for it", () => {
  const model = "org/video-files";
  const saved = { model, model_kind: "single_file", gguf_filename: "wan_fp8.safetensors" };
  assert.equal(recipes.pickRunsRecipe(saved, `${model}/split_files/wan_fp8.safetensors`), true);
  assert.equal(recipes.pickRunsRecipe(saved, `${model}/split_files/other.safetensors`), false);
  const resident = { loaded: true, repo_id: model, model_kind: "single_file" };
  assert.equal(recipes.recipeModelToReload(saved, { ...resident, gguf_filename: "split_files/wan_fp8.safetensors" }), null);
  assert.equal(recipes.recipeModelToReload(saved, { ...resident, gguf_filename: "split_files/other.safetensors" }), model);
});

test("Video: a failed load of another model keeps the restored precision", () => {
  const { form, restore, loadOptions, reseed } = video();
  form.status = { loaded: false };
  restore({ ...clip, transformer_quant: "int8", text_encoder_quant: "fp8" });
  reseedAfterFailure(form, reseed);
  assert.deepEqual(sent(loadOptions("Wan-AI/wan", { kind: "pipeline", displayRepoId: clip.model })), ["int8", "fp8"]);
  assert.deepEqual(sent(loadOptions("Lightricks/ltx", { kind: "pipeline" })), [undefined, undefined]);
});

test("Video: a cancelled pick gives back the size too, unless another one was chosen meanwhile", () => {
  // Choosing the size the pick already shows is a choice too.
  for (const chosen of [null, [960, 544], [1280, 704]]) {
    const { form, pick } = video();
    const page = openPage("features/video/video-page.tsx", /^(revertPick|applySize)$/, {}, form);
    form.savedSettingsFor = () => ({ steps: 8, guidance: 1, width: 1280, height: 704 });
    form.showResolution = (size: number[]) => void (form.resolutionIntentRef.current = size);
    form.setResolutionIntent = form.showResolution;
    form.restoredSizeRef = { current: false };
    pick("org/one");
    pick("org/two");
    assert.deepEqual([form.steps, form.guidance, ...form.resolutionIntentRef.current], [8, 1, 1280, 704]);
    if (chosen) page.applySize(...chosen);
    page.revertPick(form.quantRevert.current);
    assert.deepEqual([form.steps, form.guidance, ...form.resolutionIntentRef.current], [30, 3, ...(chosen ?? [832, 480])]);
  }
});

test("Video: leaving the page at the download question undoes the pick, a newer pick keeps its own", async () => {
  for (const [end, undone] of [["release", 1], ["claim", 0], ["cancel", 0]] as const) {
    const pickGuard = createPickGuard();
    const reverted: unknown[] = [];
    const picked = { prev: null };
    const form: Scope = {
      pickGuard, pickReleasedWhileNewest,
      pickSeq: { current: 0 },
      quantRevert: { current: picked },
      revertPick: (revert: unknown) => reverted.push(revert),
      dismissLoadAnyway: () => undefined, holdForLoad: () => ({}), releaseLoad: () => undefined,
      pendingStagedLoad: { current: null }, stagedLoadDeferred: { current: false },
      stagedQuantRevert: { current: null }, pendingConsent: { current: null },
      pickToast: { dismissAll: () => undefined, dismiss: () => undefined, show: () => "toast" },
      currentLoadAdvanced: () => ({}),
      downloadRepoIdFor: () => "org/one", currentMediaCatalog: () => ({ video: [] }),
      getHfToken: () => null, hfApiToken: () => null, videoLoraKind: () => false,
      gpuSelectionKey: () => "auto",
      getVideoDownloadPlan: async () => ({ entries: [{}] }),
      diffusionStagingEntries: (entries: unknown[]) => entries,
      requestConsent: async () => {
        form.pendingConsent.current.abort();
        pickGuard[end]();
        return null;
      },
    };
    const page = openPage("features/video/video-page.tsx", /^(planLoad|loadOrStage)$/, {}, form);
    assert.equal(await page.loadOrStage("org/one", { kind: "pipeline" }, "hub", pickGuard.claim()), true);
    assert.equal(reverted.length, undone, end);
    assert.equal(form.quantRevert.current, undone ? null : picked, end);
  }
});
