// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { readSrc } from "./helpers/kit.ts";
import { handler } from "./helpers/page-code.ts";
import * as metadata from "../src/features/images/lib/image-metadata.ts";
import { enhanceRestoreFor } from "../src/features/images/lib/prompt-enhance.ts";
import { restoredInpaintMaskOptions } from "../src/features/images/lib/inpaint-options.ts";
import { detailerNotApplied, restoredDetailer } from "../src/features/images/lib/detailer.ts";
import { fastCfgEndFromRecipe, fastCfgNotApplied } from "../src/features/images/lib/fast-cfg.ts";
import { DEFAULT_SIZE_LIMITS } from "../src/features/images/image-size.ts";
import { controlnetFromRecipe } from "../src/features/images/lib/controlnet-record.ts";
import { fullRecipeOf } from "../src/features/images/lib/draft-recipe.ts";
import { lorasFromRecipe } from "../src/features/images/lib/recipe-loras.ts";
import { recipeForm } from "../src/features/images/lib/recipe-form.ts";
import * as workflows from "../src/features/images/workflows.ts";
import { recipeModelToReload } from "../src/lib/recipe-precision.ts";
import { negativeFromRecord } from "../src/lib/negative-prompt-choice.ts";
import { isWorkflowEnabled } from "../src/features/images/stores/image-workflow-store.ts";

function restoreSettingsWith(negativeCapable: boolean, supported: string[] | null = null, externalModelId: string | null = null) {
  const source = readSrc("features/images/images-page.tsx");
  const tree = ts.createSourceFile(
    "images-page.tsx",
    source,
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  );
  let declaration = "";
  const visit = (node: ts.Node) => {
    if (
      ts.isVariableDeclaration(node) &&
      node.name.getText(tree) === "restoreSettings"
    )
      declaration = `const ${node.getText(tree)};`;
    ts.forEachChild(node, visit);
  };
  visit(tree);
  assert.ok(declaration);
  const { outputText } = ts.transpileModule(
    `${declaration}\nreturn restoreSettings;`,
    {
      compilerOptions: { target: ts.ScriptTarget.ES2022 },
    },
  );
  const state: Record<string, unknown> = {};
  const known: Record<string, unknown> = {
    useCallback: (fn: unknown) => fn,
    negativeCapable,
    negativeFromRecord,
    hiresRecordUsedNegative: () => false,
    sizeLimits: DEFAULT_SIZE_LIMITS,
    MIN_DIM: 256,
    recipeForm,
    controlnetFromRecipe,
    fullRecipeOf,
    lorasFromRecipe,
    sourceEpoch: { current: 0 },
    matchAspect: () => ({ key: "1:1", portrait: false }),
    restoreInputsNote: () => null,
    CONDITIONED_WORKFLOW_INPUTS: {},
    DEFAULT_SAMPLER: "default",
    AUTOMATIC_SCHEDULE: "automatic",
    samplerOptions: [],
    changeSamplerChoice: () => {},
    // Its return value is read, so it cannot be a recording no-op.
    enhanceRestoreFor,
    restoredInpaintMaskOptions,
    restoredDetailer,
    detailerNotApplied,
    fastCfgEndFromRecipe,
    fastCfgNotApplied,
    externalModelId,
    status: undefined,
    recipeModelToReload,
    restoredFrom: { current: null },
    takePrompt: (tool: string, next: string) => {
      state.setPromptFor = [tool, next];
      state.usedPrompts = { current: { [tool]: next } };
    },
    offeredWorkflows: () => null,
    recipeWorkflowTab: workflows.recipeWorkflowTab,
    recipeWorkflowLabel: workflows.recipeWorkflowLabel,
    isWorkflowEnabled,
    supported,
    toast: {
      success: (title: string) => (state.toastSuccess = title),
      warning: (title: string) => (state.toastWarning = title),
    },
  };
  // Unknown closure names become recording no-ops so new dependencies don't throw; real globals still resolve.
  const scope = new Proxy(known, {
    has: (target, key) =>
      typeof key === "string" && (key in target || !(key in globalThis)),
    get: (target, key) =>
      typeof key === "string" && key in target
        ? target[key]
        : (...args: unknown[]) => {
            state[key as string] = args.length > 1 ? args : args[0];
          },
  });
  const restore = new Function("scope", `with (scope) { ${outputText} }`)(
    scope,
  );
  return { restore, state, known };
}

test("restoring an image keeps its negative prompt while a model that ignores one is loaded", () => {
  const { restore, state } = restoreSettingsWith(false);
  restore({
    prompt: "a lighthouse",
    negative_prompt: "blurry, text",
    guidance: 5,
    steps: 30,
    seed: 7,
    width: 1024,
    height: 1024,
    workflow: "create",
  });
  assert.equal(state.setNegativeChoice, "blurry, text");
});

test("a guided picture without a recorded text restores an empty field, not the model's own text", () => {
  const image = { prompt: "a lighthouse", steps: 30, seed: 7, width: 1024, height: 1024, workflow: "create" };
  const { restore, state } = restoreSettingsWith(true);
  restore({ ...image, guidance: 5 });
  assert.equal(state.setNegativeChoice, "");
  restore({ ...image, guidance: 1 });
  assert.equal(state.setNegativeChoice, null);
});

test("restoring an enhanced FLUX.3 image sets the Enhance prompt toggle from its outcome", () => {
  const image = {
    prompt: "a cat",
    enhanced_prompt: "A ginger cat on a windowsill.",
    prompt_enhancement: "applied",
    guidance: 1,
    steps: 16,
    seed: 7,
    width: 1024,
    height: 1024,
    workflow: "create",
  };
  const asTyped = restoreSettingsWith(true);
  asTyped.restore(image);
  assert.deepEqual(asTyped.state.setPromptFor, ["create", "a cat"]);
  assert.equal(asTyped.state.setEnhanceOverride, true);

  const exact = restoreSettingsWith(true);
  exact.restore(image, true);
  assert.deepEqual(exact.state.setPromptFor, ["create", "A ginger cat on a windowsill."]);
  assert.equal(exact.state.setEnhanceOverride, false);

  const legacy = restoreSettingsWith(true);
  legacy.restore({ ...image, enhanced_prompt: undefined, prompt_enhancement: undefined });
  assert.equal("setEnhanceOverride" in legacy.state, false);
});

test("restoring an image-input recipe reopens its own tab and leaves the Create draft alone", () => {
  const cases: Array<[string, string]> = [
    ["img2img", "transform"],
    ["inpaint", "inpaint"],
    ["outpaint", "extend"],
    ["upscale", "upscale"],
    ["edit", "edit"],
    ["reference", "reference"],
    ["txt2img", "create"],
    ["controlnet", "create"],
  ];
  for (const [workflow, tab] of cases) {
    const { restore, state } = restoreSettingsWith(true);
    restore({ prompt: "a fox", guidance: 5, steps: 20, seed: 7, width: 1024, height: 1024, workflow, strength: 0.4 });
    assert.equal(state.setWorkflow, tab, workflow);
    assert.deepEqual(state.setPromptFor, [tab, "a fox"], workflow);
    assert.deepEqual(state.usedPrompts, { current: { [tab]: "a fox" } }, workflow);
  }
});

test("restoring a recipe whose tab the loaded model lacks applies nothing and warns", () => {
  const image = { prompt: "a fox", guidance: 5, steps: 20, seed: 7, width: 1024, height: 1024, workflow: "inpaint" };
  const lacking = restoreSettingsWith(true, ["create", "edit"]);
  assert.equal(lacking.restore(image), false);
  assert.match(String(lacking.state.toastWarning), /Inpaint, which the loaded model cannot run/);
  for (const key of ["setWorkflow", "setPromptFor", "setSeed", "setSteps", "toastSuccess"])
    assert.equal(key in lacking.state, false, key);
  const onProvider = restoreSettingsWith(true, ["create", "edit"], "external::p1::gpt-image");
  assert.equal(onProvider.restore(image), true);
  assert.equal(onProvider.state.setExternalModelId, null);
  const capable = restoreSettingsWith(true, ["create", "inpaint"]);
  assert.equal(capable.restore(image), true);
  assert.equal(capable.state.setWorkflow, "inpaint");
  assert.ok(capable.state.toastSuccess);
});

test("restoring a Create picture leaves the pictures waiting on the other tools", () => {
  const picture = { prompt: "a cat", guidance: 5, steps: 30, seed: 7, width: 1024, height: 1024 };
  const create = restoreSettingsWith(true);
  create.restore({ ...picture, workflow: "create", controlnet: "qwen-union:depth:0.4" });
  assert.equal("handleInitChange" in create.state, false);
  assert.equal("setReferenceImages" in create.state, false);
  assert.equal("setLocalizedLayer" in create.state, false);
  assert.equal(create.state.setDraftFirst, false);
  assert.deepEqual(
    [create.state.setControlnetId, create.state.setControlType, create.state.setControlStrength],
    ["qwen-union", "depth", 0.4],
  );

  const edit = restoreSettingsWith(true);
  edit.restore({ ...picture, workflow: "edit", reference_image_count: 1 });
  assert.equal(edit.state.handleInitChange, null);
  assert.deepEqual(edit.state.setReferenceImages, [""]);
});

test("a restored draft takes the full size back, a variation keeps the size it was made at", () => {
  const draft = {
    prompt: "a cat", guidance: 5, steps: 14, seed: 7, width: 768, height: 768, workflow: "create",
    draft: { width: 1024, height: 1024, steps: 28 },
  };
  const restored = restoreSettingsWith(true);
  restored.restore(draft);
  assert.deepEqual([restored.state.setWidth, restored.state.setSteps, restored.state.setDraftFirst], [1024, 28, true]);
  const varied = restoreSettingsWith(true);
  varied.restore(draft, true, "vary");
  assert.deepEqual([varied.state.setWidth, varied.state.setSteps, "setDraftFirst" in varied.state], [768, 14, false]);
});

function importForm() {
  const { restore, state, known } = restoreSettingsWith(true);
  const words: Record<string, string> = { create: "my sketch", edit: "add a hat" };
  const used = { current: { create: "old sketch", edit: "remove a hat" } };
  const saved: Record<string, string> = {};
  const actions: (() => void)[] = [];
  const notices: string[] = [];
  const dismissed: Array<string | number> = [];
  let nextToastId = 1;
  const block = "a lighthouse\nNegative prompt: blur\nSteps: 20, Seed: 381, Size: 768x512, Model: Example";
  const record = (title: string, options?: { action?: { onClick: () => void } }) => {
    const id = nextToastId++;
    notices.push(title);
    if (options?.action) actions.push(options.action.onClick);
    return id;
  };
  Object.assign(known, metadata, {
    restoreSettings: restore,
    latestPrompts: { current: words },
    usedPrompts: used,
    promptUndo: { current: {} },
    saveLastPrompt: (key: string, text: string) => { saved[key] = text; },
    useImageWorkflowStore: { getState: () => ({ workflow: "create" }) },
    setPromptFor: (id: string, next: string | ((now: string) => string)) => {
      words[id] = typeof next === "function" ? next(words[id]) : next;
    },
    toast: Object.assign(record, {
      success: record,
      warning: record,
      dismiss: (id?: string | number) => {
        if (id != null) dismissed.push(id);
      },
    }),
    importSeq: { current: 0 },
    statusRef: { current: undefined },
    loadedModelKey: () => null,
    isCloudRun: () => false,
    shiftNotApplied: () => [],
    hiresNotApplied: () => [],
    readEmbeddedRecipe: () => ({ recipe: JSON.stringify({ prompt: "a fox", workflow: "edit", schema_version: 1 }) }),
  });
  const page = "features/images/images-page.tsx";
  known.replacePrompt = handler(page, "replacePrompt", known);
  known.takePrompt = handler(page, "takePrompt", known);
  known.applyImportedRecipe = handler(page, "applyImportedRecipe", known);
  const paste = handler<(text: string) => Promise<boolean>>(page, "importSettingsFromText", known);
  const file = handler<(bytes: Uint8Array) => Promise<void>>(page, "importSettingsFromFile", known);

  return { words, used, saved, actions, notices, dismissed, state, known, paste, file, block, restore };
}

test("pasting parameters offers Undo after the model notice and keeps the size and seed", async () => {
  const { words, used, actions, notices, state, known, paste, block } = importForm();
  const pending = paste(block);
  words.create = "my sketch with clouds";
  assert.equal(await pending, true);
  assert.equal(words.create, "a lighthouse");
  assert.equal(used.current.create, words.create);
  assert.ok(notices.includes("Made with Example"));
  assert.equal(notices.at(-1), "Your text was replaced");
  actions.pop()!();
  assert.equal(words.create, "my sketch with clouds");
  assert.equal(used.current.create, "old sketch");
  assert.deepEqual([state.setWidth, state.setHeight, state.setSeed], [768, 512, "381"]);

  let workflow = "create";
  const addPicture = handler<(open: () => void) => void>("features/images/images-page.tsx", "withTypedWords", {
    ...known,
    latestIdeas: { current: {} },
    useImageWorkflowStore: { getState: () => ({ workflow }) },
    setPrompts: (update: (prev: typeof words) => typeof words) => Object.assign(words, update(words)),
  });
  addPicture(() => { workflow = "edit"; });
  assert.equal(words.edit, "my sketch with clouds");
});

test("a file import recovers only the reopened tool's draft", async () => {
  const { words, used, actions, file } = importForm();
  await file(new Uint8Array());
  assert.equal(words.edit, "a fox");
  actions.pop()!();
  assert.deepEqual(words, { create: "my sketch", edit: "add a hat" });
  assert.equal(used.current.edit, "remove a hat");
});

test("Undo for a previous import leaves later typing and subsequent imports alone", async () => {
  const { words, used, actions, paste, block } = importForm();
  await paste(block);
  words.create = "later typing";
  actions.pop()!();
  assert.equal(words.create, "later typing");
  assert.equal(used.current.create, "a lighthouse");

  await paste(block.replace("a lighthouse", "a ship"));
  await paste(block.replace("a lighthouse", "a boat"));
  assert.equal(actions.length, 1);
  actions.pop()!();
  assert.deepEqual([words.create, used.current.create], ["a boat", "a boat"]);
});

test("empty, identical, already used and unreadable text do not offer Undo", async () => {
  const { words, used, actions, paste, block } = importForm();
  for (const before of ["  ", "a lighthouse", "a boat "]) {
    words.create = before;
    used.current.create = "a boat";
    await paste(block);
    assert.equal(words.create, "a lighthouse");
    assert.equal(actions.length, 0);
  }
  words.create = "keep these words";
  assert.equal(await paste("Steps: 20, Seed: 7, Size: 768x512"), true);
  assert.deepEqual([words.create, used.current.create], ["keep these words", "a lighthouse"]);
  assert.equal(actions.length, 0);

  words.create = "";
  assert.equal(await paste("Steps: 20, Seed: 7, Size: 768x512"), true);
  assert.deepEqual([words.create, used.current.create], ["", "a lighthouse"]);
  assert.equal(actions.length, 0);
});

test("a superseded Undo notice is dismissed and cannot overwrite a newer draft or resurrect a cleared one", async () => {
  const { words, used, actions, dismissed, paste, restore, block } = importForm();
  await paste(block);
  assert.equal(actions.length, 1);
  words.create = "second draft";
  await paste(block);
  assert.equal(actions.length, 2);
  assert.equal(dismissed.length, 1);
  actions[0]();
  assert.deepEqual([words.create, used.current.create], ["a lighthouse", "a lighthouse"]);
  actions[1]();
  assert.deepEqual([words.create, used.current.create], ["second draft", "a lighthouse"]);

  const picture = { prompt: "a lighthouse", guidance: 5, steps: 14, seed: 7, width: 768, height: 768, workflow: "txt2img" };
  restore(picture, false, "restore");
  const priorUndo = actions.at(-1)!;
  words.create = "";
  restore(picture, false, "restore");
  priorUndo();
  assert.equal(words.create, "a lighthouse");

  words.create = "third draft";
  restore(picture, false, "restore");
  const beforeSwitch = dismissed.length;
  restore({ ...picture, prompt: "a canyon" }, false, "restore");
  assert.equal(dismissed.length, beforeSwitch + 1);
});

test("Restore and Vary offer Undo for unsent words, not for words that were already sent", async () => {
  const picture = { prompt: "a lighthouse", guidance: 5, steps: 14, seed: 7, width: 768, height: 768, workflow: "txt2img" };
  for (const via of ["restore", "vary"]) {
    const { words, used, saved, actions, notices, state, restore } = importForm();
    assert.equal(restore(picture, false, via), true);
    assert.deepEqual([words.create, used.current.create, saved["images:create"]], ["a lighthouse", "a lighthouse", "a lighthouse"]);
    assert.equal(notices.at(-1), "Your text was replaced");
    actions.pop()!();
    assert.deepEqual([words.create, used.current.create, state.setSteps], ["my sketch", "old sketch", 14]);
    assert.equal(saved["images:create"], "old sketch", "a reload still sees unsent words");

    words.create = "old sketch";
    restore(picture, false, via);
    assert.equal(words.create, "a lighthouse");
    assert.equal(actions.length, 0);
  }
});
