// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// One Studio serves several windows and devices: the Images page follows a model that another one loaded.

import assert from "node:assert/strict";
import test from "node:test";
import { loadedElsewhere, matchesRememberedModel } from "../src/features/images/image-model-recall.ts";
import type { GalleryImage } from "../src/features/images/api.ts";
import { DEFAULT_SIZE_LIMITS, fitSize, sizeLimitsFrom } from "../src/features/images/image-size.ts";
import { promptUpsamplerCapability } from "../src/features/images/lib/prompt-enhance.ts";
import { recipeForm } from "../src/features/images/lib/recipe-form.ts";
import { residentReloadTarget } from "../src/features/images/lib/engine-choice.ts";
import { restoredModelLanded } from "../src/lib/recipe-precision.ts";
import { readSrc } from "./helpers/kit.ts";
import ts from "./helpers/typescript.mjs";

const PAGE = "features/images/images-page.tsx";
const KLEIN = { repo_id: "black-forest-labs/FLUX.2-klein-4B", steps: 4, guidance: 1 };
const BASE = { repo_id: "black-forest-labs/FLUX.2-klein-base-4B", steps: 20, guidance: 5 };
type Model = typeof KLEIN;

/** The page's own status write and seeding effect over a small form. */
function openPage() {
  const tree = ts.createSourceFile(PAGE, readSrc(PAGE), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  let write = "";
  let keep = "";
  let seed = "";
  const visit = (node: ts.Node) => {
    if (ts.isVariableDeclaration(node) && node.name.getText(tree) === "setStatusIfNewest") {
      write = (node.initializer as ts.CallExpression).arguments[0]!.getText(tree);
    } else if (ts.isVariableDeclaration(node) && node.name.getText(tree) === "keepRestoredOn") {
      keep = (node.initializer as ts.CallExpression).arguments[0]!.getText(tree);
    } else if (ts.isCallExpression(node) && node.expression.getText(tree) === "useEffect" && node.getText(tree).includes("loadedElsewhere(")) {
      seed = node.arguments[0]!.getText(tree);
    }
    ts.forEachChild(node, visit);
  };
  visit(tree);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any -- the page's own closure, untyped here
  const page: Record<string, any> = {
    steps: 9,
    guidance: 0,
    status: null,
    busy: null,
    external: null,
    statusTicket: { current: 0 },
    seededModel: { current: { ref: null } },
    seededResident: { current: null },
    residentSeeded: { current: false },
    lastLoad: { current: null },
    restoredRecipe: { current: null },
    imagePresets: { storedRecipe: false },
    loadStartSize: null,
    ownStartSize: false,
    setStatus: (next: unknown) => (page.status = next),
    applyRecipe: (recipe: { steps: number; guidance: number }) => Object.assign(page, { steps: recipe.steps, guidance: recipe.guidance }),
    loadedElsewhere,
    matchesRememberedModel,
    residentReloadTarget,
    restoredModelLanded,
    recipeForm,
    fitSize,
    sizeLimitsFrom,
    promptUpsamplerCapability,
    sameSize: () => false,
    formSize: { current: { width: 1024, height: 1024 } },
    prevLoraFamilyRef: { current: null },
  };
  const scope = new Proxy(page, {
    has: (target, key) => typeof key === "string" && (key in target || !(key in globalThis)),
    get: (target, key) => (typeof key === "symbol" || key in target ? target[key as string] : () => undefined),
  });
  const { outputText } = ts.transpileModule(`const keepRestoredOn = ${keep};\nreturn { write: ${write}, seed: ${seed} };`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  });
  const { write: accept, seed: effect } = new Function("scope", `with (scope) { ${outputText} }`)(scope);
  const read = ({ repo_id, steps, guidance }: Model) => {
    page.localDefaultRecipe = { steps, guidance, width: 1024, height: 1024 };
    Object.assign(page, { residentDefaults: repo_id, residentSteps: steps, residentGuidance: guidance });
    accept(page.statusTicket.current, { loaded: true, repo_id, model_ref: repo_id, model_kind: "pipeline" });
    effect();
    return { steps: page.steps, guidance: page.guidance };
  };
  return { page, read, rerun: () => effect() };
}

function restored() {
  const recipe = { model: BASE.repo_id, model_kind: "pipeline", steps: 33, guidance: 3, width: 1024, height: 1024, workflow: "txt2img" };
  return { recipe, step: "waiting", shown: recipeForm(recipe as unknown as GalleryImage, DEFAULT_SIZE_LIMITS, null) };
}

const own = ({ steps, guidance }: Model) => ({ steps, guidance });

test("a model that another window or device loaded brings its own steps and guidance, each time", () => {
  const { read } = openPage();
  assert.deepEqual(read(KLEIN), own(KLEIN));
  assert.deepEqual(read(BASE), own(BASE));
  assert.deepEqual(read(KLEIN), own(KLEIN));
});

test("the same model read again, or loaded again elsewhere, keeps what the user set", () => {
  const { page, read } = openPage();
  read(KLEIN);
  Object.assign(page, { steps: 7, guidance: 2 });
  assert.deepEqual(read(KLEIN), { steps: 7, guidance: 2 });
  page.status = { loaded: false };
  assert.deepEqual(read(KLEIN), { steps: 7, guidance: 2 });
});

test("restored settings stay when their model is loaded elsewhere, and the next other model is followed again", () => {
  const { page, read } = openPage();
  read(KLEIN);
  page.restoredRecipe.current = restored();
  Object.assign(page, { steps: 33, guidance: 3 });
  assert.deepEqual(read(BASE), { steps: 33, guidance: 3 });
  assert.deepEqual(read(BASE), { steps: 33, guidance: 3 });
  assert.deepEqual(read(KLEIN), own(KLEIN));

  const first = openPage();
  first.page.restoredRecipe.current = restored();
  Object.assign(first.page, { steps: 33, guidance: 3 });
  assert.deepEqual(first.read(BASE), { steps: 33, guidance: 3 });
});

test("a model that this page loads keeps the settings of its pick", () => {
  const { page, read, rerun } = openPage();
  read(KLEIN);
  page.busy = "loading";
  rerun();
  Object.assign(page, { busy: null, steps: 28, guidance: 4, lastLoad: { current: { repoId: BASE.repo_id, kind: "pipeline" } } });
  assert.deepEqual(read(BASE), { steps: 28, guidance: 4 });
});

test("a running picture ends before the page follows, and a connected computer's form is left alone", () => {
  const { page, read, rerun } = openPage();
  read(KLEIN);
  page.busy = "generating";
  assert.deepEqual(read(BASE), own(KLEIN));
  page.busy = null;
  rerun();
  assert.deepEqual([page.steps, page.guidance], [20, 5]);
  page.external = { id: "other" };
  assert.deepEqual(read(KLEIN), own(BASE));
});

test("a size picked by hand stays when another window or device loads a model", () => {
  const { page, read } = openPage();
  const sizes: number[] = [];
  Object.assign(page, {
    sizeChosen: { current: false },
    applyRecipe: ({ width }: { width: number }) => sizes.push(width),
    setSteps: (steps: number) => (page.steps = steps),
    setGuidance: (guidance: number) => (page.guidance = guidance),
  });
  read(KLEIN);
  assert.deepEqual(sizes, [1024]);
  page.sizeChosen.current = true;
  assert.deepEqual(read(BASE), own(BASE));
  assert.deepEqual(sizes, [1024]);
  page.ownStartSize = true;
  read(KLEIN);
  assert.deepEqual(sizes, [1024, 1024], "settings saved for the model bring their size");
});
