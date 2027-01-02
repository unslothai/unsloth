// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  DEFAULT_RESOLUTION,
  defaultSizeFor,
  resolutionFor,
  sameSize,
  startSizeAfterPick,
} from "../src/features/images/image-generation-defaults.ts";
import { recipeForPick } from "../src/features/images/lib/connected-models.ts";
import { tierSettings } from "../src/features/images/lib/quality-tiers.ts";
import { effect, handler } from "./helpers/page-code.ts";

const QWEN21 = "Qwen/Qwen-Image-2.1";

test("a quantised Qwen-Image-2.1 pipeline defaults to 512", () => {
  for (const scheme of ["fp8", "int8", "fp8_dynamic", "nvfp4"]) {
    const size = resolutionFor(QWEN21, {
      modelKind: "pipeline",
      transformerQuant: scheme,
    });
    assert.deepEqual(size, { width: 512, height: 512 }, scheme);
  }
});

test("the single-file FP8 route gets it too", () => {
  // Hosted FP8 checkpoints load as single_file, not pipeline.
  assert.deepEqual(
    resolutionFor("unsloth/Qwen-Image-2.1-FP8", {
      modelKind: "single_file",
      transformerQuant: "fp8",
    }),
    { width: 512, height: 512 },
  );
});

test("a Qwen-Image-2.1 GGUF keeps 1024", () => {
  // base_repo still has the family substring, so kind must exclude GGUF.
  assert.deepEqual(
    resolutionFor(QWEN21, { modelKind: "gguf", transformerQuant: "int8" }),
    DEFAULT_RESOLUTION,
  );
});

test("a dense Qwen-Image-2.1 keeps 1024", () => {
  for (const scheme of ["off", "none", "", null, undefined]) {
    assert.deepEqual(
      resolutionFor(QWEN21, {
        modelKind: "pipeline",
        transformerQuant: scheme,
      }),
      DEFAULT_RESOLUTION,
      String(scheme),
    );
  }
});

test("other families keep 1024 even when quantised", () => {
  for (const repo of [
    "black-forest-labs/FLUX.1-dev",
    "Qwen/Qwen-Image",
    "Tongyi-MAI/Z-Image-Turbo",
  ]) {
    assert.deepEqual(
      resolutionFor(repo, { modelKind: "pipeline", transformerQuant: "int8" }),
      DEFAULT_RESOLUTION,
      repo,
    );
  }
});

test("an unloaded or unknown model keeps 1024", () => {
  assert.deepEqual(
    resolutionFor("", { modelKind: null, transformerQuant: null }),
    DEFAULT_RESOLUTION,
  );
});

test("SDXL-Turbo defaults to its native 512 on every build", () => {
  for (const repo of [
    "stabilityai/sdxl-turbo",
    "unsloth/sdxl-turbo",
    "local/SDXL_Turbo",
  ]) {
    for (const build of [
      { modelKind: "pipeline", transformerQuant: null },
      { modelKind: "pipeline", transformerQuant: "int8" },
      { modelKind: "single_file", transformerQuant: "fp8" },
      { modelKind: "gguf", transformerQuant: null },
    ]) {
      assert.deepEqual(
        resolutionFor(repo, build),
        { width: 512, height: 512 },
        `${repo} ${build.modelKind}`,
      );
    }
  }
});

test("SDXL base keeps 1024", () => {
  for (const repo of [
    "stabilityai/stable-diffusion-xl-base-1.0",
    "unsloth/sdxl-base",
  ]) {
    assert.deepEqual(
      resolutionFor(repo, { modelKind: "pipeline", transformerQuant: null }),
      DEFAULT_RESOLUTION,
      repo,
    );
  }
});

test("a load that renders on the CPU starts at the size the backend names", () => {
  const cpu = { width: 512, height: 512 };
  const build = { modelKind: "gguf", transformerQuant: null, defaultSize: cpu };
  assert.deepEqual(resolutionFor("unsloth/FLUX.2-klein-4B-GGUF", build), cpu);
  assert.deepEqual(resolutionFor("unsloth/MiniMax-H3-Image-GGUF", build), cpu);
  // A card (CUDA, ROCm, Vulkan, Metal) names none.
  for (const defaultSize of [null, undefined]) {
    assert.deepEqual(
      resolutionFor("unsloth/FLUX.2-klein-4B-GGUF", { ...build, defaultSize }),
      DEFAULT_RESOLUTION,
    );
  }
});

test("a finished pick moves only a size the page put there", () => {
  const cpu = { width: 512, height: 512 };
  const fromPage = (width: number, height: number, fromLoad = false) => ({ width, height, fromLoad });
  const started = { ...cpu, fromLoad: true };
  // Fresh form, and MiniMax-H3-Image's own 2048 filled in by the pick.
  assert.deepEqual(startSizeAfterPick(DEFAULT_RESOLUTION, fromPage(1024, 1024), cpu, DEFAULT_RESOLUTION), started);
  assert.deepEqual(
    startSizeAfterPick({ width: 2048, height: 2048 }, fromPage(2048, 2048), cpu, DEFAULT_RESOLUTION),
    started,
  );
  assert.equal(startSizeAfterPick({ width: 768, height: 768 }, null, cpu, DEFAULT_RESOLUTION), null);
  assert.equal(startSizeAfterPick(DEFAULT_RESOLUTION, null, cpu, DEFAULT_RESOLUTION), null);
  assert.equal(startSizeAfterPick({ width: 768, height: 768 }, fromPage(1024, 1024), cpu, DEFAULT_RESOLUTION), null);
  assert.equal(startSizeAfterPick(cpu, started, cpu, DEFAULT_RESOLUTION), null);
});

test("a load that names no size changes nothing, except to undo an earlier CPU start", () => {
  const cpu = { width: 512, height: 512, fromLoad: true };
  for (const named of [null, undefined]) {
    assert.equal(
      startSizeAfterPick(DEFAULT_RESOLUTION, { ...DEFAULT_RESOLUTION, fromLoad: false }, named, DEFAULT_RESOLUTION),
      null,
    );
    assert.equal(startSizeAfterPick(cpu, null, named, DEFAULT_RESOLUTION), null);
    assert.deepEqual(startSizeAfterPick(cpu, cpu, named, DEFAULT_RESOLUTION), {
      ...DEFAULT_RESOLUTION,
      fromLoad: false,
    });
    // SDXL-Turbo is a 512 px model everywhere.
    assert.equal(startSizeAfterPick(cpu, cpu, named, resolutionFor("stabilityai/sdxl-turbo", {})), null);
  }
});

test("cancelling a model pick restores the previous canvas, but never over a new size choice", () => {
  const source = readFileSync(new URL("../src/features/images/images-page.tsx", import.meta.url), "utf8");
  const pick = source.slice(source.indexOf("const applyImageModelDefaults ="), source.indexOf("const [loadToast]"));
  assert.match(pick, /revert\?\.canvas \?\? \{/);
  assert.ok(pick.indexOf("revert.canvas =") > pick.indexOf("if (nativeSize)"));
  const rollback = source.slice(source.indexOf("const revertPick ="), source.indexOf("const [pendingModelDefaults"));
  assert.match(rollback, /if \(!pickRecipeSuperseded[\s\S]+if \(r.canvas\)/);
  for (const field of ["width", "height", "aspect", "portrait"]) {
    assert.ok(rollback.includes(`(r.canvas.${field})`), field);
  }
  assert.match(source, /const chooseSize = useCallback[^}]*quantRevert.current.canvas = undefined/);
});

test("a size the user picks counts as chosen even when the form already shows it", () => {
  const source = readFileSync(new URL("../src/features/images/images-page.tsx", import.meta.url), "utf8");
  const choices = [
    "const applyDimensions = (nextWidth: number, nextHeight: number) => {",
    "const flipDimensions = () => {",
    "if (!preset) return;",
    "const next = matchSourceSize(turned ? b : a, turned ? a : b, Math.sqrt(width * height), sizeLimits);",
  ];
  for (const start of choices) {
    const at = source.indexOf(start);
    assert.notEqual(at, -1, start);
    assert.match(source.slice(at + start.length, at + start.length + 40), /^\s*chooseSize\(\);/, start);
  }
  assert.match(source, /chooseSize\(\);\s*setWidth\(restored\.width\);/);
});

test("a picked model's own size replaces an automatic size, and only its saved settings replace one chosen by hand", () => {
  const pick = (
    chosen: boolean,
    saved: { steps: number; guidance: number; width?: number; height?: number } | null,
    { repo = "stabilityai/sdxl-turbo", page = null as { width: number; height: number; fromLoad: boolean } | null } = {},
  ) => {
    const sizes: number[] = [];
    const sizeChosen = { current: chosen };
    handler<(repo: string, family?: string) => void>("features/images/images-page.tsx", "applyImageModelDefaults", {
      modelSelectionAction: "load",
      quantRevert: { current: null },
      restoredRecipe: { current: null },
      pickRecipeSuperseded: { current: null },
      pickDefaults: { current: null },
      pickAwaitsSize: { current: false },
      heldLoraRecipe: { current: null },
      loadedStartSize: { current: null },
      pageSize: { current: page },
      DEFAULT_RESOLUTION,
      sameSize,
      formSize: { current: { width: 1360, height: 768 } },
      formSettings: { current: { steps: 4, guidance: 1, width: 1360, height: 768 } },
      sizeChosen,
      pickKeepsRestored: () => false,
      explicitFamily: () => null,
      recommendedSettingsFor: () => null,
      savedSettingsFor: () => saved,
      defaultsFor: () => ({ steps: 1, guidance: 0 }),
      defaultSizeFor,
      defaultsKeyFor: (repo: string) => repo,
      loraPresetRecipe: () => null,
      pickRecipe: (recipe: unknown) => recipe,
      sameSettings: () => true,
      matchAspect: () => ({ key: "1:1", portrait: false }),
      chooseSize: () => (sizeChosen.current = true),
      setWidth: (width: number) => sizes.push(width),
      setHeight: (height: number) => sizes.push(height),
    })(repo, "auto");
    return sizes;
  };
  assert.deepEqual(pick(false, null), [512, 512]);
  assert.deepEqual(pick(true, null), []);
  assert.deepEqual(pick(true, { steps: 2, guidance: 0 }), []);
  assert.deepEqual(pick(true, { steps: 2, guidance: 0, width: 640, height: 448 }), [640, 448]);
  const repo = "black-forest-labs/FLUX.2-klein-4B";
  const page = { width: 2048, height: 2048, fromLoad: false };
  assert.deepEqual(pick(false, null, { repo, page }), [1024, 1024]);
  assert.deepEqual(pick(true, null, { repo, page: null }), []);
  assert.deepEqual(pick(false, null, { repo, page: { ...page, fromLoad: true } }), []);
  assert.deepEqual(pick(false, null, { repo, page: { ...DEFAULT_RESOLUTION, fromLoad: false } }), []);
  const source = readFileSync(new URL("../src/features/images/images-page.tsx", import.meta.url), "utf8");
  assert.match(source, /setHeight\(start\.height\);\s*const matched = matchAspect\(start\.width, start\.height\);\s*setAspect\(matched\.key\);/);
});

const IMAGES = "features/images/images-page.tsx";
const WIDE = { width: 1344, height: 768 };

/** The page's own size callbacks around one form; `hand` is what the last visit left behind. */
function openImages(hand = "") {
  const form = { ...DEFAULT_RESOLUTION } as { width: number; height: number };
  const store = { hand };
  const saved: { size: object | null } = { size: null };
  const page: Record<string, unknown> = {
    DEFAULT_RESOLUTION,
    sameSize,
    defaultSizeFor,
    modelSelectionAction: "load",
    quantRevert: { current: null },
    restoredRecipe: { current: null },
    pickRecipeSuperseded: { current: null },
    pickDefaults: { current: null },
    pickAwaitsSize: { current: false },
    heldLoraRecipe: { current: null },
    loadedStartSize: { current: null },
    pageSize: { current: null },
    sizeChosen: { current: false },
    handSize: { current: hand },
    formSize: { current: form },
    formSettings: { current: { steps: 4, guidance: 1 } },
    useImageWorkflowStore: { getState: () => ({ workflow: "create" }) },
    matchAspect: () => ({ key: "1:1", portrait: false }),
    setWidth: (width: number) => (form.width = width),
    setHeight: (height: number) => (form.height = height),
    pickKeepsRestored: () => false,
    explicitFamily: () => null,
    recommendedSettingsFor: () => null,
    savedSettingsFor: () => saved.size && { steps: 2, guidance: 0, ...saved.size },
    defaultsFor: () => ({ steps: 1, guidance: 0 }),
    defaultsKeyFor: (repo: string) => repo,
    loraPresetRecipe: () => null,
    pickRecipe: (recipe: unknown) => recipe,
    sameSettings: () => true,
    storeHandSize: (size: string) => (store.hand = size),
  };
  page.chooseSize = handler(IMAGES, "chooseSize", page);
  page.setPageSize = handler(IMAGES, "setPageSize", page);
  const apply = handler<(params: object, named?: boolean) => void>(IMAGES, "applyImagePresetParams", page);
  const pick = handler<(repo: string, family: string) => void>(IMAGES, "applyImageModelDefaults", page);
  return {
    store,
    form,
    page,
    type: (size: typeof WIDE) => {
      (page.chooseSize as () => void)();
      Object.assign(form, size);
    },
    apply: (size: typeof WIDE, named?: boolean) => apply({ ...size, steps: 4, guidance: 1 }, named),
    pick: (repo = "stabilityai/sdxl-turbo", savedSize: object | null = null) => {
      saved.size = savedSize;
      pick(repo, "auto");
      return [form.width, form.height];
    },
    remember: ({ hydrated = true, onTrial = false } = {}) =>
      effect(IMAGES, "storeHandSize(", {
        ...page,
        ownSize: form,
        imagePresets: { hydrated },
        deferRecipeSave: () => onTrial,
      })(),
  };
}

test("a size out of a preset of the user's own stays when a model is picked, the size of Default does not", () => {
  const own = openImages();
  own.apply(WIDE, true);
  assert.deepEqual(own.pick(), [1344, 768]);
  const square = openImages();
  square.apply(DEFAULT_RESOLUTION, true);
  assert.deepEqual([square.page.pageSize, square.pick()], [{ current: null }, [1024, 1024]]);

  const back = openImages("1344x768");
  back.type(WIDE);
  back.apply(WIDE, false);
  assert.equal(back.store.hand, "");
  assert.deepEqual(back.pick(), [512, 512]);
});

test("the size saved for one model is not passed on to the next, and its own load does not replace it", () => {
  for (const [next, size] of [["stabilityai/sdxl-turbo", 512], ["black-forest-labs/FLUX.2-klein-4B", 1024]] as const) {
    const page = openImages();
    page.apply(WIDE, true);
    assert.deepEqual(page.pick("own/model", { width: 640, height: 448 }), [640, 448]);
    assert.deepEqual(page.page.pickAwaitsSize, { current: false });
    page.remember();
    assert.equal(page.store.hand, "");
    assert.deepEqual(page.pick(next), [size, size]);
  }
});

test("Reset gives the size back to the model, unless it leaves the size as it is", () => {
  const limits = { multiple: 16, maxSide: 2048, maxPixels: 2048 * 2048 };
  for (const [side, kept] of [[512, false], [1024, true]] as const) {
    const page = openImages();
    page.type(WIDE);
    handler<(recipe: object) => void>(IMAGES, "applyModelSettings", {
      ...page.page,
      tierNow: { ...WIDE, steps: 9, guidance: 1 },
      sizeLimits: limits,
      tierSettings,
      applyRecipe: (next: typeof WIDE) => Object.assign(page.form, { width: next.width, height: next.height }),
    })({ steps: 4, guidance: 1, width: side, height: side, source: "recommended" });
    assert.deepEqual(page.page.sizeChosen, { current: kept });
    assert.deepEqual(page.pick(), kept ? [1344, 768] : [512, 512]);
  }
});

test("the size of a connected computer is not a choice, and the chosen one comes back with this computer", () => {
  const page = openImages();
  page.type(WIDE);
  const scope = {
    ...page.page,
    recipeForPick,
    connectedImageModels: [],
    findConnectedModel: (_: unknown, id: string | null) =>
      id && { remote: { defaults: { width: 512, height: 512, steps: 4, guidance: 1 } } },
    localRecipe: { current: null },
    localDefaultRecipe: { ...DEFAULT_RESOLUTION, steps: 9, guidance: 1 },
    ownSize: WIDE,
    remote: null,
    lost: null,
    steps: 9,
    guidance: 1,
    applyRecipe: (next: typeof WIDE) => Object.assign(page.form, { width: next.width, height: next.height }),
  };
  const run = handler<(id: string | null) => void>(IMAGES, "pickExternal", scope);
  run("computer");
  assert.deepEqual([page.form.width, page.page.sizeChosen], [512, { current: false }]);
  run(null);
  assert.deepEqual([page.form.width, page.page.sizeChosen], [1344, { current: true }]);
});

test("a size chosen on the last visit stays when a model is picked, one that Studio set does not", () => {
  const first = openImages();
  first.type(WIDE);
  first.remember({ hydrated: false });
  assert.equal(first.store.hand, "", "nothing is written before the stored recipe is read");
  first.remember();
  assert.equal(first.store.hand, "1344x768");

  const again = openImages(first.store.hand);
  again.apply(WIDE);
  again.remember();
  assert.deepEqual([again.store.hand, again.pick()], ["1344x768", [1344, 768]]);

  const other = openImages("1344x768");
  other.apply({ width: 1360, height: 768 });
  assert.deepEqual(other.pick(), [512, 512]);
  other.remember({ onTrial: true });
  assert.equal(other.store.hand, "1344x768", "a pick on trial stores nothing, as with the recipe");
  other.remember();
  assert.equal(other.store.hand, "");
});
