// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "./helpers/typescript.mjs";
import { clipPrecisionSelection, clipTextEncoderPrecisionSelection } from "../src/lib/clip-precision.ts";
import { recipeModelReloadNote, recipeModelToReload } from "../src/lib/recipe-precision.ts";
import { clipLorasNotLoaded } from "../src/features/video/video-lora.ts";
import { matchedCanvas, requestCanvas } from "../src/features/video/keyframe-canvas.ts";
import { readSrc } from "./helpers/kit.ts";
import { restoredPrecisionOver } from "./helpers/restored-precision.ts";

function restoreSettings(extra: Record<string, unknown> = {}) {
  const source = readSrc("features/video/video-page.tsx");
  const tree = ts.createSourceFile("video-page.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const declarations: string[] = [];
  const visit = (node: ts.Node) => {
    if (ts.isVariableDeclaration(node) && /^(restoreSettings|CONDITIONING_INPUTS)$/.test(node.name.getText(tree)))
      declarations.push(`const ${node.getText(tree)};`);
    ts.forEachChild(node, visit);
  };
  visit(tree);
  assert.ok(declarations.length);
  const { outputText } = ts.transpileModule(`${declarations.join("\n")}\nreturn restoreSettings;`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  });
  const state: Record<string, unknown> = {};
  const toasts: string[] = [];
  const known: Record<string, unknown> = {
    useCallback: (fn: unknown) => fn,
    statusKnown: false,
    sizeLimits: {},
    ASPECT_RATIOS: {},
    resolutionChosen: { current: false },
    durationChosen: { current: false },
    fitVideoSize: (width: number, height: number) => [width, height],
    videoSizeAspect: () => ({ key: "16:9", portrait: false }),
    toast: { success: (message: string) => toasts.push(message) },
    recipeModelToReload,
    clipLorasNotLoaded,
    restoreStatusRef: { current: null },
    clipPrecisionSelection,
    clipTextEncoderPrecisionSelection,
    transformerQuant: "auto",
    textEncoderQuant: "auto",
    ...extra,
  };
  Object.assign(known, restoredPrecisionOver(known));
  const scope = new Proxy(known, {
    has: (target, key) => typeof key === "string" && (key in target || !(key in globalThis)),
    get: (target, key) =>
      typeof key === "string" && key in target
        ? target[key]
        : (...args: unknown[]) => {
            state[key as string] = args[0];
          },
  });
  const restore = new Function("scope", `with (scope) { ${outputText} }`)(scope);
  return { restore, state, toasts, known };
}

const recipe = {
  prompt: "a fox in the snow",
  steps: 30,
  guidance: 4,
  seed: 7,
  width: 960,
  height: 544,
  fps: 24,
  num_frames: 121,
};

for (const conditioning of [null, "t2va", "i2va", "l2va", "fl2va", "ref2va", "v2v"]) {
  test(`restoring a ${conditioning ?? "legacy"} recipe drops every staged conditioning input`, () => {
    const { restore, state } = restoreSettings();
    restore({ ...recipe, conditioning });
    assert.equal(state.setFirstFrame, null);
    assert.equal(state.setLastFrame, null);
    assert.equal(state.setContinuationClip, null);
    assert.equal(state.setContinuationKeep, "last");
    assert.deepEqual(state.setReferenceImages, []);
    assert.deepEqual(state.setReferenceVideos, []);
    assert.deepEqual(state.setReferenceAudios, []);
    assert.equal(state.setReferenceImageSize, "match");
    assert.equal(state.setCropPictureIndex, null);
    assert.equal((state.setRestoreGeneration as (n: number) => number)(1), 2);
  });
}

test("Restore names the MiniMax-H3 mode that made the clip while the other one is loaded", () => {
  const model = "MiniMaxAI/MiniMax-H3";
  const loaded = (h3_task: string | null) => ({ loaded: true, repo_id: model, model_kind: "pipeline", h3_task });
  for (const conditioning of ["t2va", "i2va", "l2va", "fl2va", "ref2va"]) {
    const clip = { ...recipe, model, model_kind: "pipeline", conditioning };
    const [own, other] = conditioning === "ref2va" ? ["ref2va", "fl2va"] : ["fl2va", "ref2va"];
    const restored = (status: unknown) => {
      const restoredClip = { current: null };
      const notes: string[] = [];
      const { restore } = restoreSettings({
        restoreStatusRef: { current: status },
        restoredClip,
        recipeModelReloadNote,
        isH3PipelinePick: (repo: string, kind: string) => repo === model && kind === "pipeline",
        toast: { success() {}, info: (_: string, note: { description: string }) => notes.push(note.description) },
      });
      restore(clip);
      return { waiting: restoredClip.current, notes };
    };
    const name = conditioning === "ref2va" ? /“Reference to video”/ : /“Text \/ frames to video”/;
    for (const status of [loaded(other), null]) {
      const { waiting, notes } = restored(status);
      assert.deepEqual(waiting, { recipe: clip, step: "waiting" });
      assert.equal(notes.length, 1);
      assert.match(notes[0]!, name);
    }
    for (const status of [loaded(own), loaded(null)]) assert.deepEqual(restored(status), { waiting: null, notes: [] });
  }
  assert.equal(recipeModelToReload({ model, model_kind: "pipeline" }, loaded("ref2va")), null, "an old clip names no mode");
  const wan = { model: "Wan-AI/wan", model_kind: "pipeline", conditioning: "i2va" };
  assert.equal(recipeModelToReload(wan, { loaded: true, repo_id: wan.model, model_kind: "pipeline" }), null);
});

test("restoring a text-only recipe says nothing is missing", () => {
  for (const conditioning of [null, "t2va"]) {
    const { restore, toasts } = restoreSettings();
    restore({ ...recipe, conditioning });
    assert.deepEqual(toasts, ["Settings restored to inputs"]);
  }
});

test("restoring a conditioned recipe names the input to add again", () => {
  const expected: Record<string, RegExp> = {
    i2va: /Add the start frame again/,
    l2va: /Add the end frame again/,
    fl2va: /Add the start and end frames again/,
    ref2va: /Add the references again/,
    v2v: /Add the clip to continue again/,
  };
  for (const [conditioning, message] of Object.entries(expected)) {
    const { restore, toasts } = restoreSettings();
    restore({ ...recipe, conditioning });
    assert.equal(toasts.length, 1);
    assert.match(toasts[0], message);
  }
});

test("restoring a restyle recipe reopens Restyle with its prompt and seed, leaving Create alone", () => {
  const { restore, state, toasts } = restoreSettings();
  restore({ ...recipe, conditioning: "restyle" });
  assert.deepEqual(state.setRestyleRecipe, { prompt: "a fox in the snow", seed: "7" });
  assert.equal(state.setPageMode, "restyle");
  for (const setter of ["setPrompt", "setSteps", "setGuidance", "setResolutionIntent", "setFirstFrame", "setReferenceImages", "setRestoreGeneration"])
    assert.ok(!(setter in state), setter);
  assert.deepEqual(toasts, ["Settings restored. Add the source clip again to reproduce this clip."]);
});

test("restoring a clip restores the text encoder precision it ran with, beside the transformer one", () => {
  for (const [recorded, want] of [
    ["fp8", "fp8"],
    ["fp8_dynamic", "fp8_dynamic"],
    ["int8", "int8"],
    ["nvfp4", "nvfp4"],
    ["off", "none"],
    // null beside model_kind is a dense run, so restore pins dense, not Auto.
    [null, "none"],
  ] as const) {
    const { restore, known } = restoreSettings();
    restore({ ...recipe, model_kind: "pipeline", transformer_quant: "int8", text_encoder_quant: recorded });
    assert.equal(known.transformerQuant, "int8");
    assert.equal(known.textEncoderQuant, want, String(recorded));
  }
  // an old clip with no precision record keeps the current pick
  const { restore, known } = restoreSettings({ textEncoderQuant: "fp8" });
  restore({ ...recipe });
  assert.equal(known.textEncoderQuant, "fp8");
});

test("the video load sends the text encoder precision the select holds", () => {
  const source = readSrc("features/video/video-page.tsx");
  assert.match(source, /label="Text encoder precision"/);
  assert.match(
    source,
    /text_encoder_quant: textEncoderQuant === "auto" \? undefined : textEncoderQuant/,
  );
  assert.equal(source.match(/text_encoder_quant: advanced\.text_encoder_quant/g)?.length, 3);
});

test("a clip made with another model names that model until it is loaded, so the loaded one does not judge its precision", () => {
  const form: Record<string, unknown> = {
    transformerQuant: "auto",
    textEncoderQuant: "auto",
    status: { loaded: true, repo_id: "MiniMaxAI/MiniMax-H3", model_kind: "pipeline" },
  };
  const hook = restoredPrecisionOver(form);
  const wan = "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
  hook.showPrecisionOf({ model: wan, model_kind: "pipeline" }, { transformerQuant: "int8", textEncoderQuant: "fp8" });
  assert.equal(hook.restoredModel(), wan);
  assert.equal(form.textEncoderQuant, "fp8");
  form.status = { loaded: true, repo_id: wan, model_kind: "pipeline" };
  assert.equal(hook.restoredModel(), null);
  assert.equal(form.textEncoderQuant, "fp8");
});

test("re-adding the start picture after Restore keeps the clip's own size", () => {
  const page = readSrc("features/video/video-page.tsx");
  const effect = page.slice(page.indexOf("const hadKeyframeRef ="), page.indexOf("const restoredClipLanded ="));
  const { outputText } = ts.transpileModule(effect, { compilerOptions: { target: ts.ScriptTarget.ES2022 } });
  const run = new Function("scope", `with (scope) { ${outputText} }`);
  const matchedResolution = matchedCanvas(640, 360, {
    resolution_multiple: 64, canvas_short_edge: 704, canvas_max_pixels: 1280 * 704,
  } as NonNullable<Parameters<typeof matchedCanvas>[2]>);
  assert.deepEqual(matchedResolution, [1280, 704]);
  for (const [conditioning, width, height, match] of [
    ["i2va", 768, 512, false],
    ["i2va", 1280, 704, true],
    ["t2va", 768, 512, true],
  ] as const) {
    const restoredSizeRef = { current: false };
    const { restore, state } = restoreSettings({ restoredSizeRef });
    restore({ ...recipe, conditioning, width, height });
    const videoSize = state.setResolutionIntent as [number, number];
    let source = false;
    run({
      useRef: (current: boolean) => ({ current }),
      useEffect: (fn: () => void) => fn(),
      canvasSource: "start.png", keyframeAspect: [640, 360], matchedResolution, shapeRefused: false,
      autoMatchSource: true, keepsCanvas: false, restoredSizeRef, resolutionIntent: videoSize, videoSize,
      setMatchSource: (value: boolean) => { source = value; },
    });
    assert.equal(restoredSizeRef.current, false);
    assert.deepEqual(requestCanvas(source, matchedResolution, videoSize, false),
      match ? { width: undefined, height: undefined } : { width, height });
  }
});
