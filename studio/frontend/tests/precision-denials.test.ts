// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { NVFP4_DISABLED_HINT, withNvfp4Option, type SelectOption } from "../src/lib/nvfp4-options.ts";
import {
  activeEncoderDenials,
  activePrecisionDenials,
  deniedSelectionFallback,
  setAsideSelection,
  encoderChoiceHints,
  gpuSelectionKey,
  precisionResidentKey,
  withPrecisionDenials,
} from "../src/lib/precision-denials.ts";
import { readSrc } from "./helpers/kit.ts";

const OPTIONS: SelectOption[] = [
  ["fp8", "FP8"],
  ["int8", "INT8"],
  ["nvfp4", "NVFP4 (Blackwell)"],
  ["mxfp8", "MXFP8 (Blackwell)"],
];
const WAN_NVFP4 = "'nvfp4' is ruled out for family 'wan2.2-ti2v': it was measured and failed the NVFP4 accuracy gate";
const WAN = { int8: null, fp8: null, nvfp4: WAN_NVFP4, mxfp8: null };

test("a denied scheme is disabled with the backend's reason; the rest stay pickable", () => {
  const options = withPrecisionDenials(withNvfp4Option(OPTIONS, true), WAN);
  assert.deepEqual(options[2], ["nvfp4", "NVFP4 (Blackwell)", WAN_NVFP4]);
  for (const i of [0, 1, 3]) assert.equal(options[i][2], undefined);
});

test("a failed FP8 kernel probe disables FP8", () => {
  const reason = "'fp8' failed this GPU's kernel probe";
  assert.equal(withPrecisionDenials(OPTIONS, { fp8: reason })[0][2], reason);
});

test("a measured family failure replaces the NVFP4 switch hint, and no denials changes nothing", () => {
  // The switch would not help Wan, so its reason wins; a null family keeps the hint.
  assert.equal(withPrecisionDenials(withNvfp4Option(OPTIONS, false), WAN)[2][2], WAN_NVFP4);
  assert.equal(withPrecisionDenials(withNvfp4Option(OPTIONS, false), { nvfp4: null })[2][2], NVFP4_DISABLED_HINT);
  assert.deepEqual(withPrecisionDenials(OPTIONS, null), OPTIONS);
  assert.deepEqual(withPrecisionDenials(OPTIONS, undefined), OPTIONS);
});

test("a held denied pick falls back to Auto", () => {
  assert.equal(deniedSelectionFallback("nvfp4", WAN), "auto");
  assert.equal(deniedSelectionFallback("fp8", WAN), "fp8");
  assert.equal(deniedSelectionFallback("auto", WAN), "auto");
  assert.equal(deniedSelectionFallback("nvfp4", null), "nvfp4");
});

test("the loaded build's denials apply to a load on its card; with nothing loaded the matching plan's apply", () => {
  const planned = { gpu: "auto", options: { fp8: "x" }, repos: ["Wan-AI/Wan2.2-TI2V-5B-Diffusers"] };
  // A plan for the resident model itself defers to its status.
  assert.equal(
    activePrecisionDenials(
      { loaded: true, repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", precision_options: WAN },
      planned,
      "auto",
    ),
    WAN,
  );
  assert.equal(activePrecisionDenials({ loaded: false, precision_options: null }, planned, "auto"), planned.options);
  assert.equal(activePrecisionDenials({ loaded: true }, planned, "auto"), planned.options);
  assert.equal(activePrecisionDenials(null, null), null);
});

test("picking another GPU drops the resident card's probe verdicts", () => {
  // Loaded on card 0, whose FP8 probe failed; card 1 can run FP8.
  const resident = { loaded: true, precision_options: { fp8: "FP8 failed this GPU's kernel probe" }, precision_options_card: 0 };
  assert.equal(activePrecisionDenials(resident, null, "0"), resident.precision_options);
  assert.equal(activePrecisionDenials(resident, null, "1"), null);
  const forCard1 = { gpu: "1", options: { fp8: null } };
  assert.equal(activePrecisionDenials(resident, forCard1, "1"), forCard1.options);
  assert.equal(activePrecisionDenials(resident, { gpu: "0", options: { fp8: "y" } }, "1"), null);
  // An unknown resident card never matches an explicit pick.
  assert.equal(activePrecisionDenials({ ...resident, precision_options_card: null }, null, "0"), null);
  assert.equal(gpuSelectionKey([1]), "1");
  assert.equal(gpuSelectionKey(undefined), "auto");
});

for (const path of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
  const src = readSrc(path);
  test(`${path}: Precision applies the denials, falls back, and reads the pick's plan`, () => {
    const select = src.slice(src.indexOf('label="Precision"'));
    assert.match(select.slice(0, select.indexOf(") : (")), /withPrecisionDenials\(\s*withNvfp4Option\(/);
    assert.match(
      src,
      /const precisionDenials = activePrecisionDenials\(\s*status,\s*plannedPrecisionOptions,\s*selectedGpu !== "auto" && gpuChoices\.some/,
    );
    assert.match(src, /useOfferedPrecision\("Precision", "Auto", transformerQuant, setTransformerQuant, precisionDenials\);/);
    assert.match(
      src,
      /setPlannedPrecisionOptions\(\{\s*gpu: gpuSelectionKey\(advanced\.gpu_ids\),\s*options: plan\.precision_options \?\? null,\s*encoderOptions: plan\.text_encoder_options \?\? null,\s*repos: \[repoId, opts\.displayRepoId\],\s*\}\);/,
    );
    assert.match(src, /useEffect\(\(\) => \{\s*if \(failedLoadReseed > 0\) setPlannedPrecisionOptions\(null\);\s*\}, \[failedLoadReseed\]\);/);
  });
}

test("a plan's denials are dropped whenever the resident build changes", () => {
  assert.equal(precisionResidentKey(null), "none");
  assert.equal(precisionResidentKey({ loaded: false, repo_id: "Qwen/Qwen-Image" }), "none");
  const qwen = precisionResidentKey({ loaded: true, repo_id: "Qwen/Qwen-Image", family: "qwen-image" });
  assert.notEqual(qwen, "none");
  assert.notEqual(precisionResidentKey({ loaded: true, repo_id: "black-forest-labs/FLUX.1-dev" }), qwen);
  assert.notEqual(
    precisionResidentKey({ loaded: true, repo_id: "Qwen/Qwen-Image", family: "qwen-image", transformer_quant: "int8" }),
    qwen,
  );
  for (const path of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
    const src = readSrc(path);
    assert.match(
      src,
      /const residentPrecisionKey = precisionResidentKey\(status\);\s*useEffect\(\(\) => \{\s*setPlannedPrecisionOptions\(null\);\s*\}, \[residentPrecisionKey\]\);/,
      path,
    );
    // Declared after status, which it reads during render.
    assert.ok(src.indexOf("precisionResidentKey(status)") > src.indexOf("const [status, setStatus]"), path);
  }
});

test("a plan for a different model wins over the resident family's refusals on the same GPU", () => {
  const wan = {
    loaded: true,
    repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    precision_options: WAN,
    precision_options_card: 0,
  };
  const flux = { gpu: "auto", options: { int8: null, fp8: null, nvfp4: null, mxfp8: null }, repos: ["black-forest-labs/FLUX.1-dev"] };
  assert.equal(activePrecisionDenials(wan, flux, "auto"), flux.options);
  assert.equal(activePrecisionDenials(wan, { ...flux, gpu: "0" }, "0"), flux.options);
  // The display id counts as the same model.
  const viaDisplay = { ...flux, repos: ["unsloth/Wan-mirror", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"] };
  assert.equal(activePrecisionDenials(wan, viaDisplay, "auto"), WAN);
  assert.equal(activePrecisionDenials(wan, { ...flux, gpu: "1" }, "auto"), WAN);
});

test("canceling a staged download drops the plan its pick made, on both pages", () => {
  for (const path of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
    const src = readSrc(path);
    const start = src.indexOf("onCancelled: () => {");
    assert.ok(start > 0, path);
    const handler = src.slice(start, src.indexOf("\n  });", start));
    assert.match(handler, /pendingStagedLoad\.current = null;[\s\S]*setPlannedPrecisionOptions\(null\);/, path);
  }
  const flux = { loaded: true, repo_id: "black-forest-labs/FLUX.1-dev", precision_options: { mxfp8: null } };
  assert.equal(activePrecisionDenials(flux, null, "auto"), flux.precision_options);
});

const H3_ENCODER = {
  fp8: "MiniMax-H3 has no FP8 (storage) text encoder, only INT8",
  fp8_dynamic: "MiniMax-H3 has no FP8 (compute) text encoder, only INT8",
  int8: null,
  nvfp4: "MiniMax-H3 has no NVFP4 text encoder, only INT8",
};

test("the text encoder follows its own list, for the loaded model and for a picked one", () => {
  const h3 = { loaded: true, repo_id: "MiniMaxAI/MiniMax-H3", precision_options: { fp8: null }, text_encoder_options: H3_ENCODER };
  assert.equal(activeEncoderDenials(h3, null), H3_ENCODER);
  assert.equal(activePrecisionDenials(h3, null), h3.precision_options);
  const planned = { gpu: "auto", options: { fp8: null }, encoderOptions: H3_ENCODER, repos: ["MiniMaxAI/MiniMax-H3"] };
  const wan = { loaded: true, repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", text_encoder_options: { fp8: null } };
  assert.equal(activeEncoderDenials(wan, planned), H3_ENCODER);
  assert.equal(activeEncoderDenials(wan, null), wan.text_encoder_options);
  assert.equal(activeEncoderDenials({ loaded: true, repo_id: "a/b" }, null), null);
  assert.equal(activeEncoderDenials(null, null), null);
});

test("the loaded model does not judge a precision restored for another model", () => {
  const h3 = { loaded: true, repo_id: "MiniMaxAI/MiniMax-H3", precision_options: { nvfp4: "no" }, text_encoder_options: H3_ENCODER };
  const wan = "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
  assert.equal(deniedSelectionFallback("fp8", activeEncoderDenials(h3, null, "auto", wan)), "fp8");
  assert.equal(deniedSelectionFallback("nvfp4", activePrecisionDenials(h3, null, "auto", wan)), "nvfp4");
  assert.equal(deniedSelectionFallback("fp8", activeEncoderDenials(h3, null, "auto", null)), "auto");
  const planned = { gpu: "auto", options: null, encoderOptions: { fp8: "no bf16" }, repos: [wan.toLowerCase()] };
  assert.equal(activeEncoderDenials(h3, planned, "auto", wan), planned.encoderOptions);
  assert.equal(activeEncoderDenials(h3, { ...planned, repos: [h3.repo_id] }, "auto", wan), null);
});

test("the hint names only the encoder choices this model has", () => {
  assert.equal(encoderChoiceHints(H3_ENCODER, true), "");
  assert.match(encoderChoiceHints({ ...H3_ENCODER, fp8: null }, true), /^ FP8 \(storage\) works with CPU offload\.$/);
  assert.match(encoderChoiceHints(null, true), /FP8 \(storage\).*FP8 \(compute\).*NVFP4/);
  assert.doesNotMatch(encoderChoiceHints(null, false), /NVFP4/);
});

for (const path of ["features/images/images-page.tsx", "features/video/video-page.tsx"]) {
  test(`${path}: Text encoder precision offers what the server lists and lets go of what it does not`, () => {
    const src = readSrc(path);
    const select = src.slice(src.indexOf('label="Text encoder precision"'));
    const block = select.slice(0, select.indexOf("\n      />"));
    assert.match(block, /withPrecisionDenials\(\s*withNvfp4Option\([\s\S]*encoderDenials,\s*\)/);
    assert.match(block, /encoderChoiceHints\(encoderDenials, nvfp4Diffusion\)/);
    assert.doesNotMatch(block, /safe pick/);
    assert.match(src, /useOfferedPrecision\("Text encoder precision", "Default", textEncoderQuant, setTextEncoderQuant, encoderDenials(?:, asideFor)?\);/);
    assert.equal(src.match(/\? selectedGpu : "auto",\s*restoredModel,\s*\);/g)?.length, 2);
  });
}

test("a choice put back to Auto returns with the engine, not on another model", () => {
  const native = { sage: "unused" };
  const aside = { value: "sage", resident: "a" } as const;
  assert.deepEqual(setAsideSelection(aside, "auto", native, "a"), { aside, restore: null });
  assert.deepEqual(setAsideSelection(aside, "auto", null, "a"), { aside: null, restore: "sage" });
  assert.deepEqual(setAsideSelection(aside, "auto", null, "b"), { aside: null, restore: null });
  // The native model was loaded meanwhile: Diffusers for that model brings it back.
  const moved = setAsideSelection(aside, "auto", native, "b").aside;
  assert.equal(setAsideSelection(moved, "auto", null, "b").restore, "sage");
  assert.deepEqual(setAsideSelection<string>(aside, "flash3", null, "a"), { aside: null, restore: null });
});
