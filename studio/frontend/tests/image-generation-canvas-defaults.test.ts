// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  DEFAULT_RESOLUTION,
  resolutionFor,
  startSizeAfterPick,
} from "../src/features/images/image-generation-defaults.ts";

const QWEN21 = "Qwen/Qwen-Image-2.1";

test("a quantised Qwen-Image-2.1 pipeline defaults to 512", () => {
  // Measured ~26 GB at 1024 vs ~19 GB at 512: quantising leaves activations, so canvas decides fit.
  for (const scheme of ["fp8", "int8", "fp8_dynamic", "nvfp4"]) {
    const size = resolutionFor(QWEN21, {
      modelKind: "pipeline",
      transformerQuant: scheme,
    });
    assert.deepEqual(size, { width: 512, height: 512 }, scheme);
  }
});

test("the single-file FP8 route gets it too", () => {
  // The hosted FP8 checkpoint loads as single_file, not pipeline. Only GGUF is excluded.
  assert.deepEqual(
    resolutionFor("unsloth/Qwen-Image-2.1-FP8", {
      modelKind: "single_file",
      transformerQuant: "fp8",
    }),
    { width: 512, height: 512 },
  );
});

test("a Qwen-Image-2.1 GGUF keeps 1024", () => {
  // base_repo still carries the family substring, so the KIND is what has to exclude GGUF.
  assert.deepEqual(
    resolutionFor(QWEN21, { modelKind: "gguf", transformerQuant: "int8" }),
    DEFAULT_RESOLUTION,
  );
});

test("a dense Qwen-Image-2.1 keeps 1024", () => {
  // "off" is how the engaged record spells no quant; null is an older backend.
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
  // Per-family measurement, so a quantised FLUX or Qwen-Image must be untouched.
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
  // Fresh form, and MiniMax-H3-Image's own 2048 which the pick had just filled in.
  assert.deepEqual(startSizeAfterPick(DEFAULT_RESOLUTION, fromPage(1024, 1024), cpu, DEFAULT_RESOLUTION), started);
  assert.deepEqual(
    startSizeAfterPick({ width: 2048, height: 2048 }, fromPage(2048, 2048), cpu, DEFAULT_RESOLUTION),
    started,
  );
  // The user's size stays, 1024x1024 included once it was raised by hand.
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

test("a size the user picks counts as chosen even when the form already shows it", () => {
  const source = readFileSync(new URL("../src/features/images/images-page.tsx", import.meta.url), "utf8");
  const choices = [
    "const changeAspect = (key: string) => {",
    "const changeWidth = (v: number) => {",
    "const changeHeight = (v: number) => {",
    "const flipDimensions = () => {",
    "if (!preset) return;",
  ];
  for (const start of choices) {
    const at = source.indexOf(start);
    assert.notEqual(at, -1, start);
    assert.match(source.slice(at + start.length, at + start.length + 40), /^\s*chooseSize\(\);/, start);
  }
  assert.match(source, /chooseSize\(\);\s*setWidth\(restored\.width\);/);
});
