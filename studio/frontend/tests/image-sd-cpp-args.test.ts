// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  joinSdCppArgs,
  readSdCppArgs,
  sdCppArgsField,
  sdCppArgsShown,
  splitSdCppArgs,
  withSdCppArgs,
} from "../src/features/images/lib/sd-cpp-args.ts";
import { installLocalStorageFake, readSrc } from "./helpers/kit.ts";

const { storage, store } = installLocalStorageFake();
const KEY = "unsloth:images:sd-cpp-args-by-model";

test("the line splits on spaces and quotes keep a spaced value whole", () => {
  assert.deepEqual(
    splitSdCppArgs("--backend diffusion=vulkan0,te=cpu,vae=cpu  --max-vram vulkan0=4"),
    ["--backend", "diffusion=vulkan0,te=cpu,vae=cpu", "--max-vram", "vulkan0=4"],
  );
  assert.deepEqual(splitSdCppArgs(`--tensor-type-rules "^vae\\.=f16, model\\.=q8_0" --threads '8'`), [
    "--tensor-type-rules",
    "^vae\\.=f16, model\\.=q8_0",
    "--threads",
    "8",
  ]);
  assert.deepEqual(splitSdCppArgs(`--x ""`), ["--x", ""]);
  assert.deepEqual(splitSdCppArgs("   "), []);
});

test("joining quotes what splitting would break apart, so the round trip holds", () => {
  const args = ["--tensor-type-rules", "a=f16, b=q8_0", "--threads", "8", "--x", ""];
  assert.equal(joinSdCppArgs(args), `--tensor-type-rules "a=f16, b=q8_0" --threads 8 --x ""`);
  assert.deepEqual(splitSdCppArgs(joinSdCppArgs(args)), args);
  assert.equal(joinSdCppArgs(null), "");
});

test("a blank line sends nothing", () => {
  assert.equal(sdCppArgsField(""), undefined);
  assert.equal(sdCppArgsField("  "), undefined);
  assert.equal(sdCppArgsField(undefined), undefined);
  assert.deepEqual(sdCppArgsField("--backend cpu"), ["--backend", "cpu"]);
});

test("each model keeps its own line, and clearing it forgets the model", () => {
  store.clear();
  const klein = "unsloth/FLUX.2-klein-4B-GGUF|flux-2-klein-4b-Q4_K_M.gguf";
  const zimage = "unsloth/Z-Image-Turbo-GGUF|z-image-turbo-Q2_K.gguf";
  let all = withSdCppArgs({}, klein, "--backend diffusion=vulkan0,te=cpu,vae=cpu");
  all = withSdCppArgs(all, zimage, "--backend cpu");
  assert.deepEqual(readSdCppArgs(), all);
  assert.equal(readSdCppArgs()[klein], "--backend diffusion=vulkan0,te=cpu,vae=cpu");
  all = withSdCppArgs(all, zimage, " ");
  assert.deepEqual(readSdCppArgs(), { [klein]: "--backend diffusion=vulkan0,te=cpu,vae=cpu" });
  assert.equal(withSdCppArgs(all, "", "--threads 2"), all);
});

test("unreadable storage reads as nothing saved", () => {
  storage.setItem(KEY, JSON.stringify({ a: "--threads 2", b: 3, c: "  ", d: ["x"] }));
  assert.deepEqual(readSdCppArgs(), { a: "--threads 2" });
  storage.setItem(KEY, "not json");
  assert.deepEqual(readSdCppArgs(), {});
  storage.setItem(KEY, "[]");
  assert.deepEqual(readSdCppArgs(), {});
});

test("the field shows the saved line, else what the loaded server runs with", () => {
  const key = "org/m|m.gguf";
  assert.equal(sdCppArgsShown({ [key]: "--threads 4" }, key, ["--backend", "cpu"]), "--threads 4");
  assert.equal(sdCppArgsShown({}, key, ["--backend", "cpu"]), "--backend cpu");
  assert.equal(sdCppArgsShown({}, key, null), "");
  assert.equal(sdCppArgsShown({ [key]: "--threads 4" }, "", ["--backend", "cpu"]), "");
});

test("the Images page sends the line on a load and counts it as a pending Reapply", () => {
  const source = readSrc("features/images/images-page.tsx");
  assert.match(source, /sd_cpp_args: sdCppArgsFor\(repoId, file\?\.filename\)/);
  assert.match(source, /sd_cpp_args: advanced\.sd_cpp_args,/);
  assert.match(source, /engineChoice,\s+sdCppArgsText,/);
  assert.match(source, /aria-label=\{SD_CPP_ARGS_LABEL\}/);
});
