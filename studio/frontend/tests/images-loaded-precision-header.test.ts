// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { describeDiffusionStatus } from "../src/features/loaded-models/loaded-models-sources.ts";
import { loadedMediaId, loadedMediaName } from "../src/lib/loaded-media-name.ts";
import {
  denseTransformerBuildLabel,
  formatResolvedValue,
  loadedTransformerPrecisionLabel,
} from "../src/lib/resolved-precision.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const MOSS = "OpenMOSS-Team/MOSS-Image-SFT";

function status(extra: Record<string, unknown>) {
  return {
    loaded: true,
    repo_id: MOSS,
    family: "moss-image",
    base_repo: MOSS,
    device: "cuda",
    dtype: "bfloat16",
    model_kind: "pipeline",
    cpu_offload: false,
    transformer_quant: null,
    ...extra,
  } as never;
}

// Mirrors how images-page LoadedBuildSummary computes the Transformer value.
function settingsRow(s: { transformer_quant?: string | null; model_kind?: string | null; dtype?: string | null }) {
  return s.transformer_quant
    ? formatResolvedValue("transformer_quant", s.transformer_quant)
    : denseTransformerBuildLabel(s);
}

const headerFor = (s: never) => loadedMediaName(s) ?? { name: "", quant: null, full: "" };

test("an INT8 load of the BF16 MOSS-Image row reads Fast FP8 in the header and chip, and INT8 beside it in the settings", () => {
  const s = status({ transformer_quant: "int8" });
  const header = headerFor(s);
  assert.equal(header.quant, "Fast FP8");
  assert.doesNotMatch(`${header.name} ${header.quant}`, /BF16/);
  assert.equal(settingsRow(status({ transformer_quant: "int8" }) as never), "Fast FP8 (INT8)");
  const chip = describeDiffusionStatus(s)[0]?.detail ?? "";
  assert.match(chip, /Fast FP8/);
  assert.doesNotMatch(chip, /BF16/);
});

test("FP8 and BF16 loads name what runs", () => {
  const fp8 = (source: string) => status({ transformer_quant: "fp8", resolved: { transformer_quant: { value: "fp8", source } } });
  assert.equal(headerFor(fp8("auto")).quant, "Fast FP8");
  assert.equal(headerFor(fp8("explicit")).quant, "FP8");
  const bf16 = headerFor(status({}));
  assert.equal(bf16.quant, "BF16");
  assert.equal(bf16.name, "MOSS-Image-SFT");
  assert.equal(settingsRow(status({}) as never), "BF16");
  assert.equal(headerFor(status({ dtype: "float16" })).quant, "FP16");
});

test("a GGUF keeps its quant, and a dense fast path on a GGUF pick reads the engaged quant", () => {
  assert.equal(
    loadedTransformerPrecisionLabel(status({ model_kind: "gguf", gguf_variant: "Q4_K_M" })),
    "GGUF · Q4_K_M",
  );
  assert.equal(
    loadedTransformerPrecisionLabel(status({ model_kind: "gguf", gguf_variant: "Q4_K_M", transformer_quant: "int8" })),
    "Fast FP8",
  );
  assert.equal(loadedTransformerPrecisionLabel({ loaded: false, transformer_quant: "int8" }), null);
  assert.equal(loadedTransformerPrecisionLabel(status({ transformer_quant: "none" })), "BF16");
});

const GGUF = { model_kind: "gguf", gguf_filename: "MOSS-Image-Base-Q4_K_M.gguf", gguf_variant: "Q4_K_M" };

test("a model from a folder is named by its file, one from the Hub by its repository and quant", () => {
  const folder = "D:\\Unsloth studio\\Models";
  assert.deepEqual(headerFor(status({ ...GGUF, repo_id: folder })), {
    name: "MOSS-Image-Base-Q4_K_M",
    quant: null,
    full: `${folder}\nMOSS-Image-Base-Q4_K_M.gguf`,
  });
  assert.deepEqual(headerFor(status({ ...GGUF, repo_id: "unsloth/MOSS-Image-Base-GGUF" })), {
    name: "MOSS-Image-Base-GGUF",
    quant: "Q4_K_M",
    full: "unsloth/MOSS-Image-Base-GGUF\nMOSS-Image-Base-Q4_K_M.gguf",
  });
  assert.equal(headerFor(status({ ...GGUF, repo_id: folder, transformer_quant: "int8" })).quant, "Fast FP8");
  assert.equal(headerFor(status({ repo_id: "/models/my-flux" })).name, "my-flux");
  assert.equal(loadedMediaName({ loaded: false, repo_id: MOSS }), null);
});

test("the list marks the file of a folder, not the folder", () => {
  const id = (repo_id: string, extra = {}) => loadedMediaId(status({ ...GGUF, repo_id, ...extra }));
  assert.equal(id("D:\\Unsloth studio\\Models"), "D:\\Unsloth studio\\Models\\MOSS-Image-Base-Q4_K_M.gguf");
  assert.equal(id("/data/models/"), "/data/models/MOSS-Image-Base-Q4_K_M.gguf");
  assert.equal(id("unsloth/MOSS-Image-Base-GGUF"), "unsloth/MOSS-Image-Base-GGUF");
  const snapshot = "/hf/hub/models--unsloth--MOSS-Image-Base-GGUF/snapshots/abc";
  assert.equal(id(snapshot), snapshot);
  assert.equal(id(snapshot, { display_repo_id: "unsloth/MOSS-Image-Base-GGUF" }), "unsloth/MOSS-Image-Base-GGUF");
  assert.equal(headerFor(status({ ...GGUF, repo_id: snapshot })).name, "MOSS-Image-Base-GGUF");
});

test("the Loaded models box says the same name and quant", () => {
  const [row] = describeDiffusionStatus(status({ ...GGUF, repo_id: "/data/Unsloth studio/Models" }));
  assert.equal(row.label, "MOSS-Image-Base-Q4_K_M");
  assert.equal(row.name, "/data/Unsloth studio/Models");
  const [hub] = describeDiffusionStatus(status({ ...GGUF, repo_id: "unsloth/MOSS-Image-Base-GGUF" }));
  assert.deepEqual([hub.label, hub.quant], ["MOSS-Image-Base-GGUF", "Q4_K_M"]);
});

const { loadedMediaVariant } = loadWithStubs<{ loadedMediaVariant: (status: unknown) => string | null | undefined }>(
  new URL("../src/lib/loaded-media-variant.ts", import.meta.url),
  { "@/features/model-picker/model-config/model-identity": { ggufQuantLabel: (file: string) => file.match(/Q\d_\w+(?=\.gguf)/)?.[0] } },
);

test("the model list knows which quant is loaded, also when a dense build runs in its place", () => {
  assert.equal(loadedMediaVariant(status(GGUF)), "Q4_K_M");
  assert.equal(loadedMediaVariant(status({ ...GGUF, gguf_variant: null, transformer_quant: "int8" })), "Q4_K_M");
  assert.equal(loadedMediaVariant(status({})), null);
  assert.equal(loadedMediaVariant({ loaded: false }), undefined);
});

test("the Images page feeds the header from the backend status", () => {
  const page = readSrc("features/images/images-page.tsx");
  assert.match(page, /loadedName=\{!external && busy !== "unloading" \? loadedName : null\}\s+loadedGgufVariantOverride=\{loadedVariant\}/);
  const selector = readSrc("features/model-picker/components/model-selector.tsx");
  // Must precede the GGUF branch, or a dense build on a GGUF pick reads as the GGUF.
  assert.ok(
    selector.indexOf("if (loadedName && showsLoaded)") < selector.indexOf("const desc = `GGUF · ${triggerGgufVariant}`"),
  );
});

test("a pre-quantized checkpoint is named by the precision it is stored in, not its compute dtype", () => {
  const nf4 = status({ repo_id: "org/Some-Model-nf4", transformer_stored_precision: "bnb-4bit" });
  assert.equal(headerFor(nf4).quant, "bnb-4bit");
  assert.equal(settingsRow(nf4), "bnb-4bit");
  assert.match(describeDiffusionStatus(nf4)[0]?.detail ?? "", /bnb-4bit/);
  assert.doesNotMatch(describeDiffusionStatus(nf4)[0]?.detail ?? "", /BF16/);
  const fp8 = { transformer_stored_precision: "fp8" };
  assert.equal(settingsRow(status(fp8)), "FP8");
  assert.equal(headerFor(status({ ...fp8, repo_id: "org/Some-Model-fp8" })).quant, null, "the name already says it");
  assert.equal(headerFor(status({ ...fp8, transformer_quant: "int8" })).quant, "Fast FP8");
});
