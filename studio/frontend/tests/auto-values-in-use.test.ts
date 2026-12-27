// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { enText } from "./helpers/en-text.ts";
import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();

const { layersInUse, loadedPlacementFrom } = await import(
  "../src/features/chat/lib/partial-offload.ts"
);
const { speculationSetByExtraArgs } = await import(
  "../src/features/model-picker/model-config/llama-extra-args.ts"
);
const { loadedContextFields } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);

const PAGE = readSrc("features/model-picker/components/model-config-page.tsx");
const GGUF = { is_gguf: true, context_length: 8192, native_context_length: 32768 };

test("a GGUF load keeps the speculative mode and draft length it runs", () => {
  const gguf = loadedContextFields({
    ...GGUF,
    effective_speculative_type: "mtp",
    effective_spec_draft_n_max: 2,
  });
  assert.equal(gguf.loadedEffectiveSpeculativeType, "mtp");
  assert.equal(gguf.loadedEffectiveSpecDraftNMax, 2);
  // An older backend omits them: unknown, so the page keeps its plain "Auto".
  assert.equal(loadedContextFields(GGUF).loadedEffectiveSpeculativeType, null);
  const mlx = loadedContextFields({ ...GGUF, is_gguf: false, is_mlx: true, effective_speculative_type: "mtp" });
  assert.equal(mlx.loadedEffectiveSpeculativeType, null);
});

test("layers in use come from llama.cpp's own count", () => {
  const load = (extra: object) =>
    layersInUse(loadedPlacementFrom({ is_gguf: true, offloaded_layers: 14, offload_total_layers: 29, ...extra }));
  assert.deepEqual(load({}), { gpu: 14, total: 29 });
  // A backend that failed to start still logs its layers as offloaded.
  assert.deepEqual(load({ gpu_weights_mib: 0, host_weights_mib: 400 }), { gpu: 0, total: 29 });
  assert.equal(load({ offloaded_layers: null }), null);
  assert.equal(layersInUse(null), null);
});

test("Auto and Default name what the loaded model runs", () => {
  assert.equal(enText("modelConfigPage.common.autoWithValue", { value: "MTP" }), "Auto (MTP)");
  assert.equal(enText("modelConfigPage.common.defaultWithValue", { value: "14/29" }), "Default (14/29)");
  assert.match(PAGE, /autoLabel\(speculativeModeLabel\(t, served\?\.autoSpeculativeType\)\)/);
  assert.match(PAGE, /defaultWithValue", \{\s*value: `\$\{servedLayers\.gpu\}\/\$\{servedLayers\.total\}`/);
});

test("a value that was asked for is not credited to Auto or Default", () => {
  assert.match(
    PAGE,
    /autoSpeculativeType:\s*\(loadedConfig\?\.speculativeType \?\? "auto"\) === "auto" && !argsDecide\.mode\s*\? loadedEffectiveSpeculativeType\s*: null/,
  );
  assert.match(
    PAGE,
    /loadedConfig\?\.specDraftNMax == null && !argsDecide\.draftTokens\s*\? loadedEffectiveSpecDraftNMax\s*: null/,
  );
  assert.match(PAGE, /placedByDefault: loadedConfig\?\.gpuMemoryMode !== "manual"/);
  assert.match(
    PAGE,
    /!loadedPlacement\?\.layersOverridden &&\s*\(loadedConfig\?\.gpuMemoryMode !== "manual" \|\|\s*\(loadedConfig\?\.gpuLayers \?\? GPU_LAYERS_AUTO\) < 0\)\s*\? loadedPlacement\s*: null/,
  );
});

test("custom arguments that set the value are recognised", () => {
  assert.match(PAGE, /argsDecide = speculationSetByExtraArgs\(loadedConfig\?\.llamaExtraArgs\)/);
  const set = (...args: string[]) => speculationSetByExtraArgs(args);
  assert.deepEqual(set("--spec-type", "none"), { mode: true, draftTokens: false });
  assert.deepEqual(set("--spec-default"), { mode: true, draftTokens: false });
  assert.deepEqual(set("--spec_draft_n_max=5"), { mode: false, draftTokens: true });
  assert.deepEqual(set("--draft-max", "5"), { mode: false, draftTokens: true });
  assert.deepEqual(set("--top-k", "20"), { mode: false, draftTokens: false });
  assert.deepEqual(speculationSetByExtraArgs(undefined), { mode: false, draftTokens: false });

  const pinned = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 10, offload_total_layers: 29, offload_overridden: true });
  assert.equal(pinned?.layersOverridden, true);
  const fitted = loadedPlacementFrom({ is_gguf: true, offloaded_layers: 29, offload_total_layers: 29, offload_overridden: false });
  assert.equal(fitted?.layersOverridden, undefined);
});
