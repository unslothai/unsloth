// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import {
  installLocalStorageFake,
  registerStoreStubResolver,
  readSrc,
} from "./helpers/kit.ts";
registerStoreStubResolver();
const { store } = installLocalStorageFake();
const {
  DEFAULT_PER_MODEL_CONFIG,
  normalizePerModelConfig,
  isDefaultConfig,
  savePerModelConfig,
  resolveInitialConfig,
  toStoredPerModelConfig,
} = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { fromApiOverride, toApiOverride } = await import(
  "../src/features/model-picker/api/model-overrides.ts"
);
const { perModelConfigsEqual } = await import(
  "../src/features/model-picker/model-config/apply-per-model-config.ts"
);
const { loadedConfigSignature } = await import(
  "../src/features/model-picker/model-config/config-signature.ts"
);
const { llamaServerLoadFields, validateRequestBody } = await import(
  "../src/features/chat/lib/load-request.ts"
);
const profile = "00000000-0000-4000-8000-000000000001";
const model = "org/test-GGUF";
const cfg = { ...DEFAULT_PER_MODEL_CONFIG, llamaRuntimeId: profile };
test("runtime-only per-quant config persists and older field-only configs retain their schema", () => {
  store.clear();
  assert.equal(
    normalizePerModelConfig({ llamaRuntimeId: profile }).llamaRuntimeId,
    profile,
  );
  assert.equal(
    normalizePerModelConfig({ llamaRuntimeId: "C:/untrusted.exe" })
      .llamaRuntimeId,
    undefined,
  );
  assert.equal(isDefaultConfig(cfg), false);
  assert.equal(
    isDefaultConfig({ ...DEFAULT_PER_MODEL_CONFIG, llamaRuntimeId: "default" }),
    false,
  );
  assert.equal(toStoredPerModelConfig(cfg).version, 19);
  assert.equal(
    toStoredPerModelConfig({ ...DEFAULT_PER_MODEL_CONFIG, kvCacheDtype: "f16" })
      .version,
    18,
  );
  assert.equal(savePerModelConfig(model, "Q4_K_M", cfg), true);
  assert.equal(
    resolveInitialConfig(model, "Q4_K_M").config.llamaRuntimeId,
    profile,
  );
  assert.equal(
    resolveInitialConfig(model, "Q8_0").config.llamaRuntimeId,
    undefined,
  );
});
test("API omission preserves a local choice and explicit Default replaces a named choice", () => {
  assert.equal(toApiOverride(cfg).llama_runtime_id, profile);
  assert.equal(
    toApiOverride(DEFAULT_PER_MODEL_CONFIG).llama_runtime_id,
    undefined,
  );
  assert.equal(
    toApiOverride({ ...cfg, llamaRuntimeId: "default" }).llama_runtime_id,
    "default",
  );
  assert.equal(fromApiOverride({}, cfg).llamaRuntimeId, profile);
  assert.equal(
    fromApiOverride({ llama_runtime_id: "default" }, cfg).llamaRuntimeId,
    "default",
  );
  assert.equal(perModelConfigsEqual(cfg, DEFAULT_PER_MODEL_CONFIG), false);
  assert.notEqual(
    loadedConfigSignature(cfg),
    loadedConfigSignature(DEFAULT_PER_MODEL_CONFIG),
  );
});
test("only stock or alternate llama.cpp chat receives the exact selection and transient revision", () => {
  const settings = { ...cfg, expectedLlamaRuntimeRevision: "a".repeat(64) };
  const fields = llamaServerLoadFields(settings, {
    isGguf: true,
    isDiffusion: false,
    engine: "auto",
  });
  assert.equal(fields.llama_runtime_id, profile);
  assert.equal(
    fields.expected_llama_runtime_revision,
    settings.expectedLlamaRuntimeRevision,
  );
  for (const target of [
    { isGguf: false, isDiffusion: false },
    { isGguf: true, isDiffusion: true },
    { isGguf: true, isDiffusion: false, engine: "vllm" },
  ]) {
    assert.equal(
      llamaServerLoadFields(settings, target).llama_runtime_id,
      undefined,
    );
  }
  assert.equal(
    llamaServerLoadFields(DEFAULT_PER_MODEL_CONFIG, {
      isGguf: true,
      isDiffusion: false,
    }).llama_runtime_id,
    undefined,
  );
  assert.equal(
    llamaServerLoadFields(
      { ...cfg, llamaRuntimeId: "default" },
      { isGguf: true, isDiffusion: false },
    ).llama_runtime_id,
    "default",
  );
  const body = validateRequestBody(
    {
      model_path: model,
      hf_token: null,
      max_seq_length: 0,
      load_in_4bit: true,
      is_lora: false,
      ...fields,
    },
    null,
  );
  assert.equal(body.llama_runtime_id, profile);
  assert.equal(
    body.expected_llama_runtime_revision,
    settings.expectedLlamaRuntimeRevision,
  );
  assert.equal(
    "expectedLlamaRuntimeRevision" in normalizePerModelConfig(settings),
    false,
  );
});

test("portable links never export or apply a machine-local runtime identifier", async () => {
  const { createRunConfigLink, parseRunConfigLink } = await import(
    "./helpers/sharing-links.ts"
  );
  const { mergeSharedRunConfig } = await import(
    "../src/features/model-picker/sharing/fields.ts"
  );
  const url = createRunConfigLink({
    config: { ...cfg, customContextLength: 8192 },
  } as never);
  assert.equal(url.includes(profile), false);
  const imported = parseRunConfigLink(`${url}&llamaRuntimeId=default`);
  assert.equal(imported.kind, "valid");
  if (imported.kind === "valid") {
    assert.equal("llamaRuntimeId" in imported.value.config, false);
    assert.equal(
      mergeSharedRunConfig(cfg, imported.value.config).llamaRuntimeId,
      profile,
    );
  }
});

test("a named validation revision must match the selected profile before load", async () => {
  const { validatedLlamaRuntimeRevision } = await import(
    "../src/features/chat/lib/load-request.ts"
  );
  const request = { llama_runtime_id: profile };
  assert.equal(
    validatedLlamaRuntimeRevision(request, {
      llama_runtime_id: profile,
      llama_runtime_revision: "b".repeat(64),
    }),
    "b".repeat(64),
  );
  assert.throws(() =>
    validatedLlamaRuntimeRevision(request, {
      llama_runtime_id: "default",
      llama_runtime_revision: "b".repeat(64),
    }),
  );
  assert.throws(() =>
    validatedLlamaRuntimeRevision(request, { llama_runtime_id: profile }),
  );
  assert.equal(validatedLlamaRuntimeRevision({}, {}), undefined);
  assert.equal(
    validatedLlamaRuntimeRevision({ llama_runtime_id: "default" }, {}),
    undefined,
  );
});

test("resident config comparison uses verified named revision and rejects stock or another named build", async () => {
  const { residentRuntimeMatchesConfig } = await import(
    "../src/features/chat/lib/resident-config-match.ts"
  );
  const named = {
    llama_runtime_id: profile,
    llama_runtime_revision: "a".repeat(64),
    llama_runtime_stale: false,
  };
  const standing = {
    speculativeType: "auto",
    gpuMemoryMode: "auto" as const,
    gpuLayers: -1,
    nCpuMoe: 0,
    reconcileGpuIds: (ids: number[] | null) => ids,
    resolveContextLength: (ctx: number | null) => ctx ?? 0,
    parallelSlots: 1,
    splitRatio: null,
    normalizeSpeculative: (v: string | null | undefined) => v ?? null,
    expectedRuntimeRevision: "a".repeat(64),
  };
  assert.equal(residentRuntimeMatchesConfig(named, cfg, standing), true);
  const pinned = {...cfg, selectedGpuIds:[3], selectedGpuIndexKind:"vulkan" as const};
  const resident = {...named, requested_gpu_ids:[3]};
  assert.equal(residentRuntimeMatchesConfig({...resident,requested_gpu_index_kind:"vulkan"},pinned,standing),true);
  assert.equal(residentRuntimeMatchesConfig({...resident,requested_gpu_index_kind:"physical"},pinned,standing),false);
  assert.equal(residentRuntimeMatchesConfig(resident,pinned,standing),false);

  assert.equal(
    residentRuntimeMatchesConfig(named, cfg, {
      ...standing,
      expectedRuntimeRevision: "b".repeat(64),
    }),
    false,
  );
  assert.equal(residentRuntimeMatchesConfig({}, cfg, standing), false);
  assert.equal(
    residentRuntimeMatchesConfig(named, DEFAULT_PER_MODEL_CONFIG, standing),
    false,
  );
  assert.equal(residentRuntimeMatchesConfig(named, null, standing), false);
});

test("a named GPU pin retains its ordinal namespace without a Default inventory", async () => {
  const { preserveNamedGpuSelection } = await import("../src/hooks/gpu-selection.ts");
  assert.deepEqual(preserveNamedGpuSelection(profile,[7,1],"vulkan"), {ids:[7,1],indexKind:"vulkan"});
  assert.deepEqual(preserveNamedGpuSelection(profile,[2],undefined), {ids:[2],indexKind:"physical"});
  assert.deepEqual(preserveNamedGpuSelection(profile,[2],null), {ids:[2],indexKind:null});
  assert.equal(preserveNamedGpuSelection("default",[7],"vulkan"), undefined);
  assert.equal(preserveNamedGpuSelection(undefined,[7],"vulkan"), undefined);
});
test("named GPU namespace is sent with the exact pin on validate and load", () => {
  const target = {isGguf:true,isDiffusion:false,engine:"auto"};
  const fields = llamaServerLoadFields({...cfg, selectedGpuIds:[7,1], selectedGpuIndexKind:"vulkan"}, target);
  assert.equal(fields.expected_gpu_index_kind,"vulkan");
  assert.equal(validateRequestBody({model_path:model,hf_token:null,max_seq_length:0,load_in_4bit:true,is_lora:false,gpu_ids:[7,1],...fields},null).expected_gpu_index_kind,"vulkan");
  assert.equal(llamaServerLoadFields({...cfg, selectedGpuIds:[2]}, target).expected_gpu_index_kind,"physical");
  assert.throws(() => llamaServerLoadFields({...cfg,selectedGpuIds:[2],selectedGpuIndexKind:null},target), /GPU.*namespace/i);
  assert.equal(llamaServerLoadFields({...cfg,selectedGpuIds:null,selectedGpuIndexKind:null},target).expected_gpu_index_kind,undefined);
  for (const t of [{...target,isDiffusion:true},{...target,isGguf:false},{...target,engine:"strata"}]) {
    assert.equal(llamaServerLoadFields({...cfg,selectedGpuIds:[7],selectedGpuIndexKind:"vulkan"},t).expected_gpu_index_kind,undefined);
  }
  assert.equal(llamaServerLoadFields({...cfg,llamaRuntimeId:"default",selectedGpuIds:[7],selectedGpuIndexKind:"vulkan"},target).expected_gpu_index_kind,undefined);
});


test("an unavailable server runtime is displayed without sending it back or silently loading Default", () => {
  const unavailable = fromApiOverride({ llama_runtime_id: "unavailable" }, cfg);
  assert.equal(unavailable.llamaRuntimeId, "unavailable");
  assert.equal(normalizePerModelConfig(unavailable).llamaRuntimeId, "unavailable");
  assert.equal(toApiOverride(unavailable).llama_runtime_id, undefined);
  assert.throws(() => llamaServerLoadFields(unavailable, {isGguf:true,isDiffusion:false,engine:"auto"}), /Invalid selected/);
  assert.equal(toApiOverride({...unavailable,llamaRuntimeId:"default"}).llama_runtime_id, "default");
});

test("explicit stock Default retains legacy-readable settings while named choices require v19", () => {
  const stock = {...DEFAULT_PER_MODEL_CONFIG, customContextLength: 8192, kvCacheDtype: "f16" as const};
  const stored = toStoredPerModelConfig({...stock, llamaRuntimeId: "default"});
  assert.equal(stored.version, toStoredPerModelConfig(stock).version);
  assert.equal(stored.llamaRuntimeId, "default");
  assert.equal(normalizePerModelConfig(stored).customContextLength, 8192);
  assert.equal(toApiOverride(normalizePerModelConfig(stored)).llama_runtime_id, "default");
  assert.equal(toStoredPerModelConfig({...stock, llamaRuntimeId: profile}).version, 19);
  assert.equal(toStoredPerModelConfig({...stock, llamaRuntimeId: "unavailable"}).version, 19);
});


test("UI comparisons equate absent and explicit Default without discarding server-write intent", async () => {
  const { runtimeChoiceForUiComparison } = await import(
    "../src/features/model-picker/model-config/per-model-config.ts"
  );
  const explicit = { ...DEFAULT_PER_MODEL_CONFIG, llamaRuntimeId: "default" };
  assert.equal(perModelConfigsEqual(runtimeChoiceForUiComparison(explicit),
    runtimeChoiceForUiComparison(DEFAULT_PER_MODEL_CONFIG)), true);
  assert.equal(isDefaultConfig(runtimeChoiceForUiComparison(explicit)), true);
  assert.equal(isDefaultConfig(explicit), false);
  assert.equal(toApiOverride(explicit).llama_runtime_id, "default");
  assert.equal(explicit.llamaRuntimeId, "default");
  assert.equal(perModelConfigsEqual(runtimeChoiceForUiComparison(cfg),
    runtimeChoiceForUiComparison(explicit)), false);
  assert.equal(perModelConfigsEqual(runtimeChoiceForUiComparison({ ...cfg, llamaRuntimeId: "unavailable" }),
    runtimeChoiceForUiComparison(explicit)), false);
});


test("Model Config compares effective Default but saves explicit choices unchanged", () => {
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(page, /const atDefault =[\s\S]*?runtimeChoiceForUiComparison\(normalizePerModelConfig\(/);
  assert.match(page, /const matchesStored =[\s\S]*?runtimeChoiceForUiComparison\(storedRecord.config\)/);
  assert.match(page, /const forSetStore = \(next: PerModelConfig\) =>\s*runtimeChoiceForUiComparison\(normalizedForSetPersistence\(next\)\)/);
  assert.match(page, /const saveSharedSet =[\s\S]*?const stored = normalizedForSetPersistence\(committed\)/);
  assert.match(page, /const committedCustomName =[\s\S]*?isDefaultConfig\(forSetStore\(committed\)\)/);
});


test("Default reset stays unnamed but persists the explicit runtime marker", async () => {
  const { runSettingsPersistenceMode } = await import(
    "../src/features/model-picker/model-config/per-model-config.ts"
  );
  const explicit = { ...DEFAULT_PER_MODEL_CONFIG, llamaRuntimeId: "default" };
  for (const savedRemember of [false, true]) {
    store.clear();
    assert.equal(runSettingsPersistenceMode(explicit, false, savedRemember), "save");
    assert.equal(savePerModelConfig(model, "Q4_K_M", explicit), true);
    assert.equal(resolveInitialConfig(model, "Q4_K_M").config.llamaRuntimeId, "default");
    assert.equal(toApiOverride(explicit).llama_runtime_id, "default");
    assert.equal(runSettingsPersistenceMode(DEFAULT_PER_MODEL_CONFIG, false, savedRemember),
      savedRemember ? "forget" : "none");
    for (const unresolved of [cfg, {...cfg, llamaRuntimeId: "unavailable"},
      {...explicit, customContextLength: 8192}]) {
      assert.equal(runSettingsPersistenceMode(unresolved, false, savedRemember), "refuse");
      assert.equal(runSettingsPersistenceMode(unresolved, true, savedRemember), "save");
    }
  }
  const page = readSrc("features/model-picker/components/model-config-page.tsx");
  assert.match(page, /const committedCustomName =[\s\S]*?isDefaultConfig\(forSetStore\(committed\)\)/);
  assert.match(page, /let loadSet = selectedSet \?\? committedCustomName\(effectiveRuntimeConfig\)/);
  assert.match(page, /const target = into \?\? committedCustomName\(effectiveRuntimeConfig\)/);
  assert.match(page, /persistConfig\(effectiveRuntimeConfig, loadSet !== null\)/);
  assert.match(page, /runSettingsPersistenceMode\(normalized, keep, savedRemember\)/);
  assert.match(page, /retain \? normalized : null/);
  assert.match(page, /const pendingRuntimeReset = /);
});

test("unread runtime omission is not displayed as an already-selected Default", async () => {
  const { applySavedSetRuntimeChoice } = await import(
    "../src/features/model-picker/model-config/saved-run-settings.ts"
  );
  const unread = applySavedSetRuntimeChoice(DEFAULT_PER_MODEL_CONFIG, cfg, cfg, false);
  assert.equal(toApiOverride(unread).llama_runtime_id, undefined);
  const chooser = readSrc("features/model-picker/components/llama-runtime-choice.tsx");
  // The Radix picker must have no selected option while the runtime is omitted.
  // Otherwise selecting the currently displayed Default cannot fire the reset.
  assert.match(chooser, /const selected = value \?\? "";/);
  assert.match(chooser, /<Select value=\{selected\} onValueChange=\{select\}/);
  assert.match(chooser, /<SelectValue placeholder=\{/);
  assert.match(chooser, /runtimeSwitchNeedsGpuReset\(selected, id, gpuIds, tensorSplit\)/);
  const { runtimeSwitchNeedsGpuReset } = await import(
    "../src/features/settings/api/llama-runtime-payload.ts"
  );
  assert.equal(runtimeSwitchNeedsGpuReset("", "default", [0], [1]), true);
  assert.equal(runtimeSwitchNeedsGpuReset("", "default", null, null), false);
  assert.equal(toApiOverride({ ...unread, llamaRuntimeId: "default" }).llama_runtime_id, "default");
});
