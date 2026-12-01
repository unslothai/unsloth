// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Engines come from GET /api/engines: an id this build has never heard of works end to end.

import assert from "node:assert/strict";
import test from "node:test";
import type { EngineStatus } from "../src/features/model-picker/api/engines.ts";
import {
  installLocalStorageFake,
  readSrc,
  registerStoreStubResolver,
} from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const {
  ggufOnManagedEngine,
  engineForModel,
  engineLoadsModel,
  engineDisplayName,
  isManagedEngineId,
  isStackEngine,
  rememberEngineNames,
} = await import("../src/lib/managed-engine.ts");
const {
  enginesForModel,
  hasPrecisionChoice,
  isEngineReady,
  precisionAfterEngineSwitch,
  supportsPrecision,
} = await import("../src/features/model-picker/api/engines.ts");
const {
  confirmManagedEngineIfNeeded,
  offeredEngines,
  useManagedEngineOfferStore,
} = await import("../src/features/model-picker/hooks/managed-engine-offer.ts");
const {
  DEFAULT_PER_MODEL_CONFIG,
  listPerModelConfigs,
  normalizePerModelConfig,
  savePerModelConfig,
} = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { fromApiOverride, toApiOverride } = await import(
  "../src/features/model-picker/api/model-overrides.ts"
);
const { nonStackEngineFields } = await import(
  "../src/features/chat/lib/engine-launch-fields.ts"
);
const { residentRuntimeMatchesConfig } = await import(
  "../src/features/chat/lib/resident-config-match.ts"
);
const { managedEngineFailureLogTarget } = await import(
  "../src/features/settings/lib/managed-engine-log-target.ts"
);

const row = (patch: Partial<EngineStatus>): EngineStatus => ({
  engine: "vllm",
  version: "1.0.0",
  installed_version: "1.0.0",
  installed: true,
  current: true,
  in_use: false,
  can_rollback: false,
  unsupported_reason: null,
  job: { state: "idle", phase: null, message: "" },
  ...patch,
});
const TABBY = row({
  engine: "tabbyapi",
  name: "ExLlamaV3",
  formats: ["exl3", "safetensors"],
  precisions: ["auto"],
});
const VLLM = row({
  engine: "vllm",
  name: "vLLM",
  precisions: ["auto", "bf16", "fp8"],
});

test("an engine is listed under the name the API gives it", () => {
  assert.equal(engineDisplayName("tabbyapi", [VLLM, TABBY]), "ExLlamaV3");
  assert.equal(engineDisplayName("vllm", [VLLM, TABBY]), "vLLM");
  // A row without a name: the two original engines keep their labels, others show the id.
  assert.equal(
    engineDisplayName("sglang", [row({ engine: "sglang" })]),
    "SGLang",
  );
  assert.equal(engineDisplayName("vllm", []), "vLLM");
  assert.equal(
    engineDisplayName("strata", [row({ engine: "strata" })]),
    "strata",
  );
  assert.equal(engineDisplayName("toString", []), "toString");
  // Callers with no list at hand read the last response.
  rememberEngineNames([VLLM, TABBY]);
  assert.equal(engineDisplayName("tabbyapi"), "ExLlamaV3");
  rememberEngineNames([]);
  assert.equal(engineDisplayName("tabbyapi"), "tabbyapi");

  const picker = readSrc(
    "features/model-picker/components/inference-engines.tsx",
  );
  assert.doesNotMatch(picker, /vllm: "vLLM"/);
  assert.match(
    picker,
    /engines\.map\(\(engine\) => \(\s*<SelectItem\s+key=\{engine\.engine\}\s+value=\{engine\.engine\}[\s\S]{0,120}\{nameOf\(engine\)\}/,
  );
  assert.match(picker, /label=\{nameOf\(engine\)\}/);
  const dialog = readSrc(
    "features/model-picker/components/managed-engine-offer-dialog.tsx",
  );
  assert.match(dialog, /Load with \{nameOf\(engine\.engine\)\}/);
  // The offer carries the names, so the title is right before the engine list loads.
  assert.match(
    dialog,
    /offer\?\.names\?\.\[id\] \?\? engineDisplayName\(id, engines\)/,
  );
  assert.match(dialog, /exl3: "EXL3"/);
  assert.match(
    readSrc("features/model-picker/hooks/use-engines.ts"),
    /repoId: engineDisplayName\(engine\.engine, result\)/,
  );
});

test("any engine id is selectable; only auto and blanks are not", async () => {
  for (const id of ["tabbyapi", "strata", "maya", "vllm", "sglang"]) {
    assert.equal(isManagedEngineId(id), true);
  }
  for (const value of ["auto", "", "  ", null, undefined, 3]) {
    assert.equal(isManagedEngineId(value), false);
  }
  assert.equal(isEngineReady(TABBY), true);
  assert.deepEqual(
    offeredEngines({ quantization: "exl3", engines: ["tabbyapi", "vllm"] }),
    ["tabbyapi", "vllm"],
  );
  const chosen = confirmManagedEngineIfNeeded("m", {
    quantization: "exl3",
    engines: ["tabbyapi"],
  });
  assert.equal(useManagedEngineOfferStore.getState().open, true);
  useManagedEngineOfferStore.getState().resolve("tabbyapi");
  assert.equal(await chosen, "tabbyapi");
});

test("a stored engine id survives the persisted-config round trip", () => {
  const config = normalizePerModelConfig({
    engine: "tabbyapi",
    selectedGpuIds: [1],
  });
  assert.equal(config.engine, "tabbyapi");
  assert.deepEqual(config.selectedGpuIds, [1]);
  assert.equal(
    normalizePerModelConfig(JSON.parse(JSON.stringify(config))).engine,
    "tabbyapi",
  );

  assert.equal(savePerModelConfig("org/model-exl3", null, config), true);
  const stored = listPerModelConfigs().find(
    (entry) => entry.modelId === "org/model-exl3",
  );
  assert.equal(stored?.config.engine, "tabbyapi");

  const wire = toApiOverride(config);
  assert.equal(wire.engine, "tabbyapi");
  assert.equal(fromApiOverride(wire).engine, "tabbyapi");
  assert.equal(fromApiOverride({ engine: "maya" }).engine, "maya");

  assert.equal(normalizePerModelConfig({ engine: "" }).engine, "auto");
  assert.equal(normalizePerModelConfig({ engine: "vllm" }).engine, "vllm");
  assert.equal(normalizePerModelConfig({ engine: "sglang" }).engine, "sglang");
});

test("only vLLM and SGLang take the stack load options", () => {
  assert.equal(isStackEngine("vllm"), true);
  assert.equal(isStackEngine("sglang"), true);
  for (const id of ["tabbyapi", "strata", "auto", undefined]) {
    assert.equal(isStackEngine(id), false);
  }
  assert.equal(hasPrecisionChoice(TABBY), false);
  assert.equal(hasPrecisionChoice(VLLM), true);
  assert.equal(hasPrecisionChoice(row({ engine: "sglang" })), true);
  assert.equal(
    hasPrecisionChoice(row({ engine: "next", precisions: ["auto", "fp8"] })),
    true,
  );
  assert.equal(hasPrecisionChoice(undefined), false);
  assert.equal(supportsPrecision(TABBY, "fp8"), false);
  assert.equal(precisionAfterEngineSwitch("fp8", TABBY), "auto");
  assert.equal(precisionAfterEngineSwitch("fp8", VLLM), "fp8");

  const stackPicks = {
    enginePrecision: "fp8" as const,
    engineParallelism: "pipeline" as const,
    engineKvCacheDtype: "fp8" as const,
    engineSeed: 7,
    engineGpuMemoryUtilization: 0.5,
  };
  const tabby = normalizePerModelConfig({ engine: "tabbyapi", ...stackPicks });
  assert.equal(tabby.enginePrecision, "auto");
  assert.equal(tabby.engineParallelism, "tensor");
  assert.equal(tabby.engineKvCacheDtype, "auto");
  assert.equal(tabby.engineSeed, null);
  assert.equal(tabby.engineGpuMemoryUtilization, null);
  for (const engine of ["vllm", "sglang", "auto"]) {
    const kept = normalizePerModelConfig({ engine, ...stackPicks });
    assert.deepEqual(
      [
        kept.enginePrecision,
        kept.engineParallelism,
        kept.engineKvCacheDtype,
        kept.engineSeed,
        kept.engineGpuMemoryUtilization,
      ],
      ["fp8", "pipeline", "fp8", 7, 0.5],
    );
  }

  assert.deepEqual(nonStackEngineFields("tabbyapi"), {
    engine_precision: "auto",
    engine_parallelism: "tensor",
    engine_kv_cache_dtype: "auto",
    engine_seed: null,
    engine_gpu_memory_utilization: null,
  });
  for (const engine of ["vllm", "sglang", "auto", undefined]) {
    assert.deepEqual(nonStackEngineFields(engine), {});
  }

  const picker = readSrc(
    "features/model-picker/components/inference-engines.tsx",
  );
  assert.match(picker, /const stackOptions = isStackEngine\(value\);/);
  assert.match(
    picker,
    /\{hasPrecisionChoice\(selected\) && \(\s*<div className="space-y-2">[\s\S]{0,200}managedEngines\.precision"/,
  );
  assert.match(picker, /\{stackOptions && selectedGpuIds\.length > 1 && \(/);
  const gated = picker.slice(
    picker.indexOf("{stackOptions && (\n            <>"),
  );
  for (const key of ["kvCache", "gpuMemory", "seed"]) {
    assert.ok(gated.includes(`t("managedEngines.${key}")`), key);
  }
  assert.ok(gated.indexOf("</>") < gated.indexOf("<EngineInstall"));
});

test("a resident engine without stack options is matched on engine and GPUs alone", () => {
  const standing = {
    speculativeType: "auto",
    gpuMemoryMode: "auto" as const,
    gpuLayers: -1,
    nCpuMoe: 0,
    reconcileGpuIds: (ids: number[] | null) => ids,
    resolveContextLength: (value: number | null) => value ?? 0,
    parallelSlots: 1,
    splitRatio: null,
    normalizeSpeculative: (value: string | null | undefined) => value ?? null,
  };
  const config = {
    ...DEFAULT_PER_MODEL_CONFIG,
    engine: "tabbyapi",
    selectedGpuIds: [0],
  };
  const status = { engine: "tabbyapi", gpu_ids: [0] };
  assert.equal(residentRuntimeMatchesConfig(status, config, standing), true);
  assert.equal(
    residentRuntimeMatchesConfig(
      { ...status, engine_seed: 4, engine_kv_cache_dtype: "fp8" },
      config,
      standing,
    ),
    true,
  );
  assert.equal(
    residentRuntimeMatchesConfig({ ...status, gpu_ids: [1] }, config, standing),
    false,
  );
  assert.equal(
    residentRuntimeMatchesConfig(
      { ...status, engine: "strata" },
      config,
      standing,
    ),
    false,
  );
  assert.equal(
    residentRuntimeMatchesConfig({ engine: "auto" }, config, standing),
    false,
  );
});

test("a new engine's load failure opens its own log family", () => {
  const detail = {
    code: "managed_engine_load_failed",
    log_family: "tabbyapi",
    log_path: "/tmp/logs/tabbyapi/tabbyapi-1.log",
  };
  assert.deepEqual(managedEngineFailureLogTarget(detail), {
    family: "tabbyapi",
    path: detail.log_path,
  });
  for (const family of [
    "server",
    "llama-server",
    "diffusion-server",
    "lemonade",
    "desktop-shell",
    "",
    3,
  ]) {
    assert.equal(
      managedEngineFailureLogTarget({ ...detail, log_family: family }),
      null,
    );
  }
});

const STRATA = row({
  engine: "strata",
  name: "Strata",
  formats: ["gguf"],
  precisions: ["auto"],
});
const SGLANG = row({
  engine: "sglang",
  name: "SGLang",
  formats: ["safetensors"],
});
const ALL = [{ ...VLLM, formats: ["safetensors"] }, SGLANG, TABBY, STRATA];
const ids = (rows: EngineStatus[]) => rows.map((engine) => engine.engine);

test("a GGUF model lists only gguf-capable engines", () => {
  assert.deepEqual(ids(enginesForModel(ALL, { isGguf: true })), ["strata"]);
  assert.deepEqual(
    ids(enginesForModel([VLLM, SGLANG, TABBY], { isGguf: true })),
    [],
  );
  const both = row({ engine: "maya", formats: ["gguf", "safetensors"] });
  assert.deepEqual(ids(enginesForModel([both], { isGguf: true })), ["maya"]);
  assert.deepEqual(ids(enginesForModel([both], { isGguf: false })), ["maya"]);
});

test("a safetensors model does not list a gguf-only engine", () => {
  assert.deepEqual(ids(enginesForModel(ALL, { isGguf: false })), [
    "vllm",
    "sglang",
    "tabbyapi",
  ]);
  assert.equal(
    engineLoadsModel({ formats: ["exl3"] }, { isGguf: false }),
    true,
  );
  assert.equal(
    engineLoadsModel({ formats: ["exl3"] }, { isGguf: true }),
    false,
  );
});

test("a row without formats behaves as a safetensors engine", () => {
  for (const formats of [undefined, null, []]) {
    assert.equal(engineLoadsModel({ formats }, { isGguf: false }), true);
    assert.equal(engineLoadsModel({ formats }, { isGguf: true }), false);
  }
  assert.deepEqual(
    ids(enginesForModel([row({ engine: "vllm" })], { isGguf: true })),
    [],
  );
  assert.deepEqual(
    ids(enginesForModel([row({ engine: "vllm" })], { isGguf: false })),
    ["vllm"],
  );
});

test("the picker is offered to GGUF models and filters by format", () => {
  const picker = readSrc(
    "features/model-picker/components/inference-engines.tsx",
  );
  assert.match(
    picker,
    /const engines = enginesForModel\(allEngines, \{ isGguf \}\);/,
  );
  assert.match(
    picker,
    /value === "auto" &&\s+\(isGguf \|\| allEngines\.length > 0\) &&\s+engines\.every\(\(engine\) => engine\.unsupported_reason\)/,
  );
  const page = readSrc(
    "features/model-picker/components/model-config-page.tsx",
  );
  assert.match(
    page,
    /\{!targetIsMlx && !targetIsNpu && !classifiedIsDiffusion && !target\.meta\.isLora && !target\.meta\.audioType && \(\s*<InferenceEnginePicker isGguf=\{target\.isGguf\}/,
  );
  assert.match(
    page,
    /value=\{engineForModel\(config\.engine, target\.isGguf\)\}/,
  );
});

test("a GGUF model keeps and sends its engine id", () => {
  const config = normalizePerModelConfig({ engine: "strata", gpuLayers: 12 });
  assert.equal(savePerModelConfig("org/model-GGUF", "Q4_K_M", config), true);
  const stored = listPerModelConfigs().find(
    (entry) =>
      entry.modelId.toLowerCase() === "org/model-gguf" &&
      entry.ggufVariant?.toLowerCase() === "q4_k_m",
  );
  assert.equal(stored?.config.engine, "strata");
  assert.equal(toApiOverride(stored?.config ?? null).engine, "strata");
  assert.equal(fromApiOverride({ engine: "strata" }).engine, "strata");

  assert.equal(engineForModel("strata", true), "strata");
  assert.equal(engineForModel("strata", false), "strata");
  assert.equal(engineForModel("vllm", false), "vllm");
  for (const stale of ["vllm", "sglang", "auto", undefined, ""]) {
    assert.equal(engineForModel(stale, true), "auto");
  }
  assert.match(
    readSrc("features/chat/hooks/use-chat-model-runtime.ts"),
    /engine: engineForModel\(loadEngineFields\.engine, isGguf\),[\s\S]{0,260}gguf_variant: ggufVariant \?\? null,/,
  );
  assert.match(
    readSrc("features/chat/shared-composer.tsx"),
    /const paneEngine = engineForModel\(ownConfig\.engine, targetIsGguf\);/,
  );

  const standing = {
    speculativeType: "auto",
    gpuMemoryMode: "auto" as const,
    gpuLayers: -1,
    nCpuMoe: 0,
    reconcileGpuIds: (gpuIds: number[] | null) => gpuIds,
    resolveContextLength: (value: number | null) => value ?? 0,
    parallelSlots: 1,
    splitRatio: null,
    normalizeSpeculative: (value: string | null | undefined) => value ?? null,
  };
  const picked = { ...DEFAULT_PER_MODEL_CONFIG, engine: "strata" };
  assert.equal(
    residentRuntimeMatchesConfig(
      { engine: "strata", is_gguf: true },
      picked,
      standing,
    ),
    true,
  );
  assert.equal(
    residentRuntimeMatchesConfig(
      { engine: "auto", is_gguf: true },
      picked,
      standing,
    ),
    false,
  );
});

test("a GGUF model on Default keeps the llama.cpp controls; another engine hides them", () => {
  for (const engine of ["auto", undefined, "", "vllm", "sglang"]) {
    assert.equal(ggufOnManagedEngine(true, engine), false);
  }
  assert.equal(ggufOnManagedEngine(true, "strata"), true);
  for (const engine of ["auto", "vllm", "strata", "tabbyapi"]) {
    assert.equal(ggufOnManagedEngine(false, engine), false);
  }

  const page = readSrc(
    "features/model-picker/components/model-config-page.tsx",
  );
  assert.match(
    page,
    /const onManagedEngine = ggufOnManagedEngine\(\s*target\.isGguf,\s*configState\.engine,\s*\);/,
  );
  // Estimate, loaded placement, the Advanced toggle and its llama.cpp groups all follow the flag.
  assert.match(
    page,
    /\{!onManagedEngine && \(memoryEstimateRequest != null \|\| estimateAwaitingProbe\)/,
  );
  assert.match(
    page,
    /isActiveModel && target\.isGguf && !onManagedEngine && !audioRuntimeGguf \? \(/,
  );
  assert.match(page, /\{!onManagedEngine && \(\s*<AdvancedSettingsToggle/);
  assert.match(page, /const showAdvanced =\s*!onManagedEngine &&/);
  assert.match(page, /\{showAdvanced && \(\s*<GgufAdvancedSettings/);
  assert.equal(page.match(/<GgufAdvancedSettings/g)?.length, 1);
  // Context length and the engine picker are not gated on it.
  assert.match(
    page,
    /\{target\.isGguf && !audioRuntimeGguf && \(\s*<>\s*<GgufContextLengthSetting/,
  );
  assert.match(
    page,
    /\{!targetIsMlx && !targetIsNpu && !classifiedIsDiffusion && !target\.meta\.isLora && !target\.meta\.audioType && \(\s*<InferenceEnginePicker/,
  );
});
