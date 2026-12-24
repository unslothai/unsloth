// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { normalizePerModelConfig, isDefaultConfig } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { fromApiOverride, toApiOverride } = await import(
  "../src/features/model-picker/api/model-overrides.ts"
);
const { engineLaunchFieldsFrom, engineLaunchFieldsFromParams, nonStackEngineFields } =
  await import("../src/features/chat/lib/engine-launch-fields.ts");
const { residentRuntimeMatchesConfig } = await import(
  "../src/features/chat/lib/resident-config-match.ts"
);

const picks = { engineMtp: "off" as const, engineParallelRequests: 4 };

test("Strata keeps its draft layer and parallel picks, other engines drop them", () => {
  const strata = normalizePerModelConfig({ engine: "strata", ...picks });
  assert.equal(strata.engineMtp, "off");
  assert.equal(strata.engineParallelRequests, 4);
  assert.equal(isDefaultConfig(strata), false);
  for (const engine of ["auto", "vllm", "sglang", "tabbyapi"]) {
    const other = normalizePerModelConfig({ engine, ...picks });
    assert.equal(other.engineMtp, "auto");
    assert.equal(other.engineParallelRequests, null);
  }
  for (const count of [0, 65, 2.5, "4"]) {
    assert.equal(
      normalizePerModelConfig({ engine: "strata", engineParallelRequests: count as never })
        .engineParallelRequests,
      null,
    );
  }
  assert.equal(
    normalizePerModelConfig({ engine: "strata", engineMtp: "sometimes" as never }).engineMtp,
    "auto",
  );
});

test("a Strata load sends the picks and every other engine sends the defaults", () => {
  const params = { engineMtp: "on" as const, engineParallelRequests: 8 };
  assert.deepEqual(
    { ...engineLaunchFieldsFromParams(params), ...nonStackEngineFields("strata") },
    {
      engine_precision: "auto",
      engine_parallelism: "tensor",
      engine_kv_cache_dtype: "auto",
      engine_seed: null,
      engine_gpu_memory_utilization: null,
      engine_mtp: "on",
      engine_parallel_requests: 8,
      engine_vram_reserve_mib: null,
      engine_yarn_factor: null,
    },
  );
  for (const engine of ["auto", "vllm", "tabbyapi"]) {
    const fields = { ...engineLaunchFieldsFromParams(params), ...nonStackEngineFields(engine) };
    assert.equal(fields.engine_mtp, "auto");
    assert.equal(fields.engine_parallel_requests, null);
  }
  assert.deepEqual(
    engineLaunchFieldsFrom({ engine_mtp: "off", engine_parallel_requests: 2 }),
    {
      engine_kv_cache_dtype: "auto",
      engine_seed: null,
      engine_gpu_memory_utilization: null,
      engine_mtp: "off",
      engine_parallel_requests: 2,
      engine_vram_reserve_mib: null,
      engine_yarn_factor: null,
    },
  );
});

test("a changed Strata pick reloads the resident model", () => {
  const standing = {
    speculativeType: null,
    gpuMemoryMode: "auto" as const,
    gpuLayers: -1,
    nCpuMoe: 0,
    reconcileGpuIds: (ids: number[] | null) => ids,
    resolveContextLength: (length: number | null) => length ?? 0,
    parallelSlots: 1,
    splitRatio: null,
    normalizeSpeculative: (value: string | null | undefined) => value ?? null,
  };
  const config = normalizePerModelConfig({ engine: "strata", ...picks });
  const status = {
    engine: "strata",
    is_gguf: true,
    engine_mtp: "off" as const,
    engine_parallel_requests: 4,
  };
  assert.equal(residentRuntimeMatchesConfig(status, config, standing), true);
  assert.equal(
    residentRuntimeMatchesConfig({ ...status, engine_mtp: "auto" }, config, standing),
    false,
  );
  assert.equal(
    residentRuntimeMatchesConfig({ ...status, engine_parallel_requests: null }, config, standing),
    false,
  );
});

test("saved model settings keep the Strata picks", () => {
  const config = normalizePerModelConfig({ engine: "strata", ...picks });
  const sent = toApiOverride(config);
  assert.equal(sent.engine_mtp, "off");
  assert.equal(sent.engine_parallel_requests, 4);
  const back = fromApiOverride(
    { engine: "strata", engine_mtp: "off", engine_parallel_requests: 4 },
    normalizePerModelConfig({}),
  );
  assert.equal(back.engineMtp, "off");
  assert.equal(back.engineParallelRequests, 4);
});

test("a Strata pick saved at another context reloads, and Auto matches only an Auto load", () => {
  const standing = {
    speculativeType: null,
    gpuMemoryMode: "auto" as const,
    gpuLayers: -1,
    nCpuMoe: 0,
    reconcileGpuIds: (ids: number[] | null) => ids,
    resolveContextLength: (length: number | null) => length ?? 0,
    parallelSlots: null,
    splitRatio: null,
    normalizeSpeculative: (value: string | null | undefined) => value ?? null,
  };
  const matches = (requested: number, saved: number | null, maxSeqLength: number | null = null) =>
    residentRuntimeMatchesConfig(
      { engine: "strata", is_gguf: false, requested_context_length: requested, context_length: requested || 131072 },
      normalizePerModelConfig({ engine: "strata", customContextLength: saved, maxSeqLength }),
      standing,
    );
  assert.equal(matches(32768, 32768), true);
  assert.equal(matches(32768, 65536), false);
  assert.equal(matches(32768, null), false);
  assert.equal(matches(0, null), true);
  assert.equal(matches(0, 131072), false);
  assert.equal(matches(32768, 32768, 4096), true);
});
