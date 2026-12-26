// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { installLocalStorageFake, registerStoreStubResolver } from "./helpers/kit.ts";

registerStoreStubResolver();
installLocalStorageFake();

const { normalizePerModelConfig, isDefaultConfig, toStoredPerModelConfig } = await import(
  "../src/features/model-picker/model-config/per-model-config.ts"
);
const { loadedConfigSignature: configSignature } = await import(
  "../src/features/model-picker/model-config/config-signature.ts"
);
const { fromApiOverride, toApiOverride } = await import(
  "../src/features/model-picker/api/model-overrides.ts"
);
const { engineLaunchFieldsFrom, engineLaunchFieldsFromParams, nonStackEngineFields } =
  await import("../src/features/chat/lib/engine-launch-fields.ts");
const { strataExtendedContext } = await import("../src/lib/managed-engine.ts");
const { residentRuntimeMatchesConfig } = await import(
  "../src/features/chat/lib/resident-config-match.ts"
);

const picks = { engineVramReserveMib: 2048 };

test("Strata keeps its VRAM reserve, other engines drop it", () => {
  const strata = normalizePerModelConfig({ engine: "strata", ...picks });
  assert.equal(strata.engineVramReserveMib, 2048);
  assert.equal(isDefaultConfig(strata), false);
  // 0 is a real reserve, not "unset".
  assert.equal(
    normalizePerModelConfig({ engine: "strata", engineVramReserveMib: 0 }).engineVramReserveMib,
    0,
  );
  for (const engine of ["auto", "vllm", "sglang", "tabbyapi"]) {
    const other = normalizePerModelConfig({ engine, ...picks });
    assert.equal(other.engineVramReserveMib, null);
  }
  for (const mib of [-1, 131073, 1.5, "2048"]) {
    assert.equal(
      normalizePerModelConfig({ engine: "strata", engineVramReserveMib: mib as never })
        .engineVramReserveMib,
      null,
    );
  }
});

test("a changed reserve is a different saved config", () => {
  const base = normalizePerModelConfig({ engine: "strata" });
  const signature = configSignature(base);
  assert.notEqual(configSignature({ ...base, engineVramReserveMib: 1024 }), signature);
});

test("a Strata load sends the reserve, every other engine sends nothing", () => {
  const params = { engineVramReserveMib: 1536 };
  const strata = { ...engineLaunchFieldsFromParams(params), ...nonStackEngineFields("strata") };
  assert.equal(strata.engine_vram_reserve_mib, 1536);
  for (const engine of ["auto", "vllm", "tabbyapi"]) {
    const fields = { ...engineLaunchFieldsFromParams(params), ...nonStackEngineFields(engine) };
    assert.equal(fields.engine_vram_reserve_mib, null);
  }
  const echoed = engineLaunchFieldsFrom({ engine_vram_reserve_mib: 0 });
  assert.equal(echoed.engine_vram_reserve_mib, 0);
});

test("a changed reserve reloads the resident Strata model", () => {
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
    engine_vram_reserve_mib: 2048,
  };
  assert.equal(residentRuntimeMatchesConfig(status, config, standing), true);
  assert.equal(
    residentRuntimeMatchesConfig({ ...status, engine_vram_reserve_mib: null }, config, standing),
    false,
  );
});

test("saved model settings keep the reserve", () => {
  const config = normalizePerModelConfig({ engine: "strata", ...picks });
  const sent = toApiOverride(config);
  assert.equal(sent.engine_vram_reserve_mib, 2048);
  const back = fromApiOverride(
    { engine: "strata", engine_vram_reserve_mib: 2048 },
    normalizePerModelConfig({}),
  );
  assert.equal(back.engineVramReserveMib, 2048);
});

test("a saved reserve is stamped v19 so an older client cannot erase it", () => {
  const stamp = (patch: object) =>
    toStoredPerModelConfig(normalizePerModelConfig({ engine: "strata", ...patch })).version;
  assert.equal(stamp({ engineVramReserveMib: 2048 }), 19);
  assert.equal(stamp({ engineVramReserveMib: 0 }), 19);
  // Strata picks older clients already keep stay readable by them.
  assert.ok(stamp({ engineMtp: "off", engineParallelRequests: 4 }) < 19);
  assert.equal(toStoredPerModelConfig(normalizePerModelConfig({ kvCacheDtype: "f16" })).version, 18);
});

test("only Strata extends the context, and only for Flash-Next", () => {
  const flash = "unsloth/Qwen3.8-Flash-Next-GGUF";
  assert.equal(strataExtendedContext("strata", flash, 262144), 524288);
  assert.equal(strataExtendedContext("auto", flash, 262144), null);
  assert.equal(strataExtendedContext("strata", flash, null), null);
  assert.equal(strataExtendedContext("strata", "unsloth/Qwen4-35B-A3B-GGUF", 1048576), null);
  assert.equal(strataExtendedContext("strata", "unsloth/Qwen3.6-35B-A3B-GGUF", 262144), null);
});
