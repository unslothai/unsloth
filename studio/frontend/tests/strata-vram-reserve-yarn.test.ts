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
const { residentRuntimeMatchesConfig } = await import(
  "../src/features/chat/lib/resident-config-match.ts"
);

const picks = { engineVramReserveMib: 2048, engineYarnFactor: 2 };

test("Strata keeps its VRAM reserve and YaRN picks, other engines drop them", () => {
  const strata = normalizePerModelConfig({ engine: "strata", ...picks });
  assert.equal(strata.engineVramReserveMib, 2048);
  assert.equal(strata.engineYarnFactor, 2);
  assert.equal(isDefaultConfig(strata), false);
  // 0 is a real reserve, not "unset".
  assert.equal(
    normalizePerModelConfig({ engine: "strata", engineVramReserveMib: 0 }).engineVramReserveMib,
    0,
  );
  for (const engine of ["auto", "vllm", "sglang", "tabbyapi"]) {
    const other = normalizePerModelConfig({ engine, ...picks });
    assert.equal(other.engineVramReserveMib, null);
    assert.equal(other.engineYarnFactor, null);
  }
  for (const mib of [-1, 131073, 1.5, "2048"]) {
    assert.equal(
      normalizePerModelConfig({ engine: "strata", engineVramReserveMib: mib as never })
        .engineVramReserveMib,
      null,
    );
  }
  for (const factor of [1, 0.5, 9, Number.NaN, "2"]) {
    assert.equal(
      normalizePerModelConfig({ engine: "strata", engineYarnFactor: factor as never })
        .engineYarnFactor,
      null,
    );
  }
});

test("a changed reserve or YaRN pick is a different saved config", () => {
  const base = normalizePerModelConfig({ engine: "strata" });
  const signature = configSignature(base);
  assert.notEqual(configSignature({ ...base, engineVramReserveMib: 1024 }), signature);
  assert.notEqual(configSignature({ ...base, engineYarnFactor: 4 }), signature);
});

test("a Strata load sends the reserve and YaRN, every other engine sends nothing", () => {
  const params = { engineVramReserveMib: 1536, engineYarnFactor: 4 };
  const strata = { ...engineLaunchFieldsFromParams(params), ...nonStackEngineFields("strata") };
  assert.equal(strata.engine_vram_reserve_mib, 1536);
  assert.equal(strata.engine_yarn_factor, 4);
  for (const engine of ["auto", "vllm", "tabbyapi"]) {
    const fields = { ...engineLaunchFieldsFromParams(params), ...nonStackEngineFields(engine) };
    assert.equal(fields.engine_vram_reserve_mib, null);
    assert.equal(fields.engine_yarn_factor, null);
  }
  const echoed = engineLaunchFieldsFrom({ engine_vram_reserve_mib: 0, engine_yarn_factor: 2 });
  assert.equal(echoed.engine_vram_reserve_mib, 0);
  assert.equal(echoed.engine_yarn_factor, 2);
});

test("a changed reserve or YaRN pick reloads the resident Strata model", () => {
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
    engine_yarn_factor: 2,
  };
  assert.equal(residentRuntimeMatchesConfig(status, config, standing), true);
  assert.equal(
    residentRuntimeMatchesConfig({ ...status, engine_vram_reserve_mib: null }, config, standing),
    false,
  );
  assert.equal(
    residentRuntimeMatchesConfig({ ...status, engine_yarn_factor: 4 }, config, standing),
    false,
  );
});

test("saved model settings keep the reserve and YaRN picks", () => {
  const config = normalizePerModelConfig({ engine: "strata", ...picks });
  const sent = toApiOverride(config);
  assert.equal(sent.engine_vram_reserve_mib, 2048);
  assert.equal(sent.engine_yarn_factor, 2);
  const back = fromApiOverride(
    { engine: "strata", engine_vram_reserve_mib: 2048, engine_yarn_factor: 2 },
    normalizePerModelConfig({}),
  );
  assert.equal(back.engineVramReserveMib, 2048);
  assert.equal(back.engineYarnFactor, 2);
});

test("a saved reserve or YaRN pick is stamped v19 so an older client cannot erase it", () => {
  const stamp = (patch: object) =>
    toStoredPerModelConfig(normalizePerModelConfig({ engine: "strata", ...patch })).version;
  assert.equal(stamp({ engineVramReserveMib: 2048 }), 19);
  assert.equal(stamp({ engineVramReserveMib: 0 }), 19);
  assert.equal(stamp({ engineYarnFactor: 2 }), 19);
  // Strata picks older clients already keep stay readable by them.
  assert.ok(stamp({ engineMtp: "off", engineParallelRequests: 4 }) < 19);
  assert.equal(toStoredPerModelConfig(normalizePerModelConfig({ kvCacheDtype: "f16" })).version, 18);
});
