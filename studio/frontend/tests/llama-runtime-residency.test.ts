// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import {
  loadedRuntimeIdentityFields,
  runtimeSelectionMatches,
  namedRuntimeRestoreFields,
} from "../src/features/chat/lib/llama-runtime-identity.ts";
const a = "00000000-0000-4000-8000-000000000001";
const b = "00000000-0000-4000-8000-000000000002";
const rev = "b".repeat(64);
const named = {
  llama_runtime_id: a,
  llama_runtime_revision: rev,
  llama_runtime_stale: false,
};
test("only actual response identity is stored, missing legacy identity clears rather than guessing", () => {
  assert.deepEqual(loadedRuntimeIdentityFields(named), {
    loadedLlamaRuntimeId: a,
    loadedLlamaRuntimeRevision: rev,
    loadedLlamaRuntimeStale: false,
  });
  assert.deepEqual(loadedRuntimeIdentityFields({}), {
    loadedLlamaRuntimeId: null,
    loadedLlamaRuntimeRevision: null,
    loadedLlamaRuntimeStale: null,
  });
  assert.equal(
    loadedRuntimeIdentityFields({ llama_runtime_id: a })
      .loadedLlamaRuntimeStale,
    true,
  );
  assert.equal(
    loadedRuntimeIdentityFields({ llama_runtime_id: "C:/private.exe" })
      .loadedLlamaRuntimeId,
    null,
  );
});
test("a named runtime is reusable only with the exact verified revision", () => {
  assert.equal(runtimeSelectionMatches(named, a, rev), true);
  assert.equal(runtimeSelectionMatches(named, a, "c".repeat(64)), false);
  assert.equal(runtimeSelectionMatches(named, a, undefined), false);
  assert.equal(runtimeSelectionMatches(named, b, rev), false);
  assert.equal(
    runtimeSelectionMatches({ ...named, llama_runtime_stale: true }, a, rev),
    false,
  );
  assert.equal(
    runtimeSelectionMatches({ ...named, llama_runtime_stale: null }, a, rev),
    false,
  );
  assert.equal(runtimeSelectionMatches(named, undefined, undefined), false);
  assert.equal(runtimeSelectionMatches(named, "default", undefined), false);
  assert.equal(runtimeSelectionMatches({}, a, rev), false);
  assert.equal(runtimeSelectionMatches({}, undefined, undefined), true);
  assert.equal(
    runtimeSelectionMatches(
      { llama_runtime_id: "default" },
      "default",
      undefined,
    ),
    true,
  );
});
test("rollback retains the actual named runtime and fails closed when its proof is missing", () => {
  assert.deepEqual(
    namedRuntimeRestoreFields(loadedRuntimeIdentityFields(named)),
    { llama_runtime_id: a, expected_llama_runtime_revision: rev },
  );
  assert.throws(() =>
    namedRuntimeRestoreFields(
      loadedRuntimeIdentityFields({ ...named, llama_runtime_stale: true }),
    ),
  );
  assert.throws(() =>
    namedRuntimeRestoreFields(
      loadedRuntimeIdentityFields({ llama_runtime_id: a }),
    ),
  );
  assert.deepEqual(
    namedRuntimeRestoreFields(loadedRuntimeIdentityFields({})),
    {},
  );
});

test("successful load responses cannot claim a different or unproved named runtime", async () => {
  const { assertLoadedRuntimeSelection } = await import(
    "../src/features/chat/lib/llama-runtime-identity.ts"
  );
  assert.doesNotThrow(() =>
    assertLoadedRuntimeSelection(
      { llama_runtime_id: a, expected_llama_runtime_revision: rev },
      named,
    ),
  );
  assert.throws(() =>
    assertLoadedRuntimeSelection(
      { llama_runtime_id: a, expected_llama_runtime_revision: rev },
      { ...named, llama_runtime_revision: "c".repeat(64) },
    ),
  );
  assert.throws(() =>
    assertLoadedRuntimeSelection({ llama_runtime_id: a }, {}),
  );
  assert.throws(() =>
    assertLoadedRuntimeSelection({ llama_runtime_id: "default" }, named),
  );
  assert.doesNotThrow(() => assertLoadedRuntimeSelection({}, named));
  assert.throws(() =>
    assertLoadedRuntimeSelection({}, { ...named, llama_runtime_stale: true }),
  );
  assert.doesNotThrow(() => assertLoadedRuntimeSelection({}, {}));
});

test("named GPU placement hydration accepts only the launch namespace and preserves unknown pins", async () => {
  const { namedRuntimeGpuSelection } = await import("../src/features/chat/lib/llama-runtime-identity.ts");
  assert.deepEqual(namedRuntimeGpuSelection({...named,requested_gpu_index_kind:"vulkan"},[3]),{ids:[3],indexKind:"vulkan"});
  assert.deepEqual(namedRuntimeGpuSelection(named,[3]),{ids:[3],indexKind:null});
  assert.deepEqual(namedRuntimeGpuSelection({...named,requested_gpu_index_kind:"bogus"},[3]),{ids:[3],indexKind:null});
  assert.equal(namedRuntimeGpuSelection({llama_runtime_id:"default"},[0]),undefined);
});
test("rollback carries the captured named GPU namespace and refuses an unknown pin",()=>{
  const identity=loadedRuntimeIdentityFields(named);
  assert.deepEqual(namedRuntimeRestoreFields({...identity,loadedGpuIds:[3],loadedGpuIndexKind:"vulkan"}),{llama_runtime_id:a,expected_llama_runtime_revision:rev,expected_gpu_index_kind:"vulkan"});
  assert.throws(()=>namedRuntimeRestoreFields({...identity,loadedGpuIds:[3],loadedGpuIndexKind:null}));
  assert.deepEqual(namedRuntimeRestoreFields({...identity,loadedGpuIds:null,loadedGpuIndexKind:null}),{llama_runtime_id:a,expected_llama_runtime_revision:rev});
});
