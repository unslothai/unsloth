// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  parseRuntimeOptions,
  parseRuntimeDeviceInventory,
  selectedRuntimePinForInventory,
  runtimeSwitchNeedsGpuReset,
  runtimeChoicesForSelection,
  catalogRowCanInstall,
  runtimeJobCanApprove,
} from "../src/features/settings/api/llama-runtime-payload.ts";

const alternate = "00000000-0000-4000-8000-000000000001";
const unavailable = "00000000-0000-4000-8000-000000000002";
const stock = {
  id: "default",
  label: "Default",
  kind: "default",
  availability: "default",
};

test("runtime options never expose owner folder or executable", () => {
  const value = parseRuntimeOptions({
    registry_unavailable: false,
    options: [
      stock,
      {
        id: alternate,
        label: "Bonsai",
        kind: "local",
        availability: "registered",
        path: "secret-folder",
        relative_executable: "native.exe",
        approval_generation: 1,
        build: 123,
      },
    ],
  });
  assert.equal(value.options[1]?.id, alternate);
  assert.equal(JSON.stringify(value).includes("secret-folder"), false);
  assert.equal(JSON.stringify(value).includes("native.exe"), false);
});
test("an unavailable saved profile remains selected instead of becoming Default", () => {
  const value = parseRuntimeOptions({
    options: [stock],
    registry_unavailable: false,
  });
  const choices = runtimeChoicesForSelection(
    value.options,
    unavailable,
    "Unavailable runtime",
  );
  assert.equal(
    choices.find((row) => row.id === unavailable)?.availability,
    "blocked",
  );
  assert.equal(choices[0]?.id, "default");
});
test("invalid and duplicate runtime options fail closed", () => {
  assert.throws(() =>
    parseRuntimeOptions({
      options: [stock, { ...stock, id: "C:/native.exe" }],
      registry_unavailable: false,
    }),
  );
  assert.throws(() =>
    parseRuntimeOptions({
      options: [stock, stock],
      registry_unavailable: false,
    }),
  );
  assert.throws(() =>
    parseRuntimeOptions({ options: [], registry_unavailable: false }),
  );
});
test("informational, blocked, incomplete and already-running catalog rows cannot install", () => {
  const row = {
    distribution_id: "test",
    name: "test",
    publisher: "test",
    homepage: "https://example.com",
    license: "MIT",
    format_notes: [],
    status: "eligible",
    reason: "test",
    release_key: "r1",
    download_bytes: 100,
    expanded_bytes: 200,
    affected_job_ids: [],
  };
  assert.equal(catalogRowCanInstall(row), true);
  for (const status of ["informational", "unavailable", "blocked", "unknown"]) {
    assert.equal(catalogRowCanInstall({ ...row, status }), false);
  }
  assert.equal(catalogRowCanInstall({ ...row, release_key: undefined }), false);
  assert.equal(
    catalogRowCanInstall({ ...row, affected_job_ids: ["job"] }),
    false,
  );
});
test("activation requires the second exact review and session reference", () => {
  const job = {
    job_id: alternate,
    phase: "awaiting_approval",
    sequence: 3,
    cancel_requested: false,
    label: "test",
    action: "add",
    approval_reference: "reference",
    review: {
      canonical_root: "path",
      relative_executable: "llama-server.exe",
      bundle_digest: "a".repeat(64),
    },
  };
  assert.equal(runtimeJobCanApprove(job), true);
  assert.equal(runtimeJobCanApprove({ ...job, phase: "downloading" }), false);
  assert.equal(
    runtimeJobCanApprove({ ...job, approval_reference: undefined }),
    false,
  );
  assert.equal(runtimeJobCanApprove({ ...job, cancel_requested: true }), false);
  assert.equal(runtimeJobCanApprove({ ...job, review: undefined }), false);
});

test("selected inventory accepts only exact revision and bounded selected ordinals", () => {
  const revision = "a".repeat(64);
  const valid = { llama_runtime_id: alternate, llama_runtime_revision: revision, index_kind: "vulkan", ordinals: [0, 2], availability: "verified", path: "private" };
  assert.deepEqual(parseRuntimeDeviceInventory(valid, alternate, revision),
    {id: alternate, revision, indexKind: "vulkan", ordinals: [0, 2], availability: "verified"});
  for (const change of [
    {llama_runtime_id: unavailable}, {llama_runtime_revision: "b".repeat(64)},
    {ordinals: [0, 0]}, {ordinals: [-1]}, {ordinals: [65536]}, {ordinals: ["0"]},
    {index_kind: "physical"}, {availability: "mapping_unverified"},
  ]) assert.throws(() => parseRuntimeDeviceInventory({...valid, ...change}, alternate, revision));
  assert.deepEqual(parseRuntimeDeviceInventory({...valid, availability: "mapping_unverified", index_kind: null, ordinals: []}, alternate, revision),
    {id: alternate, revision, indexKind: null, ordinals: [], availability: "mapping_unverified"});
});

test("a saved pin is only displayed as verified in its own enumerated namespace", () => {
  const inv = { id: alternate, revision: "a".repeat(64), indexKind: "vulkan", ordinals: [0, 2], availability: "verified" } as const;
  const inventory = {...inv, ordinals: [...inv.ordinals]};
  assert.deepEqual(selectedRuntimePinForInventory(inventory, [2, 0], "vulkan"), [2, 0]);
  for (const kind of ["physical", "cuda_device", null, undefined]) {
    assert.equal(selectedRuntimePinForInventory(inventory, [0], kind), null);
  }
  assert.equal(selectedRuntimePinForInventory(inventory, [3], "vulkan"), null);
  assert.equal(selectedRuntimePinForInventory(inventory, [0, 0], "vulkan"), null);
  assert.equal(selectedRuntimePinForInventory(null, [0], "vulkan"), null);
});

test("GPU pins and tensor splits are never silently carried across runtimes", () => {
  for (const [from, to] of [[undefined, alternate], [alternate, unavailable], [alternate, "default"]]) {
    assert.equal(runtimeSwitchNeedsGpuReset(from, to!, [0], null), true);
    assert.equal(runtimeSwitchNeedsGpuReset(from, to!, null, [1, 2]), true);
    assert.equal(runtimeSwitchNeedsGpuReset(from, to!, null, null), false);
  }
  assert.equal(runtimeSwitchNeedsGpuReset(undefined, "default", [0], [1]), false);
  assert.equal(runtimeSwitchNeedsGpuReset(alternate, alternate, [0], [1]), false);
});


test("an unavailable server sentinel is a blocked choice alongside selectable Default", () => {
  const options = [{id:"default",label:"Default",kind:"default",availability:"default"}] as const;
  const choices = runtimeChoicesForSelection([...options], "unavailable", "Unavailable runtime");
  assert.equal(choices.find(row=>row.id==="unavailable")?.availability,"blocked");
  assert.equal(choices.find(row=>row.id==="default")?.availability,"default");
  assert.throws(()=>runtimeChoicesForSelection([...options],"C:/untrusted.exe","Unavailable"),/Invalid saved/);
});

test("successful accepted job polling clears only its own transient error", async () => {
  const { readFileSync } = await import("node:fs");
  const source = readFileSync(new URL("../src/features/settings/components/llama-runtime-catalog-section.tsx", import.meta.url), "utf8");
  const poll = source.slice(source.indexOf("async function poll()"), source.indexOf("void poll();", source.indexOf("async function poll()")));
  assert.match(poll, /generation !== operation.current[\s\S]*?return;[\s\S]*?setPollError\(null\);[\s\S]*?setJobs\(/);
  assert.match(poll, /catch \(reason\)[\s\S]*?epoch === getAuthSessionEpoch\(\)[\s\S]*?generation === operation.current[\s\S]*?setPollError\(/);
  assert.doesNotMatch(poll, /\bsetError\(/);
  assert.match(source, /\{error \?\? pollError\}/);
});
