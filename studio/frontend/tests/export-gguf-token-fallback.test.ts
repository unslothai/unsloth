// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./helpers/export-store-resolver.mjs", import.meta.url);

const stub = await import("./helpers/export-api-stub.mjs");
const { useExportRuntimeStore } = await import(
  "../src/features/export/stores/export-runtime-store.ts"
);

function params(overrides: Record<string, unknown>) {
  return {
    sourceMode: "model",
    checkpointPath: null,
    source: "unsloth/Qwen3-0.6B",
    modelSource: "hf",
    trustRemoteCode: false,
    exportMethod: "gguf",
    isAdapter: false,
    quantLevels: ["iq2_xxs"],
    saveDirectory: "out",
    destination: "local",
    privateRepo: false,
    summary: {},
    ...overrides,
  } as unknown as Parameters<
    ReturnType<typeof useExportRuntimeStore.getState>["runExport"]
  >[0];
}

type Body = Record<string, unknown>;

async function runRequest(overrides: Record<string, unknown>) {
  stub.resetStub();
  await useExportRuntimeStore.getState().runExport(params(overrides));
  const call = stub.calls.find((entry) => entry.name === "startExportRun");
  assert.ok(call, "no export run was started");
  return call.args[0] as { load: Body; gguf: Body | null; lora: Body | null };
}

async function ggufRequest(overrides: Record<string, unknown>) {
  const { gguf } = await runRequest(overrides);
  assert.ok(gguf, "the run carries no GGUF export");
  return gguf;
}

test("a local imatrix export falls back to the load token", async () => {
  const body = await ggufRequest({
    useImatrix: true,
    loadToken: "hf_load",
    token: undefined,
    destination: "local",
  });

  assert.equal(body.hf_token, "hf_load");
  assert.equal(body.imatrix, true);
  assert.equal(body.push_to_hub, false);
});

test("a hub push prefers its own upload token over the load token", async () => {
  const body = await ggufRequest({
    useImatrix: true,
    loadToken: "hf_load",
    token: "hf_upload",
    destination: "hub",
    repoId: "org/model",
  });

  assert.equal(body.hf_token, "hf_upload");
  assert.equal(body.repo_id, "org/model");
  assert.equal(body.push_to_hub, true);
});

test("no token anywhere sends null rather than undefined", async () => {
  const body = await ggufRequest({ useImatrix: true, loadToken: null, token: undefined });

  // undefined would be dropped by JSON.stringify and the field would go missing.
  assert.equal(body.hf_token, null);
  assert.ok("hf_token" in body);
});

test("the fallback matches the LoRA request, which already had it", async () => {
  const gguf = await ggufRequest({ useImatrix: true, loadToken: "hf_load", token: undefined });

  const { lora } = await runRequest({
    exportMethod: "lora",
    loadToken: "hf_load",
    token: undefined,
  });
  assert.ok(lora, "the run carries no LoRA export");

  assert.equal(gguf.hf_token, lora.hf_token);
});

test("the load phase keeps using the load token on its own", async () => {
  const { load } = await runRequest({
    useImatrix: true,
    loadToken: "hf_load",
    token: "hf_upload",
    destination: "hub",
    repoId: "org/model",
  });
  assert.equal(load.hf_token, "hf_load");
});

test("a local model forwards its trimmed custom imatrix path", async () => {
  const body = await ggufRequest({
    modelSource: "local",
    source: "/models/merged-model",
    useImatrix: true,
    imatrixPath: "  /models/calibration data/imatrix.gguf  ",
    quantLevels: ["iq2_xxs", "q4_k_m"],
  });

  assert.equal(body.imatrix_path, "/models/calibration data/imatrix.gguf");
  assert.deepEqual(body.quantization_method, ["iq2_xxs", "q4_k_m"]);
});

test("a checkpoint hub export preserves a Windows imatrix path", async () => {
  const path = String.raw`C:\models\校准 data\imatrix.dat`;
  const body = await ggufRequest({
    sourceMode: "checkpoint",
    checkpointPath: "/checkpoints/run/checkpoint-10",
    useImatrix: true,
    imatrixPath: path,
    destination: "hub",
    repoId: "org/model",
  });

  assert.equal(body.imatrix_path, path);
  assert.equal(body.push_to_hub, true);
});

test("an empty custom path keeps automatic imatrix download", async () => {
  for (const imatrixPath of [undefined, "", "   "]) {
    const body = await ggufRequest({ useImatrix: true, imatrixPath });
    assert.equal(body.imatrix, true);
    assert.equal(body.imatrix_path, null);
  }
});

test("disabling imatrix excludes a previously entered path", async () => {
  const body = await ggufRequest({
    useImatrix: false,
    imatrixPath: "/models/imatrix.gguf",
  });

  assert.equal(body.imatrix, false);
  assert.equal(body.imatrix_path, null);
});

test("a checkpoint load forwards the remote-code approval", async () => {
  const { load: body } = await runRequest({
    sourceMode: "checkpoint",
    checkpointPath: "/studio/outputs/k2-horizon/checkpoint-60",
    source: "checkpoint-60",
    trustRemoteCode: true,
    approvedRemoteCodeFingerprint: "fp123",
  });
  assert.equal(body.checkpoint_path, "/studio/outputs/k2-horizon/checkpoint-60");
  assert.equal(body.trust_remote_code, true);
  assert.equal(body.approved_remote_code_fingerprint, "fp123");
});
