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

const exportCall = {
  merged: "exportMerged",
  gguf: "exportGGUF",
  lora: "exportLoRA",
} as const;

async function run(overrides: Record<string, unknown>) {
  stub.resetStub();
  await useExportRuntimeStore.getState().runExport({
    sourceMode: "model",
    checkpointPath: null,
    source: "unsloth/Qwen3-0.6B",
    modelSource: "hf",
    trustRemoteCode: false,
    exportMethod: "gguf",
    isAdapter: false,
    quantLevels: ["q4_k_m"],
    saveDirectory: "out",
    destination: "local",
    privateRepo: false,
    summary: {},
    ...overrides,
  } as unknown as Parameters<
    ReturnType<typeof useExportRuntimeStore.getState>["runExport"]
  >[0]);
  const load = stub.calls.find((entry) => entry.name === "loadCheckpoint");
  const method = (overrides.exportMethod ?? "gguf") as keyof typeof exportCall;
  const exp = stub.calls.find((entry) => entry.name === exportCall[method]);
  assert.ok(load && exp, `no load or ${method} request was made`);
  return {
    loaded: (load.args[0] as Record<string, unknown>).checkpoint_path,
    expected: (exp.args[0] as Record<string, unknown>).expected_checkpoint,
  };
}

for (const exportMethod of Object.keys(exportCall)) {
  test(`a ${exportMethod} export from a checkpoint is tied to the checkpoint it loaded`, async () => {
    const { loaded, expected } = await run({
      exportMethod,
      sourceMode: "checkpoint",
      checkpointPath: "/studio/outputs/run-a/checkpoint-10",
      source: "checkpoint-10",
    });
    assert.equal(loaded, "/studio/outputs/run-a/checkpoint-10");
    assert.equal(expected, loaded);
  });

  test(`a ${exportMethod} export from a model is tied to the model it loaded`, async () => {
    const { loaded, expected } = await run({
      exportMethod,
      source: "/models/model-b",
    });
    assert.equal(loaded, "/models/model-b");
    assert.equal(expected, loaded);
  });
}

async function runRefused(held: string) {
  stub.resetStub();
  stub.responses.set("exportGGUF", new Error("The loaded checkpoint changed"));
  stub.responses.set("getExportStatus", {
    current_checkpoint: held,
    last_op_seq: 0,
  });
  await useExportRuntimeStore.getState().runExport({
    sourceMode: "model",
    checkpointPath: null,
    source: "/models/model-a",
    modelSource: "local",
    trustRemoteCode: false,
    exportMethod: "gguf",
    isAdapter: false,
    quantLevels: ["f16"],
    saveDirectory: "out",
    destination: "local",
    privateRepo: false,
    summary: {},
  } as unknown as Parameters<
    ReturnType<typeof useExportRuntimeStore.getState>["runExport"]
  >[0]);
  return stub.calls.some((entry) => entry.name === "cleanupExport");
}

test("a refused export leaves the checkpoint another window loaded in place", async () => {
  assert.equal(await runRefused("/models/model-b"), false);
});

test("a failed export still frees its own checkpoint", async () => {
  assert.equal(await runRefused("/models/model-a"), true);
});

test("a cleanup status reply that lands after a newer run started does not free its worker", async () => {
  stub.resetStub();
  const params = {
    sourceMode: "model",
    checkpointPath: null,
    source: "/models/model-a",
    modelSource: "local",
    trustRemoteCode: false,
    exportMethod: "gguf",
    isAdapter: false,
    quantLevels: ["f16"],
    saveDirectory: "out",
    destination: "local",
    privateRepo: false,
    summary: {},
  } as unknown as Parameters<
    ReturnType<typeof useExportRuntimeStore.getState>["runExport"]
  >[0];
  const held = { current_checkpoint: "/models/model-a", last_op_seq: 0 };
  let releaseStatus!: (value: unknown) => void;
  let statusCalls = 0;
  stub.responses.set("getExportStatus", () => {
    statusCalls += 1;
    if (statusCalls !== 3) {
      return held;
    }
    return new Promise((resolve) => {
      releaseStatus = resolve;
    });
  });
  const settle = async (done: () => boolean) => {
    while (!done()) {
      await new Promise((resolve) => setImmediate(resolve));
    }
  };
  const exports = () =>
    stub.calls.filter((entry) => entry.name === "exportGGUF").length;

  const first = useExportRuntimeStore.getState().runExport(params);
  await settle(() => statusCalls === 3);
  let releaseExport!: (value: unknown) => void;
  stub.responses.set(
    "exportGGUF",
    () =>
      new Promise((resolve) => {
        releaseExport = resolve;
      }),
  );
  const second = useExportRuntimeStore.getState().runExport(params);
  await settle(() => exports() === 2);
  releaseStatus(held);
  await first;
  assert.equal(
    stub.calls.some((entry) => entry.name === "cleanupExport"),
    false,
  );

  releaseExport({ success: true, message: "ok", details: null });
  await second;
  assert.equal(
    stub.calls.filter((entry) => entry.name === "cleanupExport").length,
    1,
  );
});
