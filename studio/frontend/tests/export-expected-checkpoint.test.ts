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

type RunParams = Parameters<
  ReturnType<typeof useExportRuntimeStore.getState>["runExport"]
>[0];

const exportCall = {
  merged: "exportMerged",
  gguf: "exportGGUF",
  lora: "exportLoRA",
} as const;

const runExport = (overrides: Record<string, unknown> = {}) =>
  useExportRuntimeStore.getState().runExport({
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
    ...overrides,
  } as unknown as RunParams);

const cleanups = () =>
  stub.calls.filter((entry) => entry.name === "cleanupExport").length;

for (const exportMethod of Object.keys(exportCall) as (keyof typeof exportCall)[]) {
  for (const [label, overrides] of [
    ["checkpoint", { sourceMode: "checkpoint", checkpointPath: "/outputs/run-a/checkpoint-10" }],
    ["model", { source: "/models/model-b" }],
  ] as const) {
    test(`a ${exportMethod} export from a ${label} is tied to what it loaded`, async () => {
      stub.resetStub();
      await runExport({ exportMethod, ...overrides });
      const load = stub.calls.find((entry) => entry.name === "loadCheckpoint");
      const exp = stub.calls.find((entry) => entry.name === exportCall[exportMethod]);
      assert.ok(load && exp, `no load or ${exportMethod} request was made`);
      const loaded = (load.args[0] as Record<string, unknown>).checkpoint_path;
      assert.equal(loaded, "checkpointPath" in overrides ? overrides.checkpointPath : overrides.source);
      assert.equal((exp.args[0] as Record<string, unknown>).expected_checkpoint, loaded);
    });
  }
}

async function runRefused(held: string) {
  stub.resetStub();
  stub.responses.set("exportGGUF", new Error("The loaded checkpoint changed"));
  stub.responses.set("getExportStatus", { current_checkpoint: held, last_op_seq: 0 });
  await runExport();
  return cleanups();
}

test("a refused export leaves the checkpoint another window loaded in place", async () => {
  assert.equal(await runRefused("/models/model-b"), 0);
});

test("a failed export still frees its own checkpoint", async () => {
  assert.equal(await runRefused("/models/model-a"), 1);
});

test("a cleanup status reply that lands after a newer run started does not free its worker", async () => {
  stub.resetStub();
  const held = { current_checkpoint: "/models/model-a", last_op_seq: 0 };
  let releaseStatus!: (value: unknown) => void;
  let statusCalls = 0;
  stub.responses.set("getExportStatus", () => {
    statusCalls += 1;
    if (statusCalls !== 3) return held;
    return new Promise((resolve) => {
      releaseStatus = resolve;
    });
  });
  const settle = async (done: () => boolean) => {
    while (!done()) await new Promise((resolve) => setImmediate(resolve));
  };
  const exports = () => stub.calls.filter((entry) => entry.name === "exportGGUF").length;

  const first = runExport();
  await settle(() => statusCalls === 3);
  let releaseExport!: (value: unknown) => void;
  stub.responses.set(
    "exportGGUF",
    () =>
      new Promise((resolve) => {
        releaseExport = resolve;
      }),
  );
  const second = runExport();
  await settle(() => exports() === 2);
  releaseStatus(held);
  await first;
  assert.equal(cleanups(), 0);

  releaseExport({ success: true, message: "ok", details: null });
  await second;
  assert.equal(cleanups(), 1);
});
