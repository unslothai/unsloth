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
      assert.equal(cleanups(), 1);
    });
  }
}

async function cleanupsAfterFailure(message: string) {
  stub.resetStub();
  stub.responses.set("exportGGUF", new Error(message));
  await runExport();
  return cleanups();
}

test("an export refused because another window replaced the checkpoint leaves that worker loaded", async () => {
  assert.equal(
    await cleanupsAfterFailure(
      "The loaded checkpoint changed since this export was requested; nothing was exported.",
    ),
    0,
  );
});

test("an export that fails for any other reason still frees its worker", async () => {
  assert.equal(await cleanupsAfterFailure("CUDA out of memory"), 1);
});
