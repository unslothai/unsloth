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

type RunRequest = {
  load: { checkpoint_path: string };
  merged: unknown[];
  gguf: unknown;
  lora: unknown;
};

for (const exportMethod of ["merged", "gguf", "lora"] as const) {
  for (const [label, overrides] of [
    ["checkpoint", { sourceMode: "checkpoint", checkpointPath: "/outputs/run-a/checkpoint-10" }],
    ["model", { source: "/models/model-b" }],
  ] as const) {
    test(`a ${exportMethod} export from a ${label} is one run with what it loads`, async () => {
      stub.resetStub();
      await runExport({ exportMethod, ...overrides });
      assert.deepEqual(
        stub.calls.map((entry) => entry.name),
        ["startExportRun"],
        "the load, the export and the cleanup are the server's to sequence",
      );
      const request = stub.calls[0].args[0] as RunRequest;
      assert.equal(
        request.load.checkpoint_path,
        "checkpointPath" in overrides ? overrides.checkpointPath : overrides.source,
      );
      assert.deepEqual(
        {
          merged: request.merged.length,
          gguf: Boolean(request.gguf),
          lora: Boolean(request.lora),
        },
        {
          merged: exportMethod === "merged" ? 1 : 0,
          gguf: exportMethod === "gguf",
          lora: exportMethod === "lora",
        },
      );
    });
  }
}
