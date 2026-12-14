// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

register("./helpers/export-store-resolver.mjs", import.meta.url);

const stub = await import("./helpers/export-api-stub.mjs");
const { selectExportProgressPercent, useExportRuntimeStore } = await import(
  "../src/features/export/stores/export-runtime-store.ts"
);

type Status = Parameters<
  ReturnType<typeof useExportRuntimeStore.getState>["applyBackendStatus"]
>[0];

const summary = {
  baseModelName: "unsloth/SmolLM2-135M-Instruct",
  checkpointLabel: "run-a",
  methodLabel: "Merged Model",
  method: "merged",
  quantLevels: [],
  mergedFormats: ["16-bit", "fp8"],
  destination: "local",
  isAdapter: true,
  outputLabels: ["16-bit", "FP8"],
  npuQ4nx: false,
};

const run = (overrides: Record<string, unknown> = {}) => ({
  id: "run-1",
  phase: "loading",
  steps_done: 0,
  steps_total: 2,
  outputs: [],
  error: null,
  summary,
  ...overrides,
});

const status = (active: boolean, overrides?: Record<string, unknown>) =>
  ({
    is_export_active: active,
    last_op_kind: "load_checkpoint",
    last_op_status: "success",
    run: run(overrides),
  }) as unknown as Status;

function reloadedPage() {
  stub.resetStub();
  const store = useExportRuntimeStore.getState();
  store.reset();
  return {
    poll: (next: Status) => store.applyBackendStatus(next),
    state: () => useExportRuntimeStore.getState(),
  };
}

test("a page reloaded while the checkpoint loads follows the run to its result", () => {
  const page = reloadedPage();

  page.poll(status(true));
  assert.equal(page.state().isExporting, true);
  assert.equal(page.state().phase, "loading");
  assert.equal(page.state().ownsRun, false);
  assert.deepEqual(page.state().summary, summary);
  assert.equal(selectExportProgressPercent(page.state()), 8);

  // The load ended and the first export has not begun: the run is not over.
  page.poll(status(false));
  assert.equal(page.state().isExporting, true);
  assert.equal(page.state().phase, "loading");

  page.poll(status(true, { phase: "exporting", steps_done: 1 }));
  assert.equal(page.state().phase, "exporting");
  assert.equal(page.state().quantIndex, 1);
  assert.equal(page.state().quantTotal, 2);

  page.poll(
    status(false, {
      phase: "success",
      steps_done: 2,
      outputs: [{ output_path: "run-a/merged" }, { output_path: "run-a/merged-fp8" }],
    }),
  );
  assert.equal(page.state().isExporting, false);
  assert.equal(page.state().phase, "success");
  assert.deepEqual(page.state().result?.outputPaths, [
    { label: "16-bit", path: "run-a/merged" },
    { label: "FP8", path: "run-a/merged-fp8" },
  ]);
  assert.equal(page.state().result?.destination, "local");
  assert.equal(selectExportProgressPercent(page.state()), 100);
  assert.deepEqual(stub.calls, [], "following a run sends nothing");
});

test("a reloaded page shows a GGUF run's quant count and its NPU folder", () => {
  const page = reloadedPage();
  const gguf = {
    steps_total: 1,
    summary: {
      ...summary,
      method: "gguf",
      quantLevels: ["q4_k_m", "q8_0"],
      outputLabels: ["GGUF"],
      npuQ4nx: true,
    },
  };

  page.poll(status(true, { ...gguf, phase: "exporting" }));
  assert.equal(page.state().quantTotal, 2);
  assert.equal(page.state().quantIndex, 0);

  page.poll(
    status(false, {
      ...gguf,
      phase: "success",
      steps_done: 1,
      outputs: [{ output_path: "run-a/gguf" }],
    }),
  );
  assert.equal(page.state().quantIndex, 2);
  assert.deepEqual(page.state().result?.outputPaths, [
    { label: "GGUF", path: "run-a/gguf" },
    { label: "AMD NPU (Q4NX)", path: "run-a/gguf/npu-q4nx" },
  ]);
});

test("a reloaded page shows why the run failed, or that it was cancelled", () => {
  const page = reloadedPage();
  page.poll(status(true));
  page.poll(status(false, { phase: "error", error: "Permission denied: /proc/out" }));
  assert.equal(page.state().phase, "error");
  assert.equal(page.state().error, "Permission denied: /proc/out");
  assert.equal(page.state().isExporting, false);

  const other = reloadedPage();
  other.poll(status(true, { phase: "exporting" }));
  other.poll(status(false, { phase: "cancelled", error: "Export cancelled" }));
  assert.equal(other.state().phase, "canceled");
  assert.equal(other.state().isExporting, false);
});

test("a followed run that failed while the next run starts shows its own failure", () => {
  const page = reloadedPage();
  page.poll(status(true));
  // The next run already holds the worker; this page still gets its own run's record.
  page.poll({
    is_export_active: true,
    last_op_kind: "cleanup",
    last_op_status: "success",
    run: run({ phase: "error", error: "Out of disk" }),
  } as unknown as Status);
  assert.equal(page.state().phase, "error");
  assert.equal(page.state().error, "Out of disk");
  assert.equal(page.state().isExporting, false);
});

test("a page opened after a run ended stays on the plain export form", () => {
  const page = reloadedPage();
  page.poll(status(false, { phase: "success", outputs: [{ output_path: "run-a/merged" }] }));
  assert.equal(page.state().phase, "idle");
  assert.equal(page.state().isExporting, false);
  assert.equal(page.state().result, null);
});

test("a run started by another client without a summary is still followed", () => {
  const page = reloadedPage();
  page.poll(status(true, { summary: null, steps_total: 1 }));
  assert.equal(page.state().phase, "loading");
  assert.equal(page.state().summary, null);
  page.poll(
    status(false, {
      summary: null,
      steps_total: 1,
      phase: "success",
      outputs: [{ output_path: "out" }],
    }),
  );
  assert.deepEqual(page.state().result?.outputPaths, [{ label: "", path: "out" }]);
});

test("status moves this page's own run from loading to exporting", async () => {
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  let finish!: (value: unknown) => void;
  let request: { op_id: string } | undefined;
  stub.responses.set("startExportRun", (sent: { op_id: string }) => {
    request = sent;
    return new Promise((resolve) => {
      finish = resolve;
    });
  });
  try {
    const pending = store.runExport({
      sourceMode: "checkpoint",
      checkpointPath: "/outputs/run-a",
      source: "run-a",
      modelSource: "local",
      trustRemoteCode: false,
      exportMethod: "merged",
      isAdapter: true,
      quantLevels: [],
      mergedSelections: [
        { formatType: "16-bit (FP16)", compressedMethod: null, label: "16-bit" },
        { formatType: "16-bit (FP16)", compressedMethod: "fp8", label: "FP8" },
      ],
      saveDirectory: "out",
      destination: "local",
      privateRepo: false,
      summary,
    } as unknown as Parameters<typeof store.runExport>[0]);
    const mine = { id: request?.op_id, steps_total: 2 };
    assert.equal(useExportRuntimeStore.getState().phase, "loading");

    store.applyBackendStatus(status(false, { phase: "exporting" }));
    assert.equal(useExportRuntimeStore.getState().phase, "loading");

    store.applyBackendStatus(status(true, { ...mine, phase: "exporting", steps_done: 1 }));
    const state = useExportRuntimeStore.getState();
    assert.equal(state.phase, "exporting");
    assert.equal(state.quantIndex, 1);
    assert.equal(state.ownsRun, true);

    // The run's end comes from its own request, not from a status poll.
    store.applyBackendStatus(status(false, { ...mine, phase: "error", error: "late" }));
    assert.equal(useExportRuntimeStore.getState().phase, "exporting");

    finish({
      ...stub.finishedRun(request, [{ output_path: "a" }, { output_path: "b" }]),
      steps_done: 2,
      steps_total: 2,
    });
    await pending;
    assert.equal(useExportRuntimeStore.getState().phase, "success");
    assert.equal(useExportRuntimeStore.getState().quantIndex, 2);
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});
