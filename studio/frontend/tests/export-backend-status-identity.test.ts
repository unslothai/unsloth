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

type Status = Parameters<
  ReturnType<typeof useExportRuntimeStore.getState>["applyBackendStatus"]
>[0];

const idle = { is_export_active: false } as Status;

function params(overrides: Record<string, unknown> = {}) {
  return {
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
  >[0];
}

function deferred(): {
  promise: Promise<unknown>;
  resolve: (value: unknown) => void;
} {
  let resolve!: (value: unknown) => void;
  const promise = new Promise<unknown>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

const tick = () => new Promise<void>((resolve) => setImmediate(resolve));

type RunRequest = { op_id: string; merged: unknown[]; gguf: unknown };

const runRequests = () =>
  stub.calls
    .filter((entry) => entry.name === "startExportRun")
    .map((entry) => entry.args[0] as RunRequest);

test("an unchanged idle status poll does not notify store listeners", () => {
  useExportRuntimeStore.getState().reset();
  useExportRuntimeStore.getState().applyBackendStatus(idle);
  const hydrated = useExportRuntimeStore.getState();
  assert.equal(hydrated.hasHydrated, true);

  let notified = 0;
  const unsubscribe = useExportRuntimeStore.subscribe(() => {
    notified += 1;
  });
  try {
    useExportRuntimeStore.getState().applyBackendStatus(idle);
    useExportRuntimeStore.getState().applyBackendStatus({ ...idle });
    assert.equal(notified, 0);
    assert.equal(useExportRuntimeStore.getState(), hydrated);

    useExportRuntimeStore
      .getState()
      .applyBackendStatus({ is_export_active: true } as Status);
    assert.equal(notified, 1, "a real change still publishes");
    assert.equal(useExportRuntimeStore.getState().backendActive, true);
  } finally {
    unsubscribe();
    useExportRuntimeStore.getState().reset();
  }
});

test("a run sends its load and every export to the server in one request", async () => {
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  try {
    await store.runExport(
      params({
        exportMethod: "merged",
        mergedSelections: [
          { formatType: "16-bit (FP16)", compressedMethod: null, label: "FP16" },
          { formatType: "4-bit (NF4)", compressedMethod: "nf4", label: "NF4" },
        ],
      }),
    );

    const state = useExportRuntimeStore.getState();
    assert.equal(state.phase, "success");
    assert.equal(state.ownsRun, false);
    assert.deepEqual(
      stub.calls.map((entry) => entry.name),
      ["startExportRun"],
    );
    assert.equal(runRequests()[0].merged.length, 2);
    assert.equal(runRequests()[0].gguf, null);
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});

test("a run the server refuses as cancelled ends as canceled", async () => {
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  stub.responses.set("startExportRun", async () => {
    await store.requestCancel();
    throw new Error("Export cancelled");
  });
  try {
    await store.runExport(params());
    const state = useExportRuntimeStore.getState();
    assert.equal(state.phase, "canceled");
    assert.equal(state.isExporting, false);
    assert.equal(state.ownsRun, false);

    stub.resetStub();
    await store.runExport(params());
    assert.equal(useExportRuntimeStore.getState().phase, "success");
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});

test("a cancel during a run targets that run's id", async () => {
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  const pending = deferred();
  stub.responses.set("startExportRun", () => pending.promise);
  try {
    const run = store.runExport(params());
    while (!runRequests().length) await tick();
    await store.requestCancel();
    pending.resolve(Promise.reject(new Error("Export subprocess crashed during wait")));
    await run;

    const cancel = stub.calls.find((c) => c.name === "cancelExport")!;
    assert.ok(runRequests()[0].op_id);
    assert.equal(cancel.args[0], runRequests()[0].op_id);
    assert.equal(useExportRuntimeStore.getState().phase, "canceled");
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});

test("each run carries its own id", async () => {
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  try {
    await store.runExport(params());
    await store.runExport(params());
    const ids = runRequests().map((request) => request.op_id);
    assert.equal(ids.length, 2);
    assert.ok(ids[0] && ids[1] && ids[0] !== ids[1]);
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});

test("cancelling a run attached from another tab stops whatever runs", async () => {
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  try {
    await store.runExport(params());
    store.applyBackendStatus({ is_export_active: true } as Status);
    assert.equal(useExportRuntimeStore.getState().ownsRun, false);
    stub.resetStub();
    await store.requestCancel();
    const cancel = stub.calls.find((c) => c.name === "cancelExport")!;
    assert.equal(cancel.args[0], null);
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});

test("cancelling a run attached from status targets that run's id", async () => {
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  try {
    store.applyBackendStatus({
      is_export_active: false,
      run: { ...stub.finishedRun({ op_id: "reloaded-run", lora: {} }), phase: "loading" },
    } as Status);
    assert.equal(useExportRuntimeStore.getState().ownsRun, false);
    await store.requestCancel();
    const cancel = stub.calls.find((c) => c.name === "cancelExport")!;
    assert.equal(cancel.args[0], "reloaded-run");
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});

test("timeout recovery waits for the run's own result", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  let request: RunRequest | undefined;
  let statusRequests = 0;
  stub.responses.set("startExportRun", (sent: RunRequest) => {
    request = sent;
    throw new Error("Cloudflare 524");
  });
  stub.responses.set("getExportStatus", () => {
    statusRequests += 1;
    const mine = stub.finishedRun(request, [{ output_path: "my-export" }]);
    if (statusRequests === 1) {
      return {
        is_export_active: false,
        run: { ...mine, id: "another-run", outputs: [{ output_path: "another-export" }] },
      };
    }
    if (statusRequests === 2) {
      return { is_export_active: true, run: { ...mine, phase: "exporting", outputs: [] } };
    }
    return { is_export_active: false, run: mine };
  });

  try {
    const run = store.runExport(params());
    await tick();
    assert.equal(useExportRuntimeStore.getState().reconnecting, true);

    for (let poll = 0; poll < 3; poll += 1) {
      t.mock.timers.tick(1500);
      await tick();
    }
    await run;

    const result = useExportRuntimeStore.getState();
    assert.equal(statusRequests, 3);
    const asked = stub.calls.filter((c) => c.name === "getExportStatus");
    assert.ok(asked.every((c) => c.args[0] === request?.op_id));
    assert.equal(result.phase, "success");
    assert.equal(result.reconnecting, false);
    assert.equal(result.result?.outputPath, "my-export");
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});

test("timeout recovery keeps waiting while another export is ahead of the run", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  const store = useExportRuntimeStore.getState();
  store.reset();
  stub.resetStub();
  let request: RunRequest | undefined;
  let statusRequests = 0;
  stub.responses.set("startExportRun", (sent: RunRequest) => {
    request = sent;
    throw new Error("Cloudflare 524");
  });
  stub.responses.set("getExportStatus", () => {
    statusRequests += 1;
    const mine = stub.finishedRun(request, [{ output_path: "queued-export" }]);
    return statusRequests < 14
      ? {
          is_export_active: statusRequests % 2 === 0,
          run: { ...mine, id: "the-run-ahead", phase: "exporting", outputs: [] },
        }
      : { is_export_active: false, run: mine };
  });

  try {
    const run = store.runExport(params());
    await tick();
    // Well past the 15 s grace a run gets to show up on status.
    for (let poll = 0; poll < 14; poll += 1) {
      t.mock.timers.tick(1500);
      await tick();
    }
    await run;

    const result = useExportRuntimeStore.getState();
    assert.equal(result.phase, "success");
    assert.equal(result.result?.outputPath, "queued-export");
  } finally {
    stub.resetStub();
    useExportRuntimeStore.getState().reset();
  }
});

test("timeout recovery reports the run's failure and its cancel", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const store = useExportRuntimeStore.getState();
  for (const [phase, expected] of [
    ["error", { phase: "error", error: "CUDA out of memory" }],
    ["cancelled", { phase: "canceled", error: null }],
  ] as const) {
    store.reset();
    stub.resetStub();
    let request: RunRequest | undefined;
    stub.responses.set("startExportRun", (sent: RunRequest) => {
      request = sent;
      throw new Error("Cloudflare 524");
    });
    stub.responses.set("getExportStatus", () => ({
      is_export_active: false,
      run: { ...stub.finishedRun(request), phase, error: "CUDA out of memory" },
    }));
    try {
      const run = store.runExport(params());
      await tick();
      t.mock.timers.tick(1500);
      await run;
      const state = useExportRuntimeStore.getState();
      assert.deepEqual({ phase: state.phase, error: state.error }, expected);
    } finally {
      stub.resetStub();
      useExportRuntimeStore.getState().reset();
    }
  }
});
