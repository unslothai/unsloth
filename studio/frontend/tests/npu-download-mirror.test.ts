// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { installLocalStorageFake, readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
installLocalStorageFake();
Object.assign(globalThis.window, { addEventListener: () => {}, setTimeout: () => 1, clearTimeout: () => {} });

const { mirrorNpuDownload } = await import("../src/features/npu/npu-download-mirror.ts");
const { getState, setState } = await import("../src/features/hub/download-manager/download-manager-state.ts");
const { cancelExternalJob } = await import("../src/features/hub/download-manager/external-jobs.ts");

const MODEL = { id: "qwen3-8b-FLM", hf_repo: "FastFlowLM/Qwen3-8B-NPU2", size_gb: 5.6 } as never;
const row = (id = "qwen3-8b-FLM") => getState().jobs[`npu:${id}`];

test("a pull shows its repo name, size and progress, and can be cancelled from the panel", async () => {
  let cancelled = 0;
  let refuse = true;
  const mirror = mirrorNpuDownload("qwen3-8b-FLM", MODEL, async () => {
    cancelled += 1;
    if (refuse) throw new Error("Failed to fetch");
  });
  mirror.progress(25);
  assert.deepEqual(
    [row().repoId, row().variant, row().expectedBytes, row().downloadedBytes, row().fraction],
    ["Qwen3-8B-NPU2", "NPU", 5.6e9, 1.4e9, 0.25],
  );
  await cancelExternalJob("npu:qwen3-8b-FLM");
  assert.equal(row().state, "running", "a refused cancel must leave the row cancellable");
  refuse = false;
  await cancelExternalJob("npu:qwen3-8b-FLM");
  assert.deepEqual([cancelled, row().state], [2, "cancelling"]);
  mirror.finish("cancelled");
  assert.equal(row().state, "cancelled");
});

test("a pull found after a reload takes its size from Studio's downloader, not one file's", () => {
  const mirror = mirrorNpuDownload("gemma3-4b-FLM", undefined, async () => {});
  mirror.progress(40);
  assert.equal(row("gemma3-4b-FLM").repoId, "gemma3-4b-FLM");
  assert.equal(row("gemma3-4b-FLM").expectedBytes, 0);
  assert.match(row("gemma3-4b-FLM").activity ?? "", /40%/);
  mirror.sized({ event: "progress", bytes_total: 10, total_files: 3 });
  mirror.progress(41);
  assert.equal(row("gemma3-4b-FLM").expectedBytes, 0);
  mirror.sized({ event: "progress", bytes_total: 4e9 });
  assert.equal(row("gemma3-4b-FLM").fraction, 0.41);
  mirror.progress(50);
  assert.deepEqual([row("gemma3-4b-FLM").expectedBytes, row("gemma3-4b-FLM").downloadedBytes], [4e9, 2e9]);
  mirror.finish("error", "disk full");
  assert.deepEqual([row("gemma3-4b-FLM").state, row("gemma3-4b-FLM").error], ["error", "disk full"]);
});

test("a row cleared by signing out comes back with its progress, and a live one is left alone", async () => {
  let cancelled = 0;
  const mirror = mirrorNpuDownload("qwen3-8b-FLM", MODEL, async () => {
    cancelled += 1;
  });
  mirror.progress(50);
  setState({ jobs: {} });
  mirror.show();
  assert.deepEqual([row().state, row().fraction, row().repoId], ["running", 0.5, "Qwen3-8B-NPU2"]);
  await mirror.cancel();
  mirror.show();
  assert.deepEqual([cancelled, row().state], [1, "cancelling"]);
  mirror.finish("cancelled");
});

test("the panel looks for running NPU pulls when it opens and when the owner signs in", () => {
  assert.match(
    readSrc("features/hub/download-manager/download-manager-panel.tsx"),
    /const isOwner = useIsAccountOwner\(\);\s*useEffect\(\(\) => \{\s*if \(enabled && isOwner\) void followRunningNpuDownloads\(\);\s*\}, \[enabled, isOwner\]\);/,
  );
});
