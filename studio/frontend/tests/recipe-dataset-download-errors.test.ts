// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as RecipeApi from "../src/features/recipe-studio/api/index.ts";
import type * as DownloadModule from "../src/features/recipe-studio/components/executions/download-execution-dataset.ts";
import type { RecipeExecutionRecord } from "../src/features/recipe-studio/execution-types.ts";
import { hasCompleteLocalDataset } from "../src/features/recipe-studio/executions/execution-helpers.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const preview: RecipeExecutionRecord = {
  id: "preview",
  recipeId: "recipe",
  kind: "preview",
  jobId: "preview-job",
  run_name: null,
  status: "completed",
  createdAt: 0,
  finishedAt: 1,
  recipeSignature: "",
  rows: 2,
  stage: null,
  current_column: null,
  completed_columns: [],
  progress: null,
  column_progress: null,
  batch: null,
  source_progress: null,
  model_usage: null,
  lastEventId: null,
  artifact_path: null,
  log_lines: [],
  dataset: [{ label: "cached" }],
  datasetTotal: 2,
  datasetPage: 1,
  datasetPageSize: 20,
  analysis: null,
  processor_artifacts: null,
  error: null,
};

function loadDownload(response: Response, streamFailure?: Error) {
  const downloads: string[] = [];
  const api = loadWithStubs<typeof RecipeApi>(
    new URL("../src/features/recipe-studio/api/index.ts", import.meta.url),
    {
      "@/features/auth": { authFetch: async () => response },
      "@/lib/api-base": { apiUrl: (path: string) => path },
      "@/lib/format-fastapi-error": {},
      "@/lib/open-stream-response": {},
      "@/lib/sse-framing": {},
    },
  );
  const { downloadExecutionDataset } = loadWithStubs<typeof DownloadModule>(
    new URL(
      "../src/features/recipe-studio/components/executions/download-execution-dataset.ts",
      import.meta.url,
    ),
    {
      "@/lib/api-base": { isTauri: true },
      "@/lib/native-files": {
        downloadFile: async (body: string) => { downloads.push(body); },
        downloadUrlStreaming: async () => {
          if (streamFailure) throw streamFailure;
        },
        isDownloadCancelled: () => false,
      },
      "../../api": api,
      "../../executions/execution-helpers": { hasCompleteLocalDataset },
    },
  );
  return { downloadExecutionDataset, downloads };
}

test("an expired preview can still save the cached rows", async () => {
  const { downloadExecutionDataset, downloads } = loadDownload(
    new Response("Preview no longer available", { status: 404 }),
  );
  assert.equal(await downloadExecutionDataset(preview), "partial");
  assert.deepEqual(downloads, ['{"label":"cached"}\n']);
});

test("a temporary lookup failure leaves the error visible instead of saving cached rows", async () => {
  const { downloadExecutionDataset, downloads } = loadDownload(
    new Response("Export service unavailable", { status: 503 }),
  );
  await assert.rejects(downloadExecutionDataset(preview), /Export service unavailable/);
  assert.deepEqual(downloads, []);
});

test("a native save failure does not silently substitute cached rows", async () => {
  const error = new Error("Cannot write to the selected drive");
  const { downloadExecutionDataset, downloads } = loadDownload(
    Response.json({ path: "/jobs/preview-job/download", filename: "preview.jsonl" }),
    error,
  );
  await assert.rejects(downloadExecutionDataset(preview), (cause) => cause === error);
  assert.deepEqual(downloads, []);
});
