// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Detail = { config: object; metrics: object; run: object };
type HistoryApi = {
  getTrainingRun: (id: string, signal?: AbortSignal, options?: { metrics?: boolean }) => Promise<Detail>;
  listNewestTrainingRuns: (wanted: number) => Promise<{ runs: { id: string }[]; total: number }>;
};

function historyApi(answer: (url: URL) => object) {
  const urls: string[] = [];
  const api = loadWithStubs<HistoryApi>(
    new URL("../src/features/training/api/history-api.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (path: string) => {
          urls.push(path);
          const url = new URL(path, "http://studio");
          if (Number(url.searchParams.get("limit")) > 200) return new Response("{}", { status: 422 });
          return Response.json(answer(url));
        },
      },
      "@/lib/format-fastapi-error": { readFastApiError: async () => "refused" },
    },
  );
  return { api, urls };
}

test("a run is asked for with its history unless the caller only needs its config", async () => {
  const { api, urls } = historyApi(() => ({}));
  await api.getTrainingRun("a/b");
  await api.getTrainingRun("a/b", undefined, { metrics: false });
  assert.deepEqual(urls, [
    "/api/train/runs/a%2Fb",
    "/api/train/runs/a%2Fb?include_metrics=false",
  ]);
  for (const caller of [
    "studio/live-training-view.tsx",
    "training/hooks/use-duplicate-training-run.ts",
    "training/lib/resume-training-run.ts",
  ]) {
    const source = readSrc(`features/${caller}`);
    assert.match(source, /getTrainingRun\([^)]*\{ metrics: false \}\)/, caller);
  }
});
