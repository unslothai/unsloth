// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  isTrainingStatusRequestCurrent,
  trainingStatusRequestKey,
} from "../src/features/training/lib/training-status-request.ts";
import { createScopedSingleFlightRequest } from "../src/lib/single-flight-request.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("status request identity changes across every runtime lease boundary", () => {
  const initial = trainingStatusRequestKey({
    jobId: "job-a",
    resetGeneration: 3,
    startRequestId: null,
  });

  assert.notEqual(
    trainingStatusRequestKey({
      jobId: "job-b",
      resetGeneration: 3,
      startRequestId: null,
    }),
    initial,
  );
  assert.notEqual(
    trainingStatusRequestKey({
      jobId: "job-a",
      resetGeneration: 4,
      startRequestId: null,
    }),
    initial,
  );
  assert.notEqual(
    trainingStatusRequestKey({
      jobId: "job-a",
      resetGeneration: 3,
      startRequestId: "start-a",
    }),
    initial,
  );
  assert.equal(
    isTrainingStatusRequestCurrent(initial, {
      jobId: "job-a",
      resetGeneration: 3,
      startRequestId: null,
    }),
    true,
  );
  assert.equal(
    isTrainingStatusRequestCurrent(initial, {
      jobId: "job-a",
      resetGeneration: 3,
      startRequestId: "start-a",
    }),
    false,
  );
});

test("a poll asks only for the steps after the ones held, and only for the job they belong to", async () => {
  const urls: string[] = [];
  const { getTrainingMetrics, getTrainingStatus } = loadWithStubs<
    typeof import("../src/features/training/api/train-api.ts")
  >(new URL("../src/features/training/api/train-api.ts", import.meta.url), {
    "@/features/auth": {
      authFetch: async (url: string) => {
        urls.push(url);
        return Response.json({});
      },
    },
    "@/features/hub/lib/hub-token-header": {},
    "@/lib/format-fastapi-error": {},
    "@/features/settings/low-disk-check": {},
    "@/lib/open-stream-response": {},
    "@/lib/single-flight-request": { createScopedSingleFlightRequest },
    "../lib/training-sse-stream": {},
  });
  const held = { jobId: "job a", historyPolledTo: 7 };
  await getTrainingStatus("1");
  await getTrainingStatus("2", { held: { ...held, historyPolledTo: null } });
  await getTrainingStatus("3", { held: { ...held, jobId: null } });
  await getTrainingStatus("4", { held });
  await getTrainingMetrics("job a", "5");
  await getTrainingMetrics("job b", "6", { held });
  await getTrainingMetrics("job a", "7", { held });
  assert.deepEqual(urls, [
    "/api/train/status",
    "/api/train/status",
    "/api/train/status",
    "/api/train/status?history_job_id=job%20a&history_from=7",
    "/api/train/metrics?expected_job_id=job%20a",
    "/api/train/metrics?expected_job_id=job%20b",
    "/api/train/metrics?expected_job_id=job%20a&history_from=7",
  ]);
});
