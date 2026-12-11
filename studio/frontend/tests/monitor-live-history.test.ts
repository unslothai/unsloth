// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type {
  ApiMonitorEntry,
  ApiMonitorResponse,
} from "../src/features/chat/types/api.ts";
import {
  type MonitorSample,
  appendSample,
  contextFill,
  energyWh,
  formatRate,
  modelPhase,
  niceCeiling,
  throughputAt,
} from "../src/features/monitor/live-history.ts";

function entry(overrides: Partial<ApiMonitorEntry> = {}): ApiMonitorEntry {
  return {
    id: "apireq_1",
    endpoint: "/v1/chat/completions",
    method: "POST",
    model: "local-model",
    via_api_key: false,
    prompt_preview: "",
    reply_preview: "",
    prompt_truncated: false,
    reply_truncated: false,
    status: "completed",
    started_at: 100,
    updated_at: 110,
    ...overrides,
  };
}

function response(
  entries: ApiMonitorEntry[],
  overrides: Partial<ApiMonitorResponse> = {},
): ApiMonitorResponse {
  return {
    status: "ready",
    server_time: 200,
    active_model: "local-model",
    context_length: 8192,
    active_requests: 0,
    entries,
    ...overrides,
  };
}

function sample(t: number, powerW: number | null = null): MonitorSample {
  return {
    t,
    cpu: 10,
    ramUsedGb: 4,
    gpus:
      powerW === null
        ? []
        : [{ key: "0", load: 50, vramUsedGb: 2, temperatureC: 60, powerW }],
    decode: null,
    prefill: null,
    diskRead: null,
    diskWrite: null,
    netRecv: null,
    netSent: null,
  };
}

test("history keeps the widest window, and a clock stepping back drops what it overlaps", () => {
  let history: MonitorSample[] = [];
  for (const t of [0, 1000, 500, 2000]) {
    history = appendSample(history, sample(t));
  }
  assert.deepEqual(
    history.map((entry) => entry.t),
    [0, 500, 2000],
  );
  const later = appendSample(history, sample(2000 + 16 * 60_000));
  assert.deepEqual(
    later.map((entry) => entry.t),
    [2000 + 16 * 60_000],
  );
});

test("throughput sums live streams and adds only the phases a finished reply was never seen in", () => {
  const previous = response(
    [
      entry({
        id: "seen",
        status: "running",
        running_phase: "token_generation",
        live_tok_per_sec: 50,
      }),
      entry({ id: "queued", status: "running" }),
    ],
    { server_time: 120 },
  );
  const api = response([
    entry({
      id: "a",
      status: "running",
      running_phase: "token_generation",
      live_tok_per_sec: 30,
    }),
    entry({
      id: "b",
      status: "running",
      running_phase: "token_generation",
      live_tok_per_sec: 12,
    }),
    entry({
      id: "c",
      status: "running",
      running_phase: "prompt_processing",
      prompt_progress: {
        total: 4000,
        processed: 3000,
        cached: 1000,
        time_ms: 1000,
        percent: 75,
      },
    }),
    // Already on the chart while it streamed: its final rate must not stack on the next reply.
    entry({
      id: "seen",
      status: "completed",
      finished_at: 150,
      tok_per_sec: 50,
      prompt_tok_per_sec: 900,
    }),
    // Started and finished between polls.
    entry({
      id: "missed",
      status: "completed",
      finished_at: 150,
      tok_per_sec: 40,
      prompt_tok_per_sec: 600,
    }),
    entry({
      id: "queued",
      status: "completed",
      finished_at: 150,
      tok_per_sec: 8,
      prompt_tok_per_sec: 100,
    }),
    entry({ id: "old", status: "completed", finished_at: 90, tok_per_sec: 99 }),
    entry({ id: "failed", status: "error", finished_at: 150, tok_per_sec: 99 }),
    entry({ id: "load", kind: "lifecycle", event: "load", status: "running" }),
  ]);
  assert.deepEqual(throughputAt(api, previous), { decode: 90, prefill: 2700 });
  // Without a previous poll nothing counts as just finished.
  assert.deepEqual(throughputAt(api, null), { decode: 42, prefill: 2000 });
  assert.deepEqual(throughputAt(null, null), { decode: null, prefill: null });
});

test("phase prefers generation, then prompt reading, then a model load", () => {
  assert.equal(modelPhase(null).kind, "offline");
  assert.equal(
    modelPhase(response([], { active_model: null })).kind,
    "offline",
  );
  assert.equal(modelPhase(response([])).kind, "ready");
  const loading = entry({
    kind: "lifecycle",
    event: "load",
    status: "running",
    progress: 40,
  });
  assert.deepEqual(modelPhase(response([loading])), {
    kind: "loading",
    label: "local-model",
    progress: 40,
  });
  const reading = entry({
    id: "r",
    status: "running",
    running_phase: "prompt_processing",
    prompt_progress: {
      total: 100,
      processed: 25,
      cached: 0,
      time_ms: 10,
      percent: 25,
    },
  });
  assert.deepEqual(modelPhase(response([loading, reading])), {
    kind: "prefill",
    percent: 25,
    processed: 25,
    total: 100,
  });
  const streaming = entry({
    id: "s",
    status: "running",
    running_phase: "token_generation",
    live_tok_per_sec: 20,
  });
  assert.deepEqual(modelPhase(response([reading, streaming])), {
    kind: "generating",
    streams: 1,
    rate: 20,
  });
  assert.deepEqual(modelPhase(response([entry({ status: "running" })])), {
    kind: "queued",
    count: 1,
  });
});

test("context fill reads the live request first, then the latest finished one", () => {
  const finished = entry({
    id: "old",
    started_at: 100,
    prompt_tokens: 1000,
    cached_prompt_tokens: 600,
    completion_tokens: 200,
    context_length: 4096,
  });
  assert.deepEqual(
    (({ entry: _entry, ...rest }) => rest)(contextFill(response([finished]))!),
    { live: false, contextLength: 4096, cached: 600, prompt: 400, output: 200 },
  );
  const live = entry({
    id: "live",
    started_at: 150,
    status: "running",
    prompt_progress: {
      total: 3000,
      processed: 100,
      cached: 50,
      time_ms: 5,
      percent: 3,
    },
  });
  const fill = contextFill(response([finished, live]));
  assert.equal(fill?.entry.id, "live");
  assert.equal(fill?.contextLength, 8192);
  assert.deepEqual([fill?.cached, fill?.prompt, fill?.output], [50, 2950, 0]);
  assert.equal(contextFill(response([entry({ prompt_tokens: null })])), null);
});

test("energy integrates power and skips long gaps", () => {
  const samples = [sample(0, 100), sample(3600, 100), sample(7200, 300)];
  // 100 W for 3.6 s is 0.1 Wh; a 200 W average for the next 3.6 s is 0.2 Wh.
  assert.ok(Math.abs((energyWh(samples, "0") ?? 0) - 0.3) < 1e-9);
  assert.equal(energyWh(samples, "0", 1000), null);
  assert.equal(energyWh([sample(0), sample(1000)], "0"), null);
});

test("chart ceilings and rates read cleanly", () => {
  assert.equal(niceCeiling(0, 10), 10);
  assert.equal(niceCeiling(43), 50);
  assert.equal(niceCeiling(120), 200);
  assert.equal(niceCeiling(2400), 2500);
  assert.equal(formatRate(null), "–");
  assert.equal(formatRate(512), "512 B/s");
  assert.equal(formatRate(1_500_000), "1.5 MB/s");
  assert.equal(formatRate(250_000_000), "250 MB/s");
});
