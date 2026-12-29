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
  accumulateEnergy,
  appendSample,
  isPollingGap,
  modelNow,
  monitorModels,
  thinSamples,
  contextFill,
  formatRate,
  modelPhase,
  modelRows,
  niceCeiling,
  partialRateCoverage,
  requestStatus,
  requestTotals,
  throughputAt,
  totalQueue,
} from "../src/features/monitor/live-history.ts";
import { monitorSummary } from "../src/features/monitor/monitor-summary.ts";
import { setTemperatureUnit } from "../src/lib/temperature-unit.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";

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
    cpuTempC: null,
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

test("throughput sums live streams, a finished reply's final decode rate and the prefill no poll saw", () => {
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
    entry({
      id: "seen",
      status: "completed",
      finished_at: 150,
      tok_per_sec: 50,
      prompt_tok_per_sec: 900,
    }),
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
  assert.deepEqual(throughputAt(api, previous), { decode: 140, prefill: 2700 });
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
    live_completion_tokens: 140,
  });
  assert.deepEqual(modelPhase(response([reading, streaming])), {
    kind: "generating",
    streams: 1,
    reporting: 1,
    inFlight: 2,
    rate: 20,
    tokens: 140,
  });
  assert.deepEqual(modelPhase(response([entry({ status: "running" })])), {
    kind: "busy",
  });
});

test("unreported phases need no queue and live rates can be partial", () => {
  const running = Array.from({ length: 8 }, (_, i) =>
    entry({
      id: String(i),
      status: "running",
      running_phase: i < 2 ? "token_generation" : null,
      live_tok_per_sec: i < 2 ? 29 : null,
    }),
  );
  const api = response(running, {
    queue: { capacity: 8, active: 8, queued: 0, free: 0 },
  });
  const [row] = modelRows(api);
  assert.equal(row.running, 8);
  assert.equal(row.unknownPhase, 6);
  assert.deepEqual(modelPhase(api), {
    kind: "generating",
    streams: 2,
    reporting: 2,
    inFlight: 8,
    rate: 58,
    tokens: null,
  });
  const partial = modelPhase(
    response([
      ...running,
      entry({ status: "running", running_phase: "token_generation" }),
    ]),
  );
  assert.equal(partial.kind, "generating");
  if (partial.kind === "generating") {
    assert.equal(partial.reporting, 2);
    assert.equal(partial.inFlight, 9);
  }
});

test("coverage is named only for a partial live rate", () => {
  const stream = (rate: number | null) =>
    entry({
      status: "running",
      running_phase: "token_generation",
      live_tok_per_sec: rate,
    });
  const unknown = entry({ status: "running" });
  const coverage = (entries: ApiMonitorEntry[]) =>
    partialRateCoverage(modelPhase(response(entries)));
  assert.equal(coverage([stream(29), stream(29), unknown]), "2/3");
  assert.equal(coverage([stream(29), stream(29)]), null);
  assert.equal(coverage([stream(null)]), null);
  assert.equal(coverage([unknown]), null);
});

test("unknown phases are independent of aggregate queue depth", () => {
  const unknown = Array.from({ length: 10 }, (_, i) =>
    entry({ id: String(i), status: "running" }),
  );
  for (const queued of [0, 2]) {
    const api = response(unknown.slice(0, 8 + queued), {
      queue: { capacity: 8, active: 8, queued, free: 0 },
    });
    const [row] = modelRows(api);
    assert.equal(row.unknownPhase, 8 + queued);
    assert.equal(row.running, 8 + queued);
    assert.equal(api.queue?.queued, queued);
    assert.deepEqual(modelPhase(api), { kind: "busy" });
  }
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
  const past = contextFill(response([finished]));
  assert.deepEqual(
    past && [
      past.live,
      past.contextLength,
      past.cached,
      past.prompt,
      past.output,
    ],
    [false, 4096, 600, 400, 200],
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
  const streaming = contextFill(
    response([
      finished,
      { ...live, live_completion_tokens: 420, completion_tokens: null },
    ]),
  );
  assert.equal(streaming?.output, 420);
  assert.equal(contextFill(response([entry({ prompt_tokens: null })])), null);
  const quick = entry({ id: "quick", started_at: 200, prompt_tokens: 50 });
  assert.equal(contextFill(response([live, quick]))?.entry.id, "live");
});

test("a kept model's request never borrows the primary model's context size", () => {
  const kept = entry({
    id: "kept",
    model: "other-model",
    started_at: 200,
    status: "running",
    prompt_progress: {
      total: 500,
      processed: 10,
      cached: 0,
      time_ms: 5,
      percent: 2,
    },
  });
  const primary = entry({ id: "primary", started_at: 100, prompt_tokens: 300 });
  assert.equal(contextFill(response([primary, kept]))?.entry.id, "primary");
  const sized = { ...kept, context_length: 32_768 };
  const fill = contextFill(response([primary, sized]));
  assert.deepEqual([fill?.entry.id, fill?.contextLength], ["kept", 32_768]);
});

test("energy keeps a running total and skips long gaps", () => {
  let totals = accumulateEnergy({}, undefined, sample(0, 100));
  totals = accumulateEnergy(totals, sample(0, 100), sample(3600, 100));
  totals = accumulateEnergy(totals, sample(3600, 100), sample(7200, 300));
  assert.ok(Math.abs((totals["0"] ?? 0) - 0.3) < 1e-9);
  let long: Record<string, number> = {};
  for (let second = 1; second <= 1200; second += 1) {
    long = accumulateEnergy(
      long,
      sample((second - 1) * 1000, 100),
      sample(second * 1000, 100),
    );
  }
  assert.ok(Math.abs((long["0"] ?? 0) - 100 / 3) < 1e-6);
  const gap = accumulateEnergy({}, sample(0, 100), sample(3600, 100), 1000);
  assert.deepEqual(gap, {});
  assert.deepEqual(accumulateEnergy({}, sample(0), sample(1000)), {});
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

test("request status names the phase and a reply cut short by max tokens", () => {
  assert.equal(requestStatus(entry({ status: "running" })), "In flight");
  assert.equal(
    requestStatus(
      entry({ status: "running", running_phase: "prompt_processing" }),
    ),
    "Reading",
  );
  assert.equal(
    requestStatus(
      entry({ status: "running", running_phase: "token_generation" }),
    ),
    "Generating",
  );
  assert.equal(requestStatus(entry({ stop_reason: "length" })), "Max tokens");
  assert.equal(requestStatus(entry({ stop_reason: "stop" })), "Done");
  assert.equal(requestStatus(entry({ status: "cancelled" })), "Stopped");
  assert.equal(requestStatus(entry({ status: "error" })), "Error");
});

test("totals weigh rates by tokens and count prompt cache reuse", () => {
  const totals = requestTotals([
    entry({
      id: "a",
      completion_tokens: 100,
      tok_per_sec: 50,
      prompt_tokens: 1000,
      prompt_tok_per_sec: 1000,
    }),
    entry({
      id: "b",
      completion_tokens: 300,
      tok_per_sec: 100,
      prompt_tokens: 1200,
      cached_prompt_tokens: 1000,
      prompt_tok_per_sec: 400,
    }),
    entry({ id: "c", status: "running", completion_tokens: 999 }),
    entry({ id: "d", kind: "lifecycle", event: "load" }),
  ]);
  assert.equal(totals.requests, 3);
  assert.equal(totals.finished, 2);
  assert.equal(totals.outputTokens, 400);
  assert.equal(totals.outputRate, 80);
  assert.equal(totals.promptRate, 800);
  assert.deepEqual([totals.reusedTokens, totals.reusedRequests], [1000, 1]);
});

test("model rows group requests per model, busiest first", () => {
  const rows = modelRows(
    response([
      entry({ id: "1", model: "small", started_at: 1, tok_per_sec: 80 }),
      entry({ id: "2", model: "big", started_at: 2, tok_per_sec: 20 }),
      entry({
        id: "3",
        model: "big",
        started_at: 3,
        status: "running",
        running_phase: "token_generation",
        live_tok_per_sec: 25,
      }),
      entry({ id: "4", model: "big", started_at: 4, status: "running" }),
    ]),
  );
  assert.deepEqual(
    rows.map((row) => [
      row.model,
      row.running,
      row.unknownPhase,
      row.requests,
      row.lastRate,
    ]),
    [
      ["big", 2, 1, 3, 25],
      ["small", 0, 0, 1, 80],
    ],
  );
});

test("the copied summary names the model, the last reply and the hardware", () => {
  installLocalStorageFake();
  setTemperatureUnit("C");
  const text = monitorSummary({
    api: response([
      entry({
        completion_tokens: 500,
        tok_per_sec: 210.4,
        prompt_tok_per_sec: 4398,
        ttft_ms: 66,
      }),
    ]),
    system: {
      status: "ready",
      platform: "macOS-26.1-arm64",
      device_backend: "mlx",
      cpu: { logical_count: 16, usage_percent: 9 },
      memory: { total_gb: 64, available_gb: 27.7 },
    } as never,
    counters: {
      cpu: { name: "Apple M3 Max", temperature_c: 45.2 },
      software: { studio: "2026.12.1", llama_cpp: "b9585", cuda: null },
    } as never,
    gpus: [
      { name: "Apple M3 Max", gpu_utilization_pct: 87, temperature_c: 64 },
    ],
    at: new Date("2026-12-10T10:00:00Z"),
  });
  assert.equal(
    text,
    [
      "Unsloth Monitor, 2026-12-10 10:00:00 UTC",
      "- Model: local-model (8.2k context)",
      "- Last reply: 210.4 tok/s generation, 4398 tok/s prompt reading, 66 ms to first token",
      "- CPU: Apple M3 Max, 16 threads, 9%, 45°C",
      "- Memory: 36.3 GiB / 64.0 GiB",
      "- GPU: Apple M3 Max, 87% load, 64°C",
      "- Platform: macOS-26.1-arm64, mlx",
      "- Versions: Studio 2026.12.1, Unsloth optimized llama.cpp b9585",
    ].join("\n"),
  );
});

test("only an idle wait is a gap: a slow answer or a new refresh rate keeps the line", () => {
  assert.equal(isPollingGap(1_050, 1_000, 1_000), false);
  assert.equal(isPollingGap(5_000, 5_000, 1_000), false);
  assert.equal(isPollingGap(5_000, 1_000, 5_000), false);
  assert.equal(isPollingGap(60_000, 1_000, 1_000), true);
});

test("thinning keeps a gap that falls inside a bucket", () => {
  const samples = [0, 1, 2, 3].map((t) => ({ ...sample(t), ...(t === 2 ? { gap: true } : {}) }));
  assert.deepEqual(
    thinSamples(samples, 2).map((entry) => entry.gap === true),
    [false, true],
  );
});

test("the popup names the model at work and its last rate", () => {
  const done = entry({
    id: "a",
    model: "org/Qwen3-GGUF",
    status: "completed",
    tok_per_sec: 42,
  });
  const idle = response([done], { active_model: "org/Qwen3-GGUF:Q4_K_M" });
  assert.deepEqual(modelNow(idle), {
    name: "Qwen3-GGUF",
    phase: { kind: "ready" },
    lastRate: 42,
    others: [],
  });
  const other = entry({ id: "b", model: "/models/Kept.gguf", status: "running", running_phase: "token_generation", live_tok_per_sec: 9 });
  const busy = modelNow(response([done, other], { active_model: "org/Qwen3-GGUF:Q4_K_M" }));
  assert.equal(busy?.name, "Kept.gguf");
  assert.equal(busy?.phase.kind, "generating");
  assert.equal(modelNow(response([], { active_model: null })), null);
});

const slots = (active: number, capacity: number, queued = 0) => ({
  capacity,
  active,
  queued,
  free: capacity - active,
});

test("every loaded model is listed with its own slots, primary first", () => {
  const api = response([], {
    active_model: "org/A-GGUF:Q4_K_M",
    context_length: 4096,
    queue: slots(1, 4),
    additional_models: [
      { model: "org/B-GGUF:F16", context_length: 262_144, queue: slots(2, 2, 3) },
      { model: "org/C", context_length: 8192, queue: null },
    ],
  });
  const models = monitorModels(api);
  assert.deepEqual(
    models.map((entry) => [entry.model, entry.context_length, entry.queue?.capacity]),
    [
      ["org/A-GGUF:Q4_K_M", 4096, 4],
      ["org/B-GGUF:F16", 262_144, 2],
      ["org/C", 8192, undefined],
    ],
  );
  assert.deepEqual(totalQueue(models), { capacity: 6, active: 3, queued: 3, free: 3 });
  assert.equal(totalQueue([models[2]]), null);
  const summary = monitorSummary({
    api,
    system: null,
    counters: null,
    gpus: [],
    at: new Date("2026-12-28T10:00:00Z"),
  });
  assert.deepEqual(summary.split("\n").slice(1), [
    "- Model: org/A-GGUF:Q4_K_M (4.1k context)",
    "- Model: org/B-GGUF:F16 (262k context)",
    "- Model: org/C (8.2k context)",
  ]);
});

test("unloading the primary leaves the models beside it loaded", () => {
  const api = response([], {
    active_model: null,
    context_length: null,
    additional_models: [{ model: "org/B-GGUF:F16", queue: slots(0, 4) }],
  });
  assert.deepEqual(modelPhase(api), { kind: "ready" });
  assert.deepEqual(
    monitorModels(api).map((entry) => entry.model),
    ["org/B-GGUF:F16"],
  );
  assert.equal(modelNow(api)?.name, "B-GGUF");
});

test("the popup counts the other loaded models, two quants of one repo included", () => {
  const api = response(
    [entry({ id: "a", model: "org/B-GGUF", status: "running" })],
    {
      active_model: "org/A-GGUF:Q4_K_M",
      additional_models: [{ model: "org/B-GGUF:F16" }, { model: "org/B-GGUF:Q8_0" }],
    },
  );
  const now = modelNow(api);
  assert.equal(now?.name, "B-GGUF");
  assert.deepEqual(now?.others, ["org/A-GGUF:Q4_K_M", "org/B-GGUF:Q8_0"]);
});
