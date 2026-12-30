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
  samplesInWindow,
  windowCpuWh,
  windowEnergy,
  sampleGpu,
  appendSample,
  chartModelNames,
  contextFill,
  formatRate,
  completedInWindow,
  lastReply,
  isPollingGap,
  modelLabel,
  modelDisplay,
  modelNow,
  modelPhase,
  modelRate,
  modelRows,
  monitorModels,
  totalQueue,
  niceCeiling,
  partialRateCoverage,
  popupNames,
  popupRate,
  recentRequests,
  requestStatus,
  requestTotals,
  scopeMonitor,
  thinSamples,
  throughputAt,
} from "../src/features/monitor/live-history.ts";
import { monitorSummary } from "../src/features/monitor/monitor-summary.ts";
import { endNow, fillGaps } from "../src/features/monitor/recorded-history.ts";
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

test("CPU power integrates independently of GPU readings and skips gaps", () => {
  const a = { ...sample(0, 300), cpuPowerW: 50 };
  const b = { ...sample(3600, 300), cpuPowerW: 150 };
  assert.equal(windowCpuWh([a,b]), 0.1);
  assert.equal(windowCpuWh([b]), null);
  assert.equal(windowCpuWh([a, { ...b, t: 16000 }]), null);
  assert.equal(windowCpuWh([b,a]), null);
  for (const value of [null, undefined, NaN, -1]) {
    assert.equal(windowCpuWh([a, { ...b, cpuPowerW: value }]), null);
  }
  assert.equal(windowCpuWh([sample(0, 300), sample(3600, 300)]), null);
});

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

test("switching ranges on pause keeps both charts at the frozen live reading", () => {
  const live = sample(60_000.5, 80);
  const history = [0, 10_000, 30_000, 60_000.5, 60_000.75, 90_000].map((t) => ({
    ...sample(t, 125), recorded: true as const,
  }));
  const short = samplesInWindow(fillGaps([live], history), live.t, 60_000);
  assert.deepEqual(short.map((s) => s.t), [10_000, 30_000, live.t]);
  assert.equal(short.at(-1)?.gpus[0].powerW, 80);
  const long = samplesInWindow(history, live.t, 86_400_000);
  assert.equal(long.at(-1), history[3], "keep the reading exactly at the cutoff");
  assert.equal(endNow(long, live, 60_000).at(-1)?.t, live.t);
  assert.deepEqual(samplesInWindow(history.slice(4), live.t, 60_000), []);
  assert.equal(samplesInWindow(history, 90_000, 60_000).at(-1), history[5]);
});

test("legacy running estimates never add completed replies or prefill rates", () => {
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
  const totals = (decode: number, prefill: number) => ({
    decode,
    prefill,
    byModel: new Map([["local-model", { decode, prefill }]]),
  });
  assert.deepEqual(throughputAt(api, previous), totals(42, 2000));
  assert.deepEqual(throughputAt(api, null), totals(42, 2000));
  assert.deepEqual(throughputAt(null, null), { decode: null, prefill: null });
});

test("an idle primary cannot take credit for two other servers' rates or slots", () => {
  const running = (model: string, rate: number) =>
    entry({
      id: model,
      model,
      status: "running",
      running_phase: "token_generation",
      live_tok_per_sec: rate,
      prompt_tokens: 80,
    });
  const api = response([running("Gemma", 100), running("Ministral", 40)], {
    active_model: "Qwen",
    queue: { capacity: 4, active: 0, queued: 0, free: 4 },
    additional_models: [
      {
        model: "Gemma",
        context_length: 65536,
        queue: { capacity: 2, active: 1, queued: 0, free: 1 },
      },
      { model: "Ministral", context_length: 32768 },
    ],
    status: "generating",
    active_requests: 2,
  });
  const point = { ...sample(100), ...throughputAt(api, null) };
  assert.deepEqual(chartModelNames(api, [point]), [
    "Gemma",
    "Ministral",
    "Qwen",
  ]);
  assert.deepEqual(
    [null, "Qwen", "Gemma", "Ministral"].map((id) =>
      modelRate(point, id, "decode"),
    ),
    [140, 0, 100, 40],
  );
  assert.equal(scopeMonitor(api, null), api);
  const gemma = scopeMonitor(api, "Gemma");
  assert.equal(gemma?.queue?.capacity, 2);
  assert.equal(gemma?.active_requests, 1);
  assert.equal(contextFill(gemma)?.contextLength, 65536);
  assert.deepEqual(modelPhase(gemma), {
    kind: "generating",
    streams: 1,
    reporting: 1,
    inFlight: 1,
    rate: 100,
    tokens: null,
  });
  assert.equal(modelPhase(scopeMonitor(api, "Qwen")).kind, "ready");
  assert.equal(scopeMonitor(api, "Ministral")?.queue, undefined);
});

test("a non-primary reply stays identifiable without inventing a historical rate", () => {
  const api = response([
    entry({
      model: "other",
      finished_at: 150,
      tok_per_sec: 85,
      prompt_tok_per_sec: 240,
    }),
    entry({ model: "ignored", kind: "lifecycle", event: "load" }),
  ]);
  const point = {
    ...sample(1),
    ...throughputAt(api, response([], { server_time: 125 })),
  };
  assert.deepEqual(chartModelNames(api, []), ["local-model", "other"]);
  assert.deepEqual(
    chartModelNames(response([]), [
      { ...point, byModel: new Map([["other", { decode: 85, prefill: 240 }]]) },
    ]),
    ["local-model", "other"],
  );
  assert.equal(modelRate(point, "other", "decode"), 0);
  assert.equal(modelRate(point, "other", "prefill"), 0);
  assert.equal(
    modelRate({ ...sample(2), ...throughputAt(api, api) }, "other", "decode"),
    0,
  );
  assert.equal(modelRate(sample(3), "other", "decode"), null);
  assert.equal(scopeMonitor(api, "other")?.context_length, undefined);
  const text = monitorSummary({
    api,
    showModels: true,
    system: null,
    gpus: [],
    counters: null,
    at: new Date(0),
  });
  assert.match(text, /All models/);
  assert.match(text, /Last reply \(other\): 85.0 tok\/s/);
});

test("bare and quantized Qwen requests share one row, filter and chart line", () => {
  const bare = "unsloth/Qwen4-35B-A3B-GGUF";
  const qwen = `${bare}:UD-Q8_K_XL`;
  const gemma = "unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_XL";
  const queue = { active: 1, capacity: 4, free: 3, queued: 0 };
  const api = response(
    [
      entry({
        id: "bare",
        model: bare,
        completion_tokens: 30,
        tok_per_sec: 163,
      }),
      ...Array.from({ length: 10 }, (_, i) =>
        entry({
          id: String(i),
          model: qwen,
          completion_tokens: 10,
          tok_per_sec: 127,
        }),
      ),
      entry({
        id: "live",
        model: qwen,
        status: "running",
        running_phase: "token_generation",
        live_tok_per_sec: 126,
      }),
      entry({ id: "other", model: gemma, completion_tokens: 5 }),
    ],
    {
      active_model: qwen,
      context_length: 1_048_576,
      queue,
      additional_models: [
        { model: gemma, queue: { ...queue, active: 0, free: 4 } },
      ],
    },
  );
  const rows = modelRows(api);
  assert.deepEqual(
    rows.map((row) => row.model),
    [qwen, gemma],
  );
  assert.equal(rows[0].requests, 12);
  assert.equal(rows[0].running, 1);
  assert.equal(rows[0].totals.outputTokens, 130);
  assert.equal(rows[0].lastRate, 126);
  assert.equal(rows[0].contextLength, 1_048_576);
  assert.equal(rows[0].queue, queue);
  assert.deepEqual(totalQueue(monitorModels(api)), {
    active: 1,
    free: 7,
    capacity: 8,
    queued: 0,
  });
  const selected = scopeMonitor(api, qwen);
  assert.equal(selected?.entries.length, 12);
  assert.equal(selected?.active_requests, 1);
  assert.equal(scopeMonitor(api, bare)?.active_model, qwen);
  assert.equal(api.entries[0].model, bare);

  const running = response(
    [
      entry({
        id: "chat",
        model: bare,
        status: "running",
        running_phase: "token_generation",
        live_tok_per_sec: 40,
      }),
      entry({
        id: "api",
        model: qwen,
        status: "running",
        running_phase: "token_generation",
        live_tok_per_sec: 86,
      }),
    ],
    { active_model: qwen },
  );
  const point = { ...sample(1), ...throughputAt(running, null) };
  assert.deepEqual(chartModelNames(api, [point]), [qwen, gemma]);
  assert.equal(point.byModel?.size, 1);
  assert.equal(modelRate(point, qwen, "decode"), 126);
  assert.equal(point.decode, 126);
});

test("variant metadata arriving late reconciles history before thinning", () => {
  const api = response([], { active_model: "repo:Q8" });
  const points = [
    {
      ...sample(1),
      decode: 100,
      prefill: 40,
      byModel: new Map([
        ["repo", { decode: 60, prefill: 30 }],
        ["repo:Q8", { decode: 40, prefill: 10 }],
      ]),
    },
    {
      ...sample(2),
      decode: 90,
      prefill: 0,
      byModel: new Map([["repo:Q8", { decode: 90, prefill: 0 }]]),
    },
  ];
  assert.deepEqual(chartModelNames(api, points), ["repo:Q8"]);
  const [peak] = thinSamples(points, 1, api);
  assert.equal(modelRate(peak, "repo:Q8", "decode"), 100);
  assert.equal(modelRate(peak, "repo:Q8", "prefill"), 40);
  assert.equal(peak.decode, 100);
  assert.equal(points[0].byModel.size, 2);
});

test("bare GGUF requests get slot metadata only for an unambiguous resident", () => {
  const api = response([entry({ model: "repo" })], {
    additional_models: [{ model: "repo:Q8", context_length: 65536 }],
  });
  assert.deepEqual(chartModelNames(api, []), ["local-model", "repo:Q8"]);
  assert.equal(scopeMonitor(api, "repo:Q8")?.entries.length, 1);
  assert.equal(scopeMonitor(api, "repo")?.context_length, 65536);
  api.additional_models?.push({ model: "repo:Q4", context_length: 4096 });
  assert.deepEqual(chartModelNames(api, []), [
    "local-model",
    "repo",
    "repo:Q4",
    "repo:Q8",
  ]);
  assert.equal(scopeMonitor(api, "repo")?.context_length, undefined);
  assert.equal(scopeMonitor(api, "repo:Q4")?.context_length, 4096);
  assert.equal(scopeMonitor(api, "repo:Q8")?.entries.length, 0);
  assert.equal(scopeMonitor(api, "repo:Q4")?.entries.length, 0);
});

test("thinning preserves per-model peaks without adding peaks from different polls", () => {
  const points = ["repo:Q4", "repo:Q8"].map((model, i) => ({
    ...sample(i),
    ...throughputAt(
      response([
        entry({
          model,
          status: "running",
          running_phase: "token_generation",
          live_tok_per_sec: 80 + i,
        }),
      ]),
      null,
    ),
  }));
  const [peak] = thinSamples(points, 1);
  assert.equal(modelRate(peak, "repo:Q4", "decode"), 80);
  assert.equal(modelRate(peak, "repo:Q8", "decode"), 81);
  assert.equal(modelRate(peak, null, "decode"), 81);
});

test("sensor downsampling keeps interval totals, aliases and the latest per-model reading separate", () => {
  const raw = [0, 1, 2, 3].map((t) => ({
    ...sample(t * 1000, 20 + t),
    decode: [100, 90, 0, 3][t],
    prefill: [30, 0, 20, 1][t],
    byModel: new Map([
      ["repo", { decode: [60, 0, 0, 3][t], prefill: [10, 0, 20, 1][t] }],
      ["repo:Q8", { decode: t === 0 ? 40 : 0, prefill: t === 0 ? 20 : 0 }],
      ["other", { decode: t === 1 ? 90 : 0, prefill: 0 }],
    ]),
  }));
  const [bucket, latest] = thinSamples(raw, 2, response([], { active_model: "repo:Q8" }));
  assert.equal(modelRate(bucket, "repo:Q8", "decode"), 100);
  assert.equal(modelRate(bucket, "repo:Q8", "prefill"), 30);
  assert.equal(modelRate(bucket, "other", "decode"), 90);
  assert.equal(bucket.decode, 100);
  assert.equal(modelRate(latest, "repo:Q8", "decode"), 3);
  assert.equal(modelRate(latest, "other", "decode"), 0);
  assert.equal(latest.prefill, 1);
  assert.equal(latest.gpus[0].powerW, 23);
  assert.equal(raw[0].byModel.get("repo")?.decode, 60);
});

test("an unknown alias rate cannot inflate a later measured model peak", () => {
  const points = [
    { ...sample(0), byModel: new Map([
      ["repo", { decode: 0, prefill: 0, unavailable: true }],
      ["repo:Q8", { decode: 300, prefill: 0, unavailable: false }],
    ]) },
    { ...sample(1), decode: 100, byModel: new Map([["repo:Q8", { decode: 100, prefill: 0 }]]) },
  ];
  const api = response([], { active_model: "repo:Q8" });
  const [peak] = thinSamples(points, 1, api);
  assert.equal(modelRate(peak, "repo:Q8", "decode"), 100);
  assert.equal(modelRate(thinSamples(points, 2, api)[0], "repo:Q8", "decode"), null);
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

function measured(
  at: number,
  since: number | null,
  rows: Array<[string, number, number, boolean?]>,
) {
  return response([], {
    active_model: "A:Q4",
    activity: {
      sampled_at: at,
      since,
      window_seconds: 900,
      truncated: false,
      models: rows.map(([model, live, settled, unmeasured = false]) => ({
        model,
        live,
        settled,
        unmeasured,
        completed: 0,
        output_tokens: 0,
        missing: 0,
      })),
    },
  });
}

test("four sequential replies contribute their tokens once over the interval", () => {
  const before = measured(10, null, []);
  const after = measured(11.028626, 10, [["A", 0, 4 + 6 + 9 + 16]]);
  const point = throughputAt(after, before);
  assert.ok(Math.abs((point.decode ?? 0) - 34.026) < 0.001);
  assert.equal(point.byModel?.get("A:Q4")?.decode, point.decode);
  assert.equal(throughputAt(after, null).decode, null);
  assert.equal(throughputAt(after, after).decode, null);
});

test("deltas include overlapping streams and non-streams, slot reuse and distinct models", () => {
  const before = measured(1, null, [
    ["A", 370 + 209 + 194, 0],
    ["B", 12, 0],
  ]);
  const after = measured(3.202738, 1, [
    ["A:Q4", 506 + 363 + 315, 0],
    ["B", 7, 20],
    ["C", 0, 42],
  ]);
  const sample1 = throughputAt(after, before);
  assert.ok(
    Math.abs((sample1.byModel?.get("A:Q4")?.decode ?? 0) - 186.586) < 0.001,
  );
  assert.ok(
    Math.abs((sample1.decode ?? 0) * 2.202738 - (411 + 15 + 42)) < 1e-8,
  );
  assert.equal(sample1.byModel?.size, 3);
});

test("disabled logging cannot establish idle or a zero window total", () => {
  const off = { ...measured(2, 1, []), logging_enabled: false };
  assert.equal(throughputAt(off, measured(1, null, [])).decode, null);
  assert.equal(completedInWindow(off, 900000), null);
});

test("reported totals can supply a missing completion count", () => {
  const row = entry({
    completion_tokens: null,
    prompt_tokens: 100,
    total_tokens: 107,
  });
  assert.equal(requestTotals([row]).outputTokens, 7);
});

test("unknown intervals and counter resets stay distinct from idle", () => {
  const prev = measured(1, null, [["A", 10, 0]]);
  const unknown = measured(2, 1, [
    ["A", 5, 0],
    ["B", 0, 20, true],
    ["C", 3, 1],
  ]);
  const point = { ...sample(2), ...throughputAt(unknown, prev) };
  assert.equal(modelRate(point, null, "decode"), null);
  assert.equal(modelRate(point, "A:Q4", "decode"), null);
  assert.equal(modelRate(point, "B", "decode"), null);
  assert.equal(modelRate(point, "C", "decode"), 4);
  assert.equal(
    throughputAt(measured(2, 1, []), measured(1, null, [])).decode,
    0,
  );
});

test("idle loaded models stay at zero when a sibling lacks live usage", () => {
  const before = measured(1, null, []);
  const after = {
    ...measured(2, 1, [["A", 0, 0, true]]),
    additional_models: [{ model: "B:Q8", context_length: 65536 }],
  };
  const point = { ...sample(2), ...throughputAt(after, before) };
  assert.equal(modelRate(point, null, "decode"), null);
  assert.equal(modelRate(point, "A:Q4", "decode"), null);
  assert.equal(modelRate(point, "B:Q8", "decode"), 0);
  const first = { ...sample(2), ...throughputAt(after, null) };
  assert.equal(modelRate(first, "B:Q8", "decode"), null);
});

test("window totals are independent of log retention and scoped by served model", () => {
  const data = measured(100, null, [
    ["A", 0, 0],
    ["B", 0, 0],
  ]);
  assert.ok(data.activity);
  const rows = data.activity.models;
  Object.assign(rows[0], { completed: 61, output_tokens: 6690 });
  Object.assign(rows[1], { completed: 40, output_tokens: 1830 });
  assert.deepEqual(completedInWindow(data, 900000), {
    completed: 101,
    output: 8520,
    missing: 0,
    truncated: false,
  });
  assert.equal(
    completedInWindow(scopeMonitor(data, "A:Q4"), 900000)?.output,
    6690,
  );
  assert.equal(completedInWindow(data, 60000), null);
});

test("thinning never replaces the latest interval with an earlier peak", () => {
  const input = [400, 1, 30, 300, 0].map((decode, t) => ({
    ...sample(t),
    decode,
  }));
  assert.equal(thinSamples(input, 3).at(-1)?.decode, 0);
  assert.ok(thinSamples(input, 3).length <= 3);
});

test("generation uses finish order and skips replies without a measured rate", () => {
  const api = response([
    entry({ id: "no-rate", started_at: 130, finished_at: 140, ttft_ms: 10 }),
    entry({ id: "quick", started_at: 110, finished_at: 115, tok_per_sec: 90 }),
    entry({ id: "slow", started_at: 100, finished_at: 125, tok_per_sec: 65 }),
  ]);
  assert.equal(
    lastReply(api.entries, (r) => r.tok_per_sec != null)?.tok_per_sec,
    65,
  );
});

test("generation stays blank without a measured reply for the selected model", () => {
  const api = scopeMonitor(
    response([
      entry({ model: "other", tok_per_sec: 120 }),
      entry({ id: "waiting", status: "running" }),
      entry({ id: "failed", status: "error", tok_per_sec: 20 }),
      entry({ id: "load", kind: "lifecycle", tok_per_sec: 10 }),
    ]),
    "local-model",
  );
  assert.ok(api);
  assert.equal(
    lastReply(api.entries, (r) => r.tok_per_sec != null),
    undefined,
  );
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
  const gpu = (s: MonitorSample[]) => windowEnergy(s, 0).energyTotals;
  const totals = gpu([sample(0,100),sample(3600,100),sample(7200,300)]);
  assert.ok(Math.abs((totals["0"] ?? 0) - 0.3) < 1e-9);
  const long = gpu(Array.from({ length: 1201 }, (_,i) => sample(i*1000,100)));
  assert.ok(Math.abs((long["0"] ?? 0) - 100 / 3) < 1e-6);
  assert.deepEqual(gpu([sample(0,100),sample(16000,100)]), {});
  assert.deepEqual(gpu([sample(0),sample(1000)]), {});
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

test("totals pool measured decode time and count prompt cache reuse", () => {
  const totals = requestTotals([
    entry({
      id: "a",
      completion_tokens: 100,
      decode_ms: 2000,
      duration_ms: 5000,
      tok_per_sec: 50,
      prompt_tokens: 1000,
      prompt_tok_per_sec: 1000,
    }),
    entry({
      id: "b",
      completion_tokens: 300,
      decode_ms: 3000,
      duration_ms: 5000,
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

test("a model's average generation excludes idle gaps and other models' replies", () => {
  const reply = (id: string, start: number, tokens: number, rate: number) =>
    entry({
      id,
      model: "Qwen",
      started_at: start,
      updated_at: start + tokens / rate,
      finished_at: start + tokens / rate,
      completion_tokens: tokens,
      duration_ms: (1000 * tokens) / rate,
      decode_ms: (1000 * tokens) / rate,
      tok_per_sec: rate,
    });

  for (const gap of [0, 285]) {
    const api = response(
      [
        reply("first", 0, 300, 100),
        reply("last", 3 + gap, 1500, 125),
        entry({
          id: "other",
          model: "Gemma",
          completion_tokens: 500,
          tok_per_sec: 50,
        }),
      ],
      { active_model: "Qwen", server_time: 300 },
    );
    const selected = scopeMonitor(api, "Qwen");
    assert.equal(requestTotals(selected?.entries ?? []).outputRate, 120);
    const summary = monitorSummary({
      api: selected,
      system: null,
      counters: null,
      gpus: [],
      at: new Date(300_000),
    });
    assert.ok(summary.includes("120.0 tok/s average generation"));
  }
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
      ["local-model", 0, 0, 0, null],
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
  const samples = [0, 1, 2, 3].map((t) => ({
    ...sample(t),
    ...(t === 2 ? { gap: true } : {}),
  }));
  assert.deepEqual(
    thinSamples(samples, 2).map((entry) => entry.gap === true),
    [true, false],
  );
});

test("the floating readout matches its sparkline across transitions and missing data", () => {
  const done = modelNow(response([entry({ tok_per_sec: 95 })]));
  const live = modelNow(
    response([
      entry({
        status: "running",
        running_phase: "token_generation",
        live_tok_per_sec: 42.14,
      }),
    ]),
  );
  assert.ok(done);
  assert.ok(live);
  const point = { ...sample(1), decode: 186.586 };
  assert.equal(popupRate(live, point, true), 186.586);
  assert.equal(popupRate(done, point, true), 186.586);
  assert.equal(popupRate(live, { ...point, decode: null }, true), null);
  assert.equal(popupRate(done, { ...point, decode: 0 }, true), 0);
  assert.equal(popupRate(live, point, false), 42.14);
  assert.equal(popupRate(done, undefined, false), 95);
});

test("the popup names the connected model behind the rate of an idle local one", () => {
  const idle = modelNow(response([], { active_model: "org/Local-GGUF:Q4" }));
  assert.ok(idle);
  const at = (rates: [string, number][]) => ({
    ...sample(1),
    byModel: new Map(
      rates.map(([model, decode]) => [model, { decode, prefill: 0 }]),
    ),
  });
  const both: [string, number][] = [
    ["org/Local-GGUF:Q4", 0],
    ["gpt-9", 50],
  ];
  assert.deepEqual(popupNames(idle, at(both)), ["gpt-9"]);
  assert.deepEqual(popupNames(idle, at([["org/Local-GGUF:Q4", 9]])), [
    "Local-GGUF",
  ]);
  assert.deepEqual(popupNames(idle, at([])), ["Local-GGUF"]);
  assert.deepEqual(popupNames(idle, undefined), ["Local-GGUF"]);
});

test("a missing prefill measurement does not become a zero or a partial sum", () => {
  const reading = {
    status: "running",
    running_phase: "prompt_processing",
  } as const;
  const api = response([
    entry({ ...reading, prompt_tok_per_sec: 250 }),
    entry({ ...reading, prompt_tok_per_sec: null }),
  ]);
  assert.equal(throughputAt(api, null).prefill, null);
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
  const other = entry({
    id: "b",
    model: "/models/Kept.gguf",
    status: "running",
    running_phase: "token_generation",
    live_tok_per_sec: 9,
  });
  const busy = modelNow(
    response([done, other], { active_model: "org/Qwen3-GGUF:Q4_K_M" }),
  );
  assert.equal(busy?.name, "Kept.gguf");
  assert.equal(busy?.phase.kind, "generating");
  assert.equal(modelNow(response([], { active_model: null })), null);
});

test("failed polls break CPU integration even within the time threshold", () => {
  const a = { ...sample(0, 0), cpuPowerW: 100 };
  const failed = { ...a, t: 5000, cpuPowerW: null };
  const b = { ...a, t: 10000 };
  assert.equal(windowCpuWh([a,failed,b]), null);
  assert.equal(windowCpuWh([b]), null);
  assert.equal(windowCpuWh([a,failed,b,{ ...b, t: 13600 }]), 0.1);
});

test("CPU energy uses only observed intervals in the selected window", () => {
  const raw = [0, 3600, 7200, 10800].map(t => ({ ...sample(t, 0), cpuPowerW: 100 }));
  assert.equal(windowCpuWh(samplesInWindow(raw, 10800, 7200)), 0.2);
  assert.equal(windowCpuWh(samplesInWindow(raw, 10800, 3600)), 0.1);
  assert.equal(windowCpuWh([raw[0], { ...raw[1], breakBefore: true }]), null);
  assert.equal(windowCpuWh([]), null);
});

test("clip the left edge for CPU and GPU without bridging a pause", () => {
  const raw = [0, 5000, 10000].map(t => ({ ...sample(t, 100), cpuPowerW: 100 }));
  const result = windowEnergy(raw, 2800);
  assert.equal(result.cpuWh, 0.2);
  assert.equal(Object.values(result.energyTotals)[0], 0.2);
  assert.equal(windowEnergy([{ ...raw[0], cpuPowerW: 0 }, raw[1]], 2500).cpuWh, 75 * 2500 / 3600000);
  assert.equal(windowEnergy([raw[0], { ...raw[1], breakBefore: true }], 100).cpuWh, null);
  assert.equal(windowEnergy([raw[0], { ...raw[1], t: 20000 }], 19000).cpuWh, null);
});

test("chart preserves power extremes, breaks and the final reading", () => {
  const raw = Array.from({length: 7200}, (_, i) => ({
    ...sample(i * 1000, i === 409 ? 320 : 100),
    cpuPowerW: i === 400 ? 400 : i === 405 ? 10 : 50, breakBefore: i === 402,
  }));
  const plot = thinSamples(raw, 900);
  assert.ok(plot.length <= 900);
  assert.ok(plot.some(s => s.cpuPowerW === 400));
  assert.ok(plot.some(s => s.cpuPowerW === 10));
  assert.ok(plot.some(s => s.gpus[0]?.powerW === 320));
  assert.ok(plot.some(s => s.breakBefore));
  assert.equal(plot.at(-1)?.t, raw.at(-1)?.t);
});

test("stale repeated package samples do not add a second interval", () => {
  const raw = [0, 1000, 2000, 3000].map(t => ({
    ...sample(t, 90), cpuPowerW: 90, cpuTime: t - t % 2000,
  }));
  const r = windowEnergy(raw, 0);
  assert.equal(r.cpuWh, 0.05);
  assert.ok(Math.abs(Object.values(r.energyTotals)[0] - 0.075) < 1e-10);
});

test("an older reply cannot move the CPU baseline backwards", () => {
  const values = [50, 2400, 2050, 4050].map((cpuTime, i) => ({
    ...sample([50,2400,3050,4050][i]), cpuTime, cpuPowerW: 100,
  }));
  assert.ok(Math.abs(windowEnergy(values, 0).cpuWh! - 1/9) < 1e-10);
});

test("CPU observations from before resume cannot extend the measured interval", () => {
  const values = [0,3000,4000].map((t, i) => ({
    ...sample(t), cpuTime: i === 1 ? 2000 : t, breakBefore: i === 1, cpuPowerW: 100,
  }));
  assert.equal(windowEnergy(values, 0).cpuWh, 100 / 3600);
});

test("chart retains peaks from disconnected devices and per-series holes", () => {
  const data = Array.from({length: 7200}, (_, i) => ({
    ...sample(i * 1000, i === 405 ? 400 : 50), cpuTempC: i === 610 ? null : 44,
    cpuPowerW: 64,
  }));
  data[610].gpus[0].powerW = null;
  data.at(-1)!.gpus = [];
  const plot = thinSamples(data, 900);
  assert.ok(plot.some(s => s.gpus[0]?.powerW === 400));
  assert.ok(plot.some(s => s.seriesBreaks?.includes("cpuTempC")));
  assert.ok(plot.some(s => s.seriesBreaks?.includes("powerW:0")));
  assert.ok(!plot.some(s => s.breakBefore));
  assert.ok(plot.length <= 900);
});

test("a GPU can change position without borrowing another card's reading", () => {
  const x = sample(0,100), y = sample(3600,100);
  x.gpus.push({...x.gpus[0],key:"1",powerW:200});
  y.gpus.unshift({...y.gpus[0],key:"1",powerW:200});
  assert.deepEqual(windowEnergy([x,y],0).energyTotals,{"0":0.1,"1":0.2});
});

test("sensor time cannot extend a measurement past the right edge of a window", () => {
  const values = Array.from({length: 37}, (_, i) => ({
    ...sample(i ? 10000 + 2000 * i : 11000), cpuTime: 11000 + 2000 * i,
    cpuPowerW: 100, breakBefore: !i,
  }));
  assert.equal(windowCpuWh(values.slice(0, 2)), 100 / 3600);
  assert.ok(Math.abs(windowEnergy(values, 22000).cpuWh! - 100 / 60) < 1e-10);
  // Interpolate at both boundaries when the last sensor stamp is ahead.
  assert.equal(windowEnergy([
    {...sample(0), cpuTime: 0, cpuPowerW: 0},
    {...sample(2000), cpuTime: 4000, cpuPowerW: 200},
  ], 1000).cpuWh, 75 / 3600);
});

test("flat thermal readings leave room for load and memory peaks on every GPU", () => {
  for (const n of [1, 8, 16]) {
    const raw = Array.from({length:7200}, (_,i) => ({
      ...sample(i*1000), cpu:i===40?100:10, ramUsedGb:i===67?60:4, cpuPowerW:70, cpuTempC:40,
      gpus:Array.from({length:n}, (_,j) => ({key:String(j), powerW:50, temperatureC:50,
        load:i===41+j ? 100:10, vramUsedGb:i===80+j?12:2})),
    }));
    const reduced = thinSamples(raw,900);
    assert.ok(reduced.some(s=>s.cpu===100));
    assert.ok(reduced.some(s=>s.ramUsedGb===60));
    for (let j=0; j<n; j++) {
      assert.ok(reduced.some(s=>s.gpus[j].load===100));
      assert.ok(reduced.some(s=>s.gpus[j].vramUsedGb===12));
    }
    assert.equal(reduced.length,900);
    assert.ok(reduced.every((s,i)=>!i || (s.t>reduced[i-1].t && s.t-reduced[i-1].t<=20000)));
    assert.equal(reduced.at(-1)?.t,raw.at(-1)?.t);
  }
});

test("chart lookups follow device keys across sparse and changing GPU lists", () => {
  const row=sample(0,30);
  const a={...row.gpus[0],key:"3"}, b={...row.gpus[0],key:"0",powerW:200};
  assert.equal(sampleGpu({...row,gpus:[a,b]},"0")?.powerW,200);
  assert.equal(sampleGpu({...row,gpus:[b,a]},"3")?.powerW,30);
  assert.equal(sampleGpu({...row,gpus:[a]},"0"),undefined);
  assert.equal(sampleGpu({...row,gpus:[]},"3"),undefined);
});

test("compressed CPU, RAM, GPU load and VRAM series keep independent breaks",async()=>{
  const {readFileSync}=await import("node:fs");
  const source=(file:string)=>readFileSync(new URL("../src/features/monitor/"+file,import.meta.url),"utf8");
  const raw=Array.from({length:7200},(_,i)=>{
    const row=sample(i*1000,100);
    row.cpu=30; row.ramUsedGb=24;
    if(i>=2541&&i<2545){
      row.cpu=null; row.ramUsedGb=null;
      row.gpus[0].load=null;row.gpus[0].vramUsedGb=null;
    }
    return row;
  });
  const reduced=thinSamples(raw,900);
  for(const name of ["cpu","ramUsedGb","load:0","vramUsedGb:0"])
    assert.ok(reduced.some(s=>s.seriesBreaks?.includes(name)&&!s.breakBefore));
  const page=source("monitor-page.tsx");
  for(const metric of ['"cpu"','"ramUsedGb"','"load:" + sampleKey','"vramUsedGb:" + sampleKey'])
    assert.ok(page.includes("sensor: "+metric),metric);
  assert.ok(source("monitor-detailed.tsx").includes('sensor: "vramUsedGb:" + key'));
});

test("a delayed first observation and faster replies do not lose package energy",async()=>{
  const {sensorClock}=await import("../src/features/monitor/sensor-energy.ts");
  let offset:number|undefined;
  const rows=[0,3000,6000,9000].map((ms,i)=>{
    const at=ms+(i?200:1000);
    const clock=sensorClock(at,ms,0,offset);
    offset=clock.offset;
    return {...sample(at,100),cpuPowerW:100,cpuTime:clock.time,breakBefore:i===0};
  });
  assert.ok(Math.abs(windowEnergy(rows,1000).cpuWh!-820/3600)<1e-12);
  assert.equal(sensorClock(10000,undefined,300,offset).time,9700);
  assert.equal(sensorClock(10000,5,300,undefined).time,9700);
});
test("dashboard counts a sub-poll GPU pulse once, clips the window and defers the tail", () => {
  const first: [number,number][] = [[0,40],[250,340],[750,340],[950.8,40]];
  const more: [number,number][] = [...first,[1250,40],[1750,40],[2000,40]];
  let rows = appendSample([sample(0,40)], sample(1000,40), 60000, first);
  const close = (x: number, y: number) => assert.ok(Math.abs(x*3600-y)<1e-9, String(x));
  const full = 2*40 + 300*(0.125+0.5+0.1004);
  close(windowEnergy(rows,0).energyTotals["0"],full-40*1.05-300*0.0008**2/(2*0.2008));
  rows = appendSample(rows, sample(2000,40), 60000, more);
  close(windowEnergy(rows,0).energyTotals["0"], full);
  close(windowEnergy(rows,500).energyTotals["0"], full-40*.5-300*.375);
  close(windowEnergy(rows,975).energyTotals["0"], 41);
  close(windowEnergy(rows,1500).energyTotals["0"], 20);
  assert.equal(rows[1].gpus[0].powerW,40);
  assert.equal(windowEnergy(rows,2000).energyTotals["0"], undefined);
});

test("a gap before a GPU pulse does not replace the rest of the window with idle watts", () => {
  const trace: [number, number][] = [];
  for (let t = 0; t <= 3000; t += 100) {
    if (t === 0 || t >= 700) trace.push([t, t >= 900 && t <= 2000 ? 320 : 20]);
  }
  const rows = appendSample([sample(0,20)], sample(3000,20), 60000, trace);
  const energy = (start: number) => windowEnergy(rows, start).energyTotals["0"] * 3600;
  assert.ok(Math.abs(energy(0) - 420) < 1e-8);
  assert.ok(Math.abs(energy(900) - energy(2000) - 352) < 1e-8);
  assert.ok(windowEnergy(rows, 699).estimatedGpus?.has("0"));
  assert.equal(windowEnergy(rows, 700).estimatedGpus, undefined);
});

test("dashboard keeps GPU peaks across a 200 ms seam in a rolled driver ring", () => {
  const trace: [number,number][] = Array.from({length:81},(_,i) => {
    const t = 3200 + 100*i;
    return [t,t >= 4000 && t <= 6000 ? 340 : 40];
  });
  const rows = appendSample([sample(3000,40)],sample(11200,40),60000,trace);
  const energy = (start:number) => windowEnergy(rows,start).energyTotals["0"] * 3600;
  assert.ok(Math.abs(energy(4000) - energy(6000) - 680) < 1e-8);
  assert.ok(Math.abs(energy(3000) - (328 + 630)) < 1e-8);
});

test("dashboard never assigns a trace across a pause, failed poll or changed GPU", () => {
  const trace: [number,number][] = [[0,400],[500,400],[1000,400]];
  const a = sample(0,40);
  const two = sample(1000,40);
  two.gpus.push({...two.gpus[0],key:"1"});
  for (const b of [{...sample(1000,40),breakBefore:true},sample(1000),sample(16000,40)]) {
    assert.deepEqual(windowEnergy(appendSample([a],b,60000,trace),0).energyTotals,{});
  }
  const changed = sample(1000,40);
  changed.gpus[0].key = "1";
  assert.deepEqual(windowEnergy(appendSample([a],changed,60000,trace),0).energyTotals,{});
  for (const b of [two, sample(1000,40)]) {
    assert.equal(windowEnergy(appendSample([a],b,60000,b===two?trace:undefined),0).energyTotals["0"],40/3600);
  }
});

test("a GGUF-only card cannot steal or suppress the primary GPU trace", () => {
  const a = sample(0, 40), b = sample(1000, 40);
  const aux = { ...a.gpus[0], key: "gguf-1", ggufOnly: true, powerW: 18 };
  a.gpus.push(aux);
  b.gpus.unshift(aux);
  const trace: [number, number][] = [[0, 200], [500, 200], [1000, 200]];
  const { energyTotals } = windowEnergy(appendSample([a], b, 60000, trace), 0);
  assert.equal(energyTotals["0"], 200 / 3600);
  assert.equal(energyTotals["gguf-1"], 18 / 3600);
  const isolated = { ...b, gpus: [aux] };
  assert.equal(windowEnergy(appendSample([{ ...a, gpus: [aux] }], isolated, 60000, trace), 0)
    .energyTotals["gguf-1"], 18 / 3600);
});

test("an unavailable driver settles the previous GPU tail with the same fallback as the meter", () => {
  let rows = appendSample([sample(0,40)],sample(1000,40),60000,[[0,100],[500,100],[900,100]]);
  rows = appendSample(rows,sample(2000,40));
  assert.ok(Math.abs(windowEnergy(rows,0).energyTotals["0"]*3600-137)<1e-10);
});

test("the dashboard integrates CPU publications skipped by a 5 second refresh", () => {
  const a = {...sample(0), cpuPowerW: 40, cpuTime: 0};
  const b = {...sample(5000), cpuPowerW: 40, cpuTime: 4000,
    cpuTrace: [[0,40],[2000,140],[4000,40]] as [number,number][]};
  assert.equal(windowEnergy([a,b],0).cpuWh, 0.1);
  assert.ok(Math.abs(windowEnergy([a,b],1000).cpuWh! * 3600 - 295) < 1e-8);
});
test("wall clock corrections do not charge a fictitious interval", () => {
  const a = {...sample(1000,40), cpuPowerW: 100, mono: 1000};
  const z = {...sample(12000,40), cpuPowerW: 100, mono: 2000};
  const totals = windowEnergy(appendSample([a], z),0);
  assert.deepEqual(totals, {cpuWh:null, energyTotals:{}});
  const small = {...z,t:4500,mono:4000};
  const s = windowEnergy(appendSample([a],small),0);
  assert.ok(Math.abs(s.cpuWh! * 3600 - 300) < 1e-8);
  assert.ok(Math.abs(s.energyTotals["0"] * 3600 - 120) < 1e-8);
});
test("dense GPU intervals keep bounded numeric storage and exact fractional clipping", () => {
  const trace = Array.from({length:51},(_,i):[number,number] => [20*i, 40+i]);
  const rows = appendSample([sample(0,40)],sample(1000,90),60000,trace);
  const points = rows[1].gpuEnergy!.points;
  assert.ok(ArrayBuffer.isView(points) && points.byteLength <= trace.length * 16);
  assert.ok(Math.abs(windowEnergy(rows,500).energyTotals["0"]*3600-38.75)<1e-8);
});

test("package chart includes interior peaks and respects pauses", async () => {
  const { packageChart } = await import("../src/features/monitor/live-history.ts");
  const x = {...sample(0,40),cpuTime:0,cpuPowerW:40};
  const y = {...sample(4000,40),cpuTime:4000,cpuPowerW:40,
    cpuTrace:[[2000,140]] as [number,number][]};
  assert.deepEqual(packageChart([x,y]).map(s=>[s.t,s.cpuPowerW]),[[0,40],[2000,140],[4000,40]]);
  assert.equal(packageChart([x,{...y,breakBefore:true}]).length,2);
});

test("a better server clock repositions the CPU curve without changing published samples", () => {
  const prior = { ...sample(-1000), cpuTime: -1000, cpuOffset: 1200, cpuPowerW: 40 };
  const initial = { ...sample(1200), cpuTime: 1200, cpuOffset: 1200, cpuPowerW: 40, breakBefore: true };
  const first = appendSample([prior, initial], {
    ...sample(3800), cpuTime: 2000, cpuOffset: 0, cpuPowerW: 40,
    cpuTrace: [[0, 40], [1000, 80], [2000, 40]],
  });
  assert.equal(first[0], prior);
  assert.equal(initial.cpuTime, 1200);
  assert.equal(first[1].cpuTime, 0);
  assert.deepEqual(first[2].cpuTrace, [[1000, 80]]);
  const rows = appendSample(first, {
    ...sample(6800), cpuTime: 6000, cpuOffset: 0, cpuPowerW: 40,
    cpuTrace: [[4000, 140]],
  });
  assert.ok(Math.abs(windowEnergy(rows, 4000).cpuWh! * 3600 - 180) < 1e-10);
});

test("CPU chart keeps visible knots from the first clipped interval only", async () => {
  const { packageChart } = await import("../src/features/monitor/live-history.ts");
  const x = { ...sample(0), cpuTime: 0, cpuPowerW: 40 };
  const y = { ...sample(5000), cpuTime: 5000, cpuPowerW: 40, cpuOffset: 500,
    cpuTrace: [[500, 300], [1500, 70], [2500, 140]] as [number, number][] };
  const z = { ...sample(62000), cpuTime: 62000, cpuPowerW: 40 };
  const raw = samplesInWindow([x, y, z], z.t, 60000);
  assert.deepEqual(raw.map(s => s.t), [5000, 62000]);
  assert.deepEqual(packageChart(raw).map(s => [s.t, s.cpuPowerW]), [
    [2000, 70], [3000, 140], [5000, 40], [62000, 40],
  ]);
  for (const a of [{ ...x, cpuPowerW: null }, x]) {
    const clipped = samplesInWindow([a, { ...y, breakBefore: a === x }, z], z.t, 60000);
    assert.deepEqual(packageChart(clipped).map(s => s.t), [5000, 62000]);
  }
});

test("a stale CPU reading cannot erase the preceding gap or a valid point", async () => {
  const { packageChart } = await import("../src/features/monitor/live-history.ts");
  const rows = [0, 2000, 3000, 4000, 6000].map(t => ({
    ...sample(t), cpuTime: t === 4000 ? 2000 : t, cpuPowerW: t === 3000 ? null : 100,
  }));
  const chart = packageChart(rows);
  assert.deepEqual(chart.map(s => [s.t, s.cpuPowerW]), [[0, 100], [2000, 100], [3000, null], [6000, 100]]);
  assert.ok(chart.at(-1)?.breakBefore);
  assert.equal(windowEnergy(rows, 0).cpuWh! * 3600, 400);
});

test("models beside the primary are listed, and stay loaded without it", () => {
  const queue = { capacity: 4, active: 1, queued: 0, free: 3 };
  const kept = { model: "org/B-GGUF:F16", queue };
  const both = response([], { queue, additional_models: [kept] });
  assert.deepEqual(
    monitorModels(both).map(({ model }) => model),
    ["local-model", "org/B-GGUF:F16"],
  );
  assert.equal(totalQueue(monitorModels(both))?.capacity, 8);
  assert.deepEqual(modelNow(both)?.others, ["org/B-GGUF:F16"]);
  const alone = response([], { active_model: null, additional_models: [kept] });
  assert.equal(modelNow(alone)?.name, "B-GGUF");
  assert.equal(modelPhase(alone).kind, "ready");
});

test("dashboard closes a cached GPU interval once per publication on each card", () => {
  function row(t: number, gpuTime: number, watts: number) {
    const s = sample(t, watts);
    return { ...s, gpuTime, gpus: [...s.gpus, { ...s.gpus[0], key:"1", powerW:50 }] };
  }
  const a = row(0,0,100), cached = row(1000,0,100), b = row(2000,2000,300);
  const rows = appendSample(appendSample([a],cached),b);
  assert.deepEqual(windowEnergy(rows.slice(0,2),0).energyTotals,{});
  assert.deepEqual(windowEnergy(rows,0).energyTotals,{"0":400/3600,"1":100/3600});
  assert.equal(windowEnergy(rows,1000).energyTotals["0"],250/3600);
  assert.equal(windowEnergy([{...cached,breakBefore:true},b],0).energyTotals["0"],250/3600);
  assert.equal(windowEnergy([sample(0,100),sample(2000,300)],0).energyTotals["0"],400/3600);
});

test("only a GPU that lost its driver history has an estimated fallback", () => {
  const ring = Array.from({length:31},(_,i):[number,number] => [i*100,100]);
  const first = appendSample([sample(0,100)],sample(3000,100),60000,ring);
  const rows = appendSample(first,sample(6000,100));
  const later = appendSample(rows,sample(9000,100));
  assert.ok(windowEnergy(rows,0).estimatedGpus?.has("0"));
  assert.ok(windowEnergy(later,6000).estimatedGpus?.has("0"));
  assert.equal(windowEnergy(later,9000).estimatedGpus,undefined);
  assert.equal(windowEnergy(appendSample(rows,sample(9000,100),60000,
    ring.map(([x,v])=>[x+6000,v])),6000).estimatedGpus,undefined);
  assert.equal(windowEnergy(appendSample([sample(0,100)],sample(3000,100)),0).estimatedGpus,undefined);
  assert.equal(windowEnergy(appendSample(first,{...sample(6000,100),breakBefore:true}),0).estimatedGpus,undefined);
});

test("a late NVML pulse before the last poll closes the pending interval", () => {
  const ring = Array.from({length:31},(_,i):[number,number] => [i*100,i===29 ? 320 : 20]);
  const a = appendSample([sample(0,20)],sample(3000,20),60000,ring.slice(0,29));
  const b = appendSample(a,sample(6000,20),60000,ring);
  assert.ok(Math.abs(windowEnergy(b,0).energyTotals["0"] * 3600 - 150) < 1e-8);
  assert.ok(windowEnergy(b,3000).estimatedGpus?.has("0"));
});

test("repeated cached GPU power cannot settle an unmeasured NVML tail", () => {
  const ring = Array.from({length:29},(_,i):[number,number] => [i*100,100]);
  const a = appendSample([sample(0,100)],{...sample(3000,100),gpuTime:2700},60000,ring);
  const b = appendSample(a,{...sample(4000,100),gpuTime:2700});
  const c = appendSample(b,{...sample(5000,100),gpuTime:5000});
  assert.ok(Math.abs(windowEnergy(b,0).energyTotals["0"] * 3600 - 280) < 1e-8);
  assert.ok(Math.abs(windowEnergy(c,0).energyTotals["0"] * 3600 - 500) < 1e-8);
  assert.ok(windowEnergy(c,2900).estimatedGpus?.has("0"));
});

test("a faster clock sync cannot replay or skip a measured GPU burst", () => {
  for (const skew of [-150, 150]) {
    let rows: MonitorSample[] = [];
    for (const t of [0, 1000, 2000, 3000]) {
      const offset = t <= 1000 ? skew : 0;
      const trace = Array.from({length: 1 + t / 50}, (_, i): [number, number] =>
        [i * 50 + offset, i === 18 ? 320 : 20]);
      rows = appendSample(rows, {
        ...sample(t, 20), mono:t, gpuTime: Math.min(t, t + offset),
        gpuStamp:t, gpuOffset:offset, breakBefore:t === 0,
      }, 60000, t ? trace : undefined);
    }
    // 60 J at idle, plus a triangular 300 W pulse of width 100 ms.
    for (const [cut, joules] of [[0, 75], [900, 49.5], [1000, 40]]) {
      const energy = windowEnergy(rows, cut);
      assert.ok(Math.abs(3600 * energy.energyTotals["0"] - joules) < 1e-8, String(skew));
      assert.equal(energy.estimatedGpus, undefined);
    }
  }
});

test("GPU fallback uses the hardware interval when network clock correction changes", () => {
  const rows = [0, 1000, 2000].map(t => ({
    ...sample(t + 300, 100), gpuStamp: t, gpuOffset:t < 2000 ? 150 : 0,
    gpuTime:t + (t < 2000 ? 150 : 0),
  }));
  assert.ok(Math.abs(3600 * windowEnergy(rows, 0).energyTotals["0"] - 200) < 1e-8);
});

test("a faster device clock does not drop the part of a translated interval inside the window", () => {
  let rows: MonitorSample[] = [];
  for (const t of [0, 1000, 2000, 3000]) {
    const trace = Array.from({length: 1 + t / 50}, (_, i): [number, number] =>
      [i * 50 + 150, i === 18 ? 320 : 20]);
    rows = appendSample(rows, {
      ...sample(t, 20), mono:t, gpuTime:t, gpuStamp:t, gpuOffset:150, breakBefore:t === 0,
    }, 60000, t ? trace : undefined);
  }
  // [1000, 3000] on screen is [850, 2850] on the device. It includes the full burst.
  for (const [cut, joules] of [[999, 55.02], [1000, 55], [1050, 46.5]]) {
    assert.ok(Math.abs(3600 * windowEnergy(rows, cut).energyTotals["0"] - joules) < 1e-8);
  }
});

test("an empty CPU publication keeps the measured prefix and leaves a real break", async () => {
  const { packageChart } = await import("../src/features/monitor/live-history.ts");
  let rows: MonitorSample[] = [];
  for (const t of [0,4000,6000,8000]) {
    rows = appendSample(rows, {
      ...sample(t), cpuTime:t, cpuPowerW:t === 4000 ? null : 100,
      cpuTrace:t === 4000 ? [[0,100],[2000,300]] : undefined,
    });
  }
  assert.ok(Math.abs(3600 * windowEnergy(rows, 0).cpuWh! - 600) < 1e-8);
  assert.ok(Math.abs(3600 * windowEnergy(rows, 1000).cpuWh! - 450) < 1e-8);
  assert.deepEqual(packageChart(rows).map(s => [s.t, s.cpuPowerW]),
    [[0,100], [2000,300], [4000,null], [6000,100], [8000,100]]);
  for (const trace of [[[3500,300]], [[2000,-10]], [[2000,300],[1000,200]]]) {
    const bad = {...rows[1],cpuTrace:trace as [number,number][]};
    assert.equal(windowEnergy([rows[0],bad], 0).cpuWh, null);
  }
});

test("visible servers contribute capacity once, independent of in-flight or historical requests", () => {
  const q = (active: number, capacity: number, queued: number) => ({
    active,
    capacity,
    queued,
    free: capacity - active,
  });
  const api = response([entry({ model: "past" })], {
    active_model: "Qwen",
    active_requests: 7,
    queue: q(0, 4, 0),
    additional_models: [
      { model: "Gemma", queue: q(2, 2, 3) },
      { model: "Ministral", queue: q(2, 4, 0) },
    ],
  });
  const slots = (data: ApiMonitorResponse | null) =>
    totalQueue(monitorModels(data));
  assert.deepEqual(slots(api), q(4, 10, 3));
  assert.deepEqual(slots(scopeMonitor(api, "Gemma")), q(2, 2, 3));
  assert.equal(slots(scopeMonitor(api, "Qwen"))?.active, 0);
  assert.equal(slots(scopeMonitor(api, "Ministral"))?.capacity, 4);
  assert.equal(slots(scopeMonitor(api, "past")), null);
  assert.equal(slots(null), null);
  assert.deepEqual(slots({ ...api, active_model: null }), q(4, 6, 3));
  assert.equal(slots({ ...api, queue: null }), null);
  assert.equal(
    slots({ ...api, additional_models: [{ model: "Gemma" }] }),
    null,
  );
});

test("model precision is a separate value only for reported weight formats", () => {
  for (const precision of [
    "Q4_K_M",
    "UD-Q8_K_XL",
    "UD-IQ1_S",
    "IQ4_XS",
    "BF16",
    "FP16",
    "F32",
    "INT8",
    "MXFP4",
    "Q8_0",
  ]) {
    const name = "org/model-GGUF";
    assert.deepEqual(modelDisplay(`${name}:${precision}`), { name, precision });
  }
  for (const name of [
    "org/model",
    "org/model-GGUF",
    "org/model:latest",
    "host:8443/org/model",
    "model:7b",
    "org/model:fp",
    "C:\\weights\\model.gguf",
  ]) {
    assert.deepEqual(modelDisplay(name), { name, precision: null });
  }
});

test("sharing a precision-free label does not merge model variants", () => {
  const a = "repo/A-GGUF:Q4_K_M";
  const b = "repo/A-GGUF:F16";
  const api = response([entry({ model: a }), entry({ model: b })], {
    active_model: a,
    additional_models: [{ model: b }],
  });
  assert.equal(modelDisplay(a).name, modelDisplay(b).name);
  assert.deepEqual(
    modelRows(api)
      .map((row) => row.model)
      .sort(),
    [a, b].sort(),
  );
  assert.equal(scopeMonitor(api, b)?.entries.length, 1);
});

test("model labels distinguish variants and repositories", () => {
  const q4 = "org/Model-GGUF:Q4";
  const q8 = "org/Model-GGUF:Q8";
  const clone = "other/Model-GGUF:Q8";
  assert.equal(modelLabel(q4, [q4]), "Model");
  assert.equal(modelLabel(q4, [q8, q4]), "Model:Q4");
  assert.equal(modelLabel(q8, [q4, q8]), "Model:Q8");
  assert.equal(modelLabel(q8, [clone, q8]), q8);
  assert.equal(modelLabel("remote:custom", ["remote:custom"]), "remote:custom");
  assert.equal(
    modelLabel("org/X-GGUF:latest", ["org/X-GGUF:latest"]),
    "X:latest",
  );
});

test("model rows show each idle server's configured context and honor the filter", () => {
  const api = response([], {
    active_model: "Qwen",
    context_length: 1_048_576,
    additional_models: [{ model: "Gemma", context_length: 131_072 }],
  });
  assert.deepEqual(
    modelRows(api).map((row) => [row.model, row.contextLength, row.requests]),
    [
      ["Gemma", 131_072, 0],
      ["Qwen", 1_048_576, 0],
    ],
  );
  const filtered = modelRows(scopeMonitor(api, "Gemma"));
  assert.equal(filtered.length, 1);
  assert.equal(filtered[0].contextLength, 131_072);
});

test("model rows use server limits and leave unknown or ambiguous limits blank", () => {
  const api = response(
    [
      entry({ model: "repo", context_length: 512 }),
      entry({ model: "past", context_length: 2048 }),
    ],
    { active_model: "repo:Q8", context_length: 65536 },
  );
  const rows = modelRows(api);
  assert.equal(rows.length, 2);
  assert.equal(
    rows.find((row) => row.model === "repo:Q8")?.contextLength,
    65536,
  );
  assert.equal(rows.find((row) => row.model === "past")?.contextLength, null);
  api.additional_models = [{ model: "repo:Q4", context_length: 4096 }];
  const limits = new Map(
    modelRows(api).map((row) => [row.model, row.contextLength]),
  );
  assert.equal(limits.get("repo"), null);
  assert.equal(limits.get("repo:Q8"), 65536);
  assert.equal(limits.get("repo:Q4"), 4096);
});

test("zero and missing context lengths are never displayed as configured limits", () => {
  const api = response([], {
    active_model: "Qwen",
    context_length: 0,
    additional_models: [{ model: "Gemma" }],
  });
  assert.deepEqual(
    modelRows(api).map((row) => row.contextLength),
    [null, null],
  );
});

test("short replies use engine decode time, excluding queue and the first token", () => {
  const short = entry({
    completion_tokens: 2,
    tok_per_sec: 10,
    decode_ms: 100,
    duration_ms: 5100,
  });
  const long = entry({
    completion_tokens: 91,
    tok_per_sec: 100,
    decode_ms: 900,
    duration_ms: 1300,
  });
  const single = entry({
    completion_tokens: 1,
    tok_per_sec: 0,
    decode_ms: 0,
    duration_ms: 4,
  });
  const missing = entry({ completion_tokens: 59, tok_per_sec: 409 });
  const totals = requestTotals([short, long, single, missing]);
  assert.equal(totals.outputTokens, 153);
  assert.equal(totals.outputRate, 91);
  assert.equal(requestTotals([single]).outputRate, null);
  // Without any engine span, the reported rates still give an average.
  const reported = { ...missing, duration_ms: 300 };
  assert.equal(
    Math.round(requestTotals([single, reported]).outputRate ?? 0),
    409,
  );
});

test("secondary-only context and slots survive filtering and copying", () => {
  const queue = { capacity: 3, free: 2, active: 1, queued: 0 };
  const api = response(
    [entry({ model: "org/B", prompt_tokens: 100, status: "running" })],
    {
      active_model: null,
      additional_models: [{ model: "org/B:Q8", context_length: 32768, queue }],
      status: "generating",
      active_requests: 1,
    },
  );
  assert.equal(contextFill(api)?.contextLength, 32768);
  assert.deepEqual(chartModelNames(api, []), ["org/B:Q8"]);
  const selected = scopeMonitor(api, "org/B:Q8");
  assert.deepEqual(totalQueue(monitorModels(selected)), queue);
  assert.equal(modelPhase(selected).kind, "busy");
  const text = monitorSummary({
    api,
    system: null,
    counters: null,
    gpus: [],
    at: new Date(0),
  });
  assert.match(text, /org\/B:Q8/);
});

test("overlapping replies agree on finish order across the table, popup and summary", () => {
  const api = response(
    [
      entry({ id: "long", started_at: 101, finished_at: 150, tok_per_sec: 97 }),
      entry({
        id: "short",
        started_at: 110,
        finished_at: 120,
        tok_per_sec: 35,
      }),
      entry({
        id: "other",
        model: "other",
        finished_at: 160,
        tok_per_sec: 110,
      }),
    ],
    { additional_models: [{ model: "other" }] },
  );
  const selected = scopeMonitor(api, "local-model");
  assert.equal(modelRows(selected)[0].lastRate, 97);
  assert.equal(modelNow(selected)?.lastRate, 97);
  const text = monitorSummary({
    api: selected,
    system: null,
    counters: null,
    gpus: [],
    at: new Date(0),
  });
  assert.match(text, /Last reply: 97.0 tok/);
  assert.doesNotMatch(text, /other/);
  const full = monitorSummary({
    api,
    showModels: true,
    system: null,
    counters: null,
    gpus: [],
    at: new Date(0),
  });
  assert.match(full, /Model: local-model/);
  assert.match(full, /Model: other/);
  assert.match(full, /Last reply \(other\): 110.0 tok/);
});

test("rows are grouped by the server that answers, not by the name in the request", () => {
  const running = (model: string, server_model: string | null) =>
    entry({
      id: `${model}-${server_model}`,
      model,
      server_model,
      status: "running",
      running_phase: "token_generation",
      live_tok_per_sec: 10,
    });
  const api = response(
    [
      running("repo", "repo:Q8"),
      running("default", "repo:Q4"),
      running("repo:Q4", "repo:Q4"),
    ],
    {
      active_model: "repo:Q4",
      additional_models: [{ model: "repo:Q8", context_length: 4096 }],
    },
  );
  const point = { ...sample(1), ...throughputAt(api, null) };
  assert.deepEqual(chartModelNames(api, [point]), ["repo:Q4", "repo:Q8"]);
  assert.equal(modelRate(point, "repo:Q4", "decode"), 20);
  assert.equal(modelRate(point, "repo:Q8", "decode"), 10);
  assert.equal(scopeMonitor(api, "repo:Q8")?.entries.length, 1);
  assert.deepEqual(
    modelRows(api).map((row) => [row.model, row.running]),
    [
      ["repo:Q4", 2],
      ["repo:Q8", 1],
    ],
  );
});

test("an image request is no model of the generation chart and no last reply", () => {
  const image = entry({
    model: "Z-Image",
    generates_text: false,
    finished_at: 200,
  });
  const api = response([image, entry({ finished_at: 120 })]);
  assert.deepEqual(chartModelNames(api, []), ["local-model"]);
  assert.equal(lastReply(api.entries, () => true)?.model, "local-model");
  assert.deepEqual(
    modelRows(api).map((row) => row.model),
    ["local-model", "Z-Image"],
  );
});
