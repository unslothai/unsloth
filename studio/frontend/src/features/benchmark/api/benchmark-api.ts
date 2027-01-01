// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { benchmarkFetch, requireBenchmarkAccount } from "@/features/benchmarks/lib/benchmark-account";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { downloadFile } from "@/lib/native-files";
import { isAbortError, parseSseMessage } from "@/lib/sse-parser";

async function readError(response: Response): Promise<string> {
  const message = await readFastApiError(response);
  requireBenchmarkAccount();
  return message;
}

export class BenchmarkRequestError extends Error {
  status: number | null;
  constructor(message: string, status: number | null) {
    super(message);
    this.name = "BenchmarkRequestError";
    this.status = status;
  }
}

async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new BenchmarkRequestError(await readError(response), response.status);
  }
  const data = await response.json();
  requireBenchmarkAccount();
  return data as T;
}

/** Gateway timeouts (502+) and network drops are recoverable: the run may have gone on without us. */
export function isRecoverableTransportError(err: unknown): boolean {
  if (err instanceof BenchmarkRequestError) {
    return typeof err.status === "number" ? err.status >= 502 : true;
  }
  return err instanceof Error;
}

export interface BenchmarkOperationResponse {
  success: boolean;
  message: string;
  details?: { output_path?: string | null } & Record<string, unknown>;
}

export interface BenchmarkStatus {
  is_benchmark_active: boolean;
  /** The `run_token` of the run this status is about. */
  run_token?: string | null;
  /** False for another account's run. */
  can_cancel?: boolean;
  last_op_status?: "success" | "error" | "cancelled" | null;
  last_op_error?: string | null;
}

export interface BenchmarkTaskInfo {
  id: string;
  name: string;
  description?: string;
  task_type?: string;
}

export interface BenchmarkTasksResponse {
  tasks: BenchmarkTaskInfo[];
}

export async function fetchBenchmarkTasks(): Promise<BenchmarkTasksResponse> {
  const response = await benchmarkFetch("/api/benchmarks/evals/tasks");
  return parseJson<BenchmarkTasksResponse>(response);
}

export interface BenchmarkTaskConfig {
  task_id: string;
  num_fewshot: number | null;
}

export async function fetchBenchmarkTaskConfig(taskId: string): Promise<BenchmarkTaskConfig> {
  const response = await benchmarkFetch(`/api/benchmarks/evals/task/${encodeURIComponent(taskId)}/config`);
  return parseJson<BenchmarkTaskConfig>(response);
}

export interface BenchmarkRunParams {
  checkpoint_path: string;
  task?: string;
  batch_size?: string;
  num_fewshot?: number | null;
  max_tokens?: number | null;
  run_token?: string;
}

export async function runBenchmark(params: BenchmarkRunParams): Promise<BenchmarkOperationResponse> {
  const response = await benchmarkFetch(
    "/api/benchmarks/evals/run",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    },
    // Sent again after a drop, it could start a second run.
    { retryNetworkErrors: false },
  );
  return parseJson<BenchmarkOperationResponse>(response);
}

export async function cancelBenchmark(runToken?: string | null): Promise<BenchmarkOperationResponse> {
  const query = runToken == null ? "" : `?run_token=${encodeURIComponent(runToken)}`;
  const response = await benchmarkFetch(`/api/benchmarks/evals/cancel${query}`, { method: "POST" });
  return parseJson<BenchmarkOperationResponse>(response);
}

export async function getBenchmarkStatus(): Promise<BenchmarkStatus> {
  const response = await benchmarkFetch("/api/benchmarks/evals/status");
  return parseJson<BenchmarkStatus>(response);
}

export type BenchmarkLogStream = "stdout" | "stderr" | "status" | "progress";

export interface BenchmarkLogEntry {
  stream: BenchmarkLogStream;
  line: string;
  ts: number | null;
}

export interface BenchmarkRunMetric {
  name: string;
  score: number;
  stderr?: string | null;
}

export interface BenchmarkRunSummary {
  id: string;
  task: string;
  model: string;
  metrics: BenchmarkRunMetric[];
  default_metric: string;
  n_samples: number;
  num_fewshot?: number | null;
  created_at: string;
  output_path: string;
}

export interface BenchmarkRunListResponse {
  runs: BenchmarkRunSummary[];
}

export interface BenchmarkSampleResult {
  doc_id: number;
  question: string;
  target: string;
  response?: string | null;
  raw_response?: string | null;
  correct: boolean;
  score?: number | null;
}

export interface BenchmarkRunDetail extends BenchmarkRunSummary {
  samples: BenchmarkSampleResult[];
  correct_count: number;
  total_count: number;
  /** Continuous per-sample metric (f1, mc2) or none (perplexity): correct_count is not accuracy. */
  partial_credit?: boolean;
}

export async function listBenchmarkRuns(): Promise<BenchmarkRunListResponse> {
  const response = await benchmarkFetch("/api/benchmarks/evals/runs");
  return parseJson<BenchmarkRunListResponse>(response);
}

export async function getBenchmarkRunDetail(runId: string): Promise<BenchmarkRunDetail> {
  const response = await benchmarkFetch(`/api/benchmarks/evals/runs/${encodeURIComponent(runId)}`);
  return parseJson<BenchmarkRunDetail>(response);
}

export async function deleteBenchmarkRun(runId: string): Promise<BenchmarkOperationResponse> {
  const response = await benchmarkFetch(`/api/benchmarks/evals/runs/${encodeURIComponent(runId)}`, {
    method: "DELETE",
  });
  return parseJson<BenchmarkOperationResponse>(response);
}

export async function exportBenchmarkRuns(runIds: string[]): Promise<void> {
  const response = await benchmarkFetch("/api/benchmarks/evals/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_ids: runIds }),
  });
  if (!response.ok) {
    throw new BenchmarkRequestError(await readError(response), response.status);
  }
  const blob = await response.blob();
  requireBenchmarkAccount();
  await downloadFile(blob, "benchmark-export.json", "application/json");
}

export interface BenchmarkGraphParams {
  runIds: string[];
  chartType: "bar" | "line" | "grouped_bar" | "radar";
  metric: string;
  width: number;
  height: number;
  theme: string;
}

export async function generateBenchmarkGraph(params: BenchmarkGraphParams): Promise<Blob> {
  const response = await benchmarkFetch("/api/benchmarks/evals/graph", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      run_ids: params.runIds,
      chart_type: params.chartType,
      metric: params.metric,
      width: params.width,
      height: params.height,
      theme: params.theme,
    }),
  });
  if (!response.ok) {
    throw new BenchmarkRequestError(await readError(response), response.status);
  }
  const blob = await response.blob();
  requireBenchmarkAccount();
  return blob;
}

export type BenchmarkLogEventName = "log" | "heartbeat" | "error";

export interface BenchmarkLogEvent {
  event: BenchmarkLogEventName;
  id: number | null;
  entry?: BenchmarkLogEntry;
  error?: string;
  /** The backend's run-active flag, on `heartbeat` events. */
  active?: boolean;
}

export async function streamBenchmarkLogs(options: {
  signal: AbortSignal;
  since?: number | null;
  onOpen?: () => void;
  onEvent: (event: BenchmarkLogEvent) => void;
}): Promise<void> {
  const headers = new Headers();
  if (typeof options.since === "number") {
    headers.set("Last-Event-ID", String(options.since));
  }

  const url =
    typeof options.since === "number"
      ? `/api/benchmarks/evals/logs/stream?since=${options.since}`
      : "/api/benchmarks/evals/logs/stream";

  const response = await benchmarkFetch(url, {
    method: "GET",
    headers,
    signal: options.signal,
  });

  if (!response.ok) {
    throw new Error(await readError(response));
  }
  if (!response.body) {
    throw new Error("Benchmark log stream unavailable");
  }

  options.onOpen?.();

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      requireBenchmarkAccount();
      if (done) return;

      buffer += decoder.decode(value, { stream: true });

      let separatorIndex = buffer.search(/\r?\n\r?\n/);
      while (separatorIndex >= 0) {
        const rawEvent = buffer.slice(0, separatorIndex);
        const separatorLength = buffer[separatorIndex] === "\r" ? 4 : 2;
        buffer = buffer.slice(separatorIndex + separatorLength);

        if (rawEvent.startsWith("retry:") || rawEvent.startsWith(":")) {
          separatorIndex = buffer.search(/\r?\n\r?\n/);
          continue;
        }

        const parsed = parseSseMessage(rawEvent);
        if (!parsed) {
          separatorIndex = buffer.search(/\r?\n\r?\n/);
          continue;
        }

        try {
          if (parsed.event === "log") {
            const payload = JSON.parse(parsed.data) as {
              stream?: BenchmarkLogStream;
              line?: string;
              ts?: number | null;
            };
            options.onEvent({
              event: "log",
              id: parsed.id,
              entry: {
                stream: payload.stream ?? "stdout",
                line: payload.line ?? "",
                ts: payload.ts ?? null,
              },
            });
          } else if (parsed.event === "heartbeat") {
            let active: boolean | undefined;
            try {
              const payload = JSON.parse(parsed.data) as { active?: boolean };
              if (typeof payload.active === "boolean") active = payload.active;
            } catch {
              // no active flag
            }
            options.onEvent({ event: "heartbeat", id: parsed.id, active });
          } else if (parsed.event === "progress") {
            // Unsequenced; the store reads it as a "progress" entry and keeps it out of the log.
            options.onEvent({
              event: "log",
              id: null,
              entry: {
                stream: "progress",
                line: parsed.data,
                ts: null,
              },
            });
          } else if (parsed.event === "error") {
            let errorMessage = "Benchmark log stream error";
            try {
              const payload = JSON.parse(parsed.data) as { error?: string };
              if (payload.error) errorMessage = payload.error;
            } catch {
            }
            options.onEvent({
              event: "error",
              id: parsed.id,
              error: errorMessage,
            });
          }
        } catch (err) {
          if (isAbortError(err)) return;
        }

        separatorIndex = buffer.search(/\r?\n\r?\n/);
      }
    }
  } catch (err) {
    if (isAbortError(err)) return;
    throw err;
  } finally {
    try {
      await reader.cancel();
    } catch {
      // already closed
    }
  }
}
