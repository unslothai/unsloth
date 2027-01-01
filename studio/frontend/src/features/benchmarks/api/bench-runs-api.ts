// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Runs live in studio.db beside chats and training runs, through /api/benchmarks.

import { benchmarkFetch } from "../lib/benchmark-account";
import type { BenchRun } from "../lib/bench-math";

export type BenchRunSummary = Omit<BenchRun, "results"> & {
  resultCount: number;
  rowMeans?: Record<string, number>;
  /** Each row's slowest and fastest measured rep, so a tie reads as one. */
  rowRanges?: Record<string, [number, number]>;
};

async function parse<T>(res: Response, what: string): Promise<T> {
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(
      `${what} failed (${res.status})${text ? `: ${text.slice(0, 200)}` : ""}`,
    );
  }
  return (await res.json()) as T;
}

export async function listBenchRuns(
  signal?: AbortSignal,
): Promise<BenchRunSummary[]> {
  const res = await benchmarkFetch("/api/benchmarks/runs", { signal });
  return (
    await parse<{ runs: BenchRunSummary[] }>(res, "Listing benchmark runs")
  ).runs;
}

export async function getBenchRun(
  id: string,
  signal?: AbortSignal,
): Promise<BenchRun> {
  const res = await benchmarkFetch(
    `/api/benchmarks/runs/${encodeURIComponent(id)}`,
    { signal },
  );
  return parse<BenchRun>(res, "Reading the benchmark run");
}

export async function saveBenchRun(run: BenchRun, holder: string): Promise<BenchRun> {
  const res = await benchmarkFetch(
    `/api/benchmarks/runs/${encodeURIComponent(run.id)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json", "X-Unsloth-Bench-Lease": holder },
      body: JSON.stringify({ kind: "sweep", sweep: run.config.sweep, ...run }),
    },
  );
  return parse<BenchRun>(res, "Saving the benchmark run");
}

export async function deleteBenchRun(id: string): Promise<void> {
  const res = await benchmarkFetch(
    `/api/benchmarks/runs/${encodeURIComponent(id)}`,
    { method: "DELETE" },
  );
  if (res.status === 409)
    throw new Error("This benchmark is still running. Stop it or let it finish, then delete it.");
  if (!res.ok && res.status !== 404)
    throw new Error(`Deleting the benchmark run failed (${res.status})`);
}

/** Another runner holds the lease: renewing a held one means this run lost the server. */
export class BenchLeaseHeldError extends Error {}

/** Claim the GPU for a run. Resolves to the outside generations counted so far; rejects with
 * BenchLeaseHeldError when a run in another tab or on another device holds it. `renew` also rejects
 * when the lease lapsed and another load ran meanwhile. */
export async function takeBenchLease(
  holder: string,
  renew = false,
  kind: "sweep" | "llama-bench" | "evals" = "sweep",
): Promise<number> {
  const res = await benchmarkFetch("/api/benchmarks/lease", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ holder, kind, renew }),
  });
  if (res.status === 409) {
    const body = await res.json().catch(() => null);
    throw new BenchLeaseHeldError(
      body?.detail?.message ?? "Another benchmark is already running.",
    );
  }
  if (!res.ok) throw new Error(`Starting the run failed (${res.status})`);
  const body = await res.json().catch(() => null);
  return typeof body?.outside === "number" ? body.outside : 0;
}

export async function releaseBenchLease(holder: string): Promise<void> {
  await benchmarkFetch(
    `/api/benchmarks/lease?holder=${encodeURIComponent(holder)}`,
    // Also sent by a closing tab, which only a keepalive request outlives.
    { method: "DELETE", keepalive: true },
  ).catch(() => undefined);
}
