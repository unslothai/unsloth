// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Runs live in studio.db beside chats and training runs, through /api/benchmarks.

import { authFetch } from "@/features/auth";
import type { BenchRun } from "../lib/bench-math";

/** A run as the list returns it: everything but the measurements. */
export type BenchRunSummary = Omit<BenchRun, "results"> & {
  resultCount: number;
  /** Mean measured tok/s per row, so the history can show what won without the results. */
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
  const res = await authFetch("/api/benchmarks/runs", { signal });
  return (
    await parse<{ runs: BenchRunSummary[] }>(res, "Listing benchmark runs")
  ).runs;
}

export async function getBenchRun(
  id: string,
  signal?: AbortSignal,
): Promise<BenchRun> {
  const res = await authFetch(
    `/api/benchmarks/runs/${encodeURIComponent(id)}`,
    { signal },
  );
  return parse<BenchRun>(res, "Reading the benchmark run");
}

export async function saveBenchRun(run: BenchRun): Promise<BenchRun> {
  const res = await authFetch(
    `/api/benchmarks/runs/${encodeURIComponent(run.id)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind: "sweep", sweep: run.config.sweep, ...run }),
    },
  );
  return parse<BenchRun>(res, "Saving the benchmark run");
}

export async function deleteBenchRun(id: string): Promise<void> {
  const res = await authFetch(
    `/api/benchmarks/runs/${encodeURIComponent(id)}`,
    { method: "DELETE" },
  );
  if (!res.ok && res.status !== 404)
    throw new Error(`Deleting the benchmark run failed (${res.status})`);
}

/** Another runner holds the lease: renewing a held one means this run lost the server. */
export class BenchLeaseHeldError extends Error {}

/** Claim the GPU for a run. Resolves to the outside generations counted so far; rejects with
 * BenchLeaseHeldError when a run in another tab or on another device holds it. */
export async function takeBenchLease(
  holder: string,
  kind: "sweep" | "llama-bench" | "evals" = "sweep",
): Promise<number> {
  const res = await authFetch("/api/benchmarks/lease", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ holder, kind }),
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
  await authFetch(
    `/api/benchmarks/lease?holder=${encodeURIComponent(holder)}`,
    // Also sent by a closing tab, which only a keepalive request outlives.
    { method: "DELETE", keepalive: true },
  ).catch(() => undefined);
}
