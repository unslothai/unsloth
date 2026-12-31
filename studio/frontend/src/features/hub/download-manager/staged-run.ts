// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { JobListeners } from "./download-manager-types";
import type { DownloadStartOutcome } from "./transport-conflict";

export const STAGED_PARALLEL = 3;

interface StagedFiles {
  repoId: string;
  files: string[];
  ggufVariant?: string | null;
}

export function stagedEntryKey(entry: StagedFiles): string {
  return entry.ggufVariant
    ? `${entry.repoId}|${entry.ggufVariant}`
    : `${entry.repoId}|${[...entry.files].sort().join(",")}`;
}

export type StagedFailure = Exclude<DownloadStartOutcome, "started"> | "failed" | "cancelled";

export interface StagedRunHooks<T> {
  start: (entry: T, first: boolean) => Promise<DownloadStartOutcome>;
  /** Stops the entry's job if a plan of this page started it. */
  cancel: (entry: T) => void;
  /** Another job holds the entry's place, so the entry waits. */
  isBlocked: (entry: T) => boolean;
  subscribe: (entry: T, handlers: JobListeners) => () => void;
  onDone: (entry: T) => void;
  onStopped: (reason: StagedFailure) => void;
}

/** One staged plan: starts entries, and ends as a whole when one of them fails or is cancelled. */
export class StagedRun<T extends StagedFiles> {
  private readonly hooks: StagedRunHooks<T>;
  private readonly flights = new Map<string, { entry: T; stop: () => void; cancel: boolean }>();
  private started = false;
  private cancelled = false;

  constructor(hooks: StagedRunHooks<T>) {
    this.hooks = hooks;
  }

  /** Starts what fits. A repo runs one job at a time, so its next entry waits. */
  advance(queue: readonly T[], limit: number): void {
    if (this.cancelled) return;
    const repos = new Set([...this.flights.values()].map(({ entry }) => entry.repoId));
    for (const entry of queue) {
      if (this.flights.size >= Math.max(1, limit)) return;
      if (repos.has(entry.repoId)) continue;
      repos.add(entry.repoId);
      if (!this.hooks.isBlocked(entry)) this.begin(entry);
    }
  }

  close(): void {
    for (const flight of this.flights.values()) flight.stop();
    this.flights.clear();
  }

  cancel(cancelledKey?: string): void {
    this.cancelled = true;
    const pending: T[] = [];
    for (const [key, flight] of this.flights) {
      if (key === cancelledKey) continue;
      flight.cancel = true;
      pending.push(flight.entry);
    }
    this.close();
    for (const entry of pending) this.hooks.cancel(entry);
  }

  private begin(entry: T): void {
    const key = stagedEntryKey(entry);
    const settled = () => this.flights.get(key) !== flight;
    // Listen before the request, so an immediate cancel hits this plan.
    const flight = {
      entry,
      cancel: false,
      stop: this.hooks.subscribe(entry, {
        onComplete: () => {
          if (settled()) return;
          flight.stop();
          this.flights.delete(key);
          this.hooks.onDone(entry);
        },
        onError: () => {
          if (!settled()) this.end("failed");
        },
        onCancelled: () => {
          if (!settled()) this.end("cancelled", key);
        },
      }),
    };
    this.flights.set(key, flight);
    const first = !this.started;
    this.started = true;
    void this.hooks.start(entry, first).then((outcome) => {
      // A cancel during the preflight had no job to stop yet.
      if (flight.cancel && outcome === "started") this.hooks.cancel(entry);
      if (outcome !== "started" && !settled()) this.end(outcome);
    });
  }

  private end(reason: StagedFailure, cancelledKey?: string): void {
    if (reason === "cancelled") this.cancel(cancelledKey);
    else this.close();
    this.hooks.onStopped(reason);
  }
}
