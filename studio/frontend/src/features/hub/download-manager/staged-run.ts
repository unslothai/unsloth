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

/** The entries that download now. A repo runs one job at a time, so its next entry waits. */
export function stagedEntriesInFlight<T extends StagedFiles>(
  queue: readonly T[],
  limit: number,
): T[] {
  const repos = new Set<string>();
  return queue
    .filter(({ repoId }) => !repos.has(repoId) && Boolean(repos.add(repoId)))
    .slice(0, Math.max(1, limit));
}

export type StagedFailure = Exclude<DownloadStartOutcome, "started"> | "failed" | "cancelled";

export interface StagedRunHooks<T> {
  start: (entry: T, first: boolean) => Promise<DownloadStartOutcome>;
  cancel: (entry: T) => void;
  isRunning: (entry: T) => boolean;
  subscribe: (entry: T, handlers: JobListeners) => () => void;
  onDone: (entry: T) => void;
  onStopped: (reason: StagedFailure) => void;
}

/** One staged plan: starts entries, and ends as a whole when one of them fails or is cancelled. */
export class StagedRun<T extends StagedFiles> {
  private readonly hooks: StagedRunHooks<T>;
  private readonly flights = new Map<string, { entry: T; attached: boolean; stop: () => void }>();
  private started = false;
  private cancelled = false;

  constructor(hooks: StagedRunHooks<T>) {
    this.hooks = hooks;
  }

  advance(entries: readonly T[]): void {
    for (const entry of entries) this.begin(entry);
  }

  /** Stops listening. Downloads go on, unless the plan was cancelled. */
  close(): void {
    for (const flight of this.flights.values()) flight.stop();
    this.flights.clear();
  }

  private begin(entry: T): void {
    const key = stagedEntryKey(entry);
    if (this.cancelled || this.flights.has(key)) return;
    const settled = () => this.flights.get(key) !== flight;
    // Listen before the request, so an immediate cancel hits this plan.
    const flight = {
      entry,
      attached: this.hooks.isRunning(entry),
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
      if (this.cancelled && !flight.attached && outcome === "started") this.hooks.cancel(entry);
      if (outcome !== "started" && !settled()) this.end(outcome);
    });
  }

  private end(reason: StagedFailure, cancelledKey?: string): void {
    const others = [...this.flights].filter(([key]) => key !== cancelledKey);
    this.close();
    if (reason === "cancelled") {
      this.cancelled = true;
      for (const [, { entry, attached }] of others) if (!attached) this.hooks.cancel(entry);
    }
    this.hooks.onStopped(reason);
  }
}
