// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The server owns the run, from unloading chat's model to loading it back. This is the tab's
// view of it, so closing the tab changes nothing.

import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { benchmarkAccountActive, benchmarkStorage } from "../lib/benchmark-account";
import {
  type LlamaBenchConfig,
  type LlamaBenchJob,
  type SavedLlamaBenchRun,
  cancelLlamaBench,
  deleteLlamaBenchRun,
  getLlamaBenchStatus,
  listLlamaBenchRuns,
  startLlamaBench,
} from "./llama-bench-api";

const DEFAULT_LLAMA_BENCH: LlamaBenchConfig = {
  prompt_tokens: [512],
  gen_tokens: [128],
  depths: [0],
  repetitions: 5,
  flash_attn: "auto",
};

interface LlamaBenchState {
  config: LlamaBenchConfig;
  available: boolean | null;
  /** The GGUF chat has loaded, which a run without a pick measures. */
  loaded: string | null;
  restores: boolean;
  /** The server's current or last run. */
  job: LlamaBenchJob | null;
  starting: boolean;
  stoppingId: string | null;
  error: string | null;
  deleteError: string | null;
  /** The last finished run whose outcome this browser has shown, so each is reported once. */
  reportedId: string | null;
  runs: SavedLlamaBenchRun[];
  shownId: string | null;
  setConfig: (patch: Partial<LlamaBenchConfig>) => void;
  /** Reads the server's state; the tab calls it every second while a run is going. */
  refresh: () => Promise<void>;
  /** Resolves to whether the list could be read. */
  loadRuns: () => Promise<boolean>;
  start: (pick: { model: string; variant: string | null } | null) => Promise<void>;
  cancel: (id: string) => Promise<void>;
  show: (id: string | null) => void;
  remove: (id: string) => Promise<void>;
}

export const isRunning = (s: Pick<LlamaBenchState, "job" | "starting">) =>
  s.starting || s.job?.status === "running";

// Apply successful polls in order, without starving slow polls when a newer read fails.
let nextStatus = 0;
let appliedStatus = 0;
let nextList = 0;
let appliedList = 0;

export const useLlamaBenchStore = create<LlamaBenchState>()(
  persist(
    (set, get) => ({
      config: DEFAULT_LLAMA_BENCH,
      available: null,
      loaded: null,
      restores: true,
      job: null,
      starting: false,
      stoppingId: null,
      error: null,
      deleteError: null,
      reportedId: null,
      runs: [],
      shownId: null,
      setConfig: (patch) => set({ config: { ...get().config, ...patch } }),
      refresh: async () => {
        const order = ++nextStatus;
        const status = await getLlamaBenchStatus().catch(() => null);
        // A failed read says nothing about the run, so the last known state stays.
        if (!status || order < appliedStatus || !benchmarkAccountActive()) return;
        appliedStatus = order;
        const job = status.job;
        set({
          available: status.available,
          loaded: status.model,
          restores: status.restores,
          job,
          ...(job?.status === "running" && job.id !== get().job?.id
            ? { error: null }
            : {}),
        });
        // Also a run that ended while this page was closed.
        if (!job || job.status === "running" || job.id === get().reportedId)
          return;
        const failed =
          job.status === "error" ? (job.error ?? "llama-bench failed") : null;
        set({ error: [failed, job.notice].filter(Boolean).join(" ") || null });
        // Its rows show from the saved list from now on, so a failed read is retried next time.
        if ((await get().loadRuns()) && get().job?.id === job.id && benchmarkAccountActive())
          set({ reportedId: job.id });
      },
      loadRuns: async () => {
        const order = ++nextList;
        const runs = await listLlamaBenchRuns().catch(() => null);
        if (!runs || order < appliedList || !benchmarkAccountActive()) return false;
        appliedList = order;
        const { shownId } = get();
        set({ runs, shownId: runs.some((r) => r.id === shownId) ? shownId : null });
        return true;
      },
      start: async (pick) => {
        if (!benchmarkAccountActive() || isRunning(get())) return;
        set({ starting: true, error: null, shownId: null });
        try {
          const job = await startLlamaBench(get().config, pick);
          if (benchmarkAccountActive()) {
            appliedStatus = ++nextStatus;
            set({ job });
          }
        } catch (err) {
          if (!benchmarkAccountActive()) return;
          // The answer can be lost after the server took the run, so look before reporting.
          await get().refresh();
          if (benchmarkAccountActive() && get().job?.status !== "running")
            set({ error: err instanceof Error ? err.message : String(err) });
        } finally {
          set({ starting: false });
        }
      },
      cancel: async (id) => {
        const { job, stoppingId } = get();
        if (!benchmarkAccountActive() || job?.id !== id || job.status !== "running" || stoppingId === id)
          return;
        // Keep Stop disabled for this job until the server confirms it ended.
        set({ stoppingId: id, error: null });
        try {
          await cancelLlamaBench(id);
        } catch (err) {
          const current = get().job;
          if (!benchmarkAccountActive() || current?.id !== id || current.status !== "running")
            return;
          set({
            stoppingId: null,
            error: `Could not stop llama-bench. ${err instanceof Error ? err.message : String(err)}`,
          });
        }
      },
      show: (id) => set({ shownId: id }),
      remove: async (id) => {
        try {
          await deleteLlamaBenchRun(id);
        } catch (err) {
          if (benchmarkAccountActive() && get().runs.some((run) => run.id === id))
            set({ deleteError: err instanceof Error ? err.message : String(err) });
          return;
        }
        if (!benchmarkAccountActive()) return;
        appliedList = ++nextList;
        set({
          deleteError: null,
          runs: get().runs.filter((r) => r.id !== id),
          shownId: get().shownId === id ? null : get().shownId,
        });
      },
    }),
    {
      name: "unsloth_llama_bench",
      storage: createJSONStorage(() => benchmarkStorage),
      partialize: (s) => ({ config: s.config, reportedId: s.reportedId }),
    },
  ),
);
