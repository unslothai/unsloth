// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The runner lives here, not in the page, so a sweep keeps going while the user is in chat.

import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { benchmarkStorage } from "../lib/benchmark-account";
import { useBenchmarkRuntimeStore } from "@/features/benchmark/stores/benchmark-runtime-store";
import { AUTH_SESSION_ENDING_EVENT } from "@/features/auth";
import { toast } from "@/lib/toast";
import { applyVariantToChat } from "../api/apply-to-chat";
import { BenchSetupError, runBenchmark } from "../api/bench-runner";
import {
  type BenchRunSummary,
  BenchLeaseHeldError,
  deleteBenchRun,
  getBenchRun,
  listBenchRuns,
  releaseBenchLease,
  saveBenchRun,
  takeBenchLease,
} from "../api/bench-runs-api";
import {
  type BenchConfig,
  type BenchRun,
  type SweepKind,
  type Variant,
  aggregate,
  type ModelShape,
  defaultBaseline,
  sweepVariants,
  simplestTied,
} from "../lib/bench-math";

export type BenchKind = "sweep" | "tune";

export function presetConfig(
  sweep: SweepKind,
  maxContext?: number | null,
  shape?: ModelShape | null,
): Pick<BenchConfig, "sweep" | "variants" | "baseline"> {
  const variants = sweepVariants(sweep, maxContext, shape);
  return { sweep, variants, baseline: defaultBaseline(variants) };
}

export const DEFAULT_CONFIG: BenchConfig = {
  ...presetConfig("spec"),
  promptSet: "session",
  customPrompt: "",
  rotatePrompts: true,
  maxTokens: 256,
  warmup: 1,
  repetitions: 3,
  temperature: 0.7,
  seed: 3407,
  restoreAfter: true,
};

interface LiveRun {
  run: BenchRun;
  progress: string;
}

interface BenchmarksState {
  config: BenchConfig;
  disabled: string[];
  runs: BenchRunSummary[];
  runsLoaded: boolean;
  loaded: Record<string, BenchRun>;
  selectedRunId: string | null;
  live: LiveRun | null;
  error: string | null;
  /** The run whose winner is being handed to chat, while the reload is in flight. */
  applying: string | null;
  setConfig: (patch: Partial<BenchConfig>) => void;
  chooseKind: (kind: BenchKind) => void;
  choosePreset: (
    sweep: SweepKind,
    maxContext?: number | null,
    shape?: ModelShape | null,
  ) => void;
  applyToChat: (run: BenchRun) => Promise<void>;
  toggleVariant: (label: string) => void;
  refreshRuns: () => Promise<void>;
  selectRun: (id: string | null) => Promise<void>;
  deleteRun: (id: string) => Promise<void>;
  start: () => Promise<void>;
  cancel: () => void;
}

let controller: AbortController | null = null;
// Set before the lease round trip, so a second Run click in it doesn't race for its own lease.
let starting = false;
// Only the latest list request may publish, minus rows deleted since it started.
let pendingList: Set<string> | null = null;
// A failed final save leaves the only complete copy in this tab for export.
const unsaved = new WeakSet<BenchRun>();

/** Saves collapse to one in flight plus one pending, so a fast sweep never queues a save per token. */
function makeSaver(holder: string): {
  save: (run: BenchRun) => void;
  drain: () => Promise<void>;
} {
  let inFlight: Promise<void> | null = null;
  let pending: BenchRun | null = null;
  const flush = async (): Promise<void> => {
    while (pending) {
      const next = pending;
      pending = null;
      try {
        await saveBenchRun(next, holder);
      } catch {
        // The final save reports; a missed mid-run save is caught by the next one.
      }
    }
  };
  const save = (run: BenchRun): void => {
    pending = run;
    if (!inFlight) inFlight = flush().finally(() => (inFlight = null));
  };
  return { save, drain: () => inFlight ?? Promise.resolve() };
}

export const useBenchmarksStore = create<BenchmarksState>()(
  persist(
    (set, get) => ({
      config: DEFAULT_CONFIG,
      disabled: [],
      runs: [],
      runsLoaded: false,
      loaded: {},
      selectedRunId: null,
      live: null,
      error: null,
      applying: null,
      setConfig: (patch) => set((s) => ({ config: { ...s.config, ...patch } })),
      chooseKind: (kind) => {
        const { config, choosePreset } = get();
        if (kind === "tune" && config.sweep !== "tune") choosePreset("tune");
        if (kind === "sweep" && config.sweep === "tune") choosePreset("spec");
      },
      choosePreset: (sweep, maxContext, shape) =>
        set((s) => ({
          config: { ...s.config, ...presetConfig(sweep, maxContext, shape) },
          disabled: [],
        })),
      applyToChat: async (run) => {
        // A row that errored mid-run keeps a partial sample in aggregate, so only "done" rows count.
        const done = new Set(
          run.outcomes.filter((o) => o.state === "done").map((o) => o.label),
        );
        const verdict = simplestTied(
          aggregate(run.results, run.config.variants, null).filter((r) =>
            done.has(r.label),
          ),
          run.config.variants,
        );
        const variant =
          verdict &&
          run.config.variants.find((v) => v.label === verdict.pick.label);
        if (!variant) return;
        set({ applying: run.id, error: null });
        try {
          await applyVariantToChat(variant, run.model, run.ggufVariant);
        } catch (err) {
          set({
            error: `Could not apply to chat: ${err instanceof Error ? err.message : String(err)}`,
          });
        } finally {
          set({ applying: null });
        }
      },
      toggleVariant: (label) =>
        set((s) => ({
          disabled: s.disabled.includes(label)
            ? s.disabled.filter((x) => x !== label)
            : [...s.disabled, label],
        })),
      refreshRuns: async () => {
        const deleted = new Set<string>();
        pendingList = deleted;
        try {
          const runs = await listBenchRuns();
          if (pendingList !== deleted) return;
          const visible = runs.filter((r) => !deleted.has(r.id));
          const ids = new Set(visible.map((r) => r.id));
          set((s) => {
            // Another tab may have finished a partial run or deleted it.
            const loaded = { ...s.loaded };
            for (const [id, run] of Object.entries(loaded)) {
              if ((!ids.has(id) || !run.finishedAt) && !unsaved.has(run)) delete loaded[id];
            }
            const id = s.selectedRunId;
            return {
              runs: visible, runsLoaded: true, loaded,
              selectedRunId: id && (ids.has(id) || loaded[id]) ? id : null,
            };
          });
        } catch (err) {
          if (pendingList !== deleted) return;
          set({
            runsLoaded: true,
            error: err instanceof Error ? err.message : String(err),
          });
        } finally {
          if (pendingList === deleted) pendingList = null;
        }
      },
      selectRun: async (id) => {
        set({ selectedRunId: id });
        if (!id || get().loaded[id]) return;
        const summary = get().runs.find((r) => r.id === id);
        if (!summary) return;
        try {
          const run = await getBenchRun(id);
          if (!get().runs.includes(summary)) return;
          set((s) => ({ loaded: { ...s.loaded, [id]: run } }));
        } catch (err) {
          if (!get().runs.includes(summary)) return;
          set({ error: err instanceof Error ? err.message : String(err) });
        }
      },
      deleteRun: async (id) => {
        const target = get().runs.find((r) => r.id === id);
        if (!target) return;
        set({ error: null });
        let error: string | null = null;
        try {
          await deleteBenchRun(id);
        } catch (err) {
          error = err instanceof Error ? err.message : String(err);
        }
        // History may have been reset or refreshed during the request.
        if (!get().runs.some((r) => r.id === id && r.createdAt === target.createdAt)) return;
        if (error !== null) {
          set({ error });
          return;
        }
        pendingList?.add(id);
        set((s) => {
          const loaded = { ...s.loaded };
          delete loaded[id];
          return {
            runs: s.runs.filter((r) => r.id !== id),
            loaded,
            selectedRunId: s.selectedRunId === id ? null : s.selectedRunId,
          };
        });
      },
      start: async () => {
        if (get().live || starting) return;
        // Each row reloads the model under a running eval and would skew both.
        const evals = useBenchmarkRuntimeStore.getState();
        if (evals.isRunning || evals.backendActive) {
          set({ error: "An eval is running. Stop it or let it finish first." });
          return;
        }
        const { config, disabled } = get();
        const variants: Variant[] = config.variants.filter(
          (v) => !disabled.includes(v.label),
        );
        if (variants.length === 0) {
          set({ error: "Switch on at least one setting to run." });
          return;
        }
        const holder = `sweep-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
        starting = true;
        try {
          await takeBenchLease(holder);
        } catch (err) {
          set({ error: err instanceof Error ? err.message : String(err) });
          return;
        } finally {
          starting = false;
        }
        // Another runner's lease stops this run, checked so a late renewal can't stop the next one.
        let leaseLost: string | null = null;
        const runController = new AbortController();
        const renewals = new Set<Promise<unknown>>();
        const renew = window.setInterval(() => {
          const renewal: Promise<unknown> = takeBenchLease(holder, true)
            .catch((err) => {
              if (!(err instanceof BenchLeaseHeldError) || leaseLost) return;
              if (controller !== runController) return;
              leaseLost = `This run stopped: ${err.message}`;
              runController.abort();
            })
            .finally(() => renewals.delete(renewal));
          renewals.add(renewal);
        }, 15_000);
        // Or a reloaded page could not load a model or run again until the lease expired.
        let restoringOnClose = () => false;
        const onPageHide = () => {
          if (!restoringOnClose()) void releaseBenchLease(holder);
        };
        window.addEventListener("pagehide", onPageHide);
        // Signed out, the restore would be refused and chat left on a row's settings.
        const onSignOut = (event: Event) => {
          event.preventDefault();
          get().cancel();
          toast.info("Stopping the benchmark and restoring your settings. Log out again once it finishes.");
        };
        window.addEventListener(AUTH_SESSION_ENDING_EVENT, onSignOut);
        const effective: BenchConfig = {
          ...config,
          variants,
          baseline:
            config.baseline && variants.some((v) => v.label === config.baseline)
              ? config.baseline
              : null,
        };
        controller = runController;
        const placeholder: BenchRun = {
          id: "pending",
          createdAt: Date.now(),
          finishedAt: null,
          model: "",
          ggufVariant: null,
          kv: null,
          context: null,
          config: effective,
          meta: {},
          outcomes: variants.map((v) => ({ label: v.label, state: "queued" })),
          results: [],
        };
        set({
          live: { run: placeholder, progress: "Reading the loaded model" },
          error: null,
        });
        const save = makeSaver(holder);
        const patchLive = (
          fn: (run: BenchRun) => BenchRun,
          progress?: string,
        ) =>
          set((s) => {
            if (!s.live) return s;
            const run = fn(s.live.run);
            if (run.id !== "pending" && run.results.length) save.save(run);
            return { live: { run, progress: progress ?? s.live.progress } };
          });
        try {
          const measured = await runBenchmark(
            effective,
            {
              // Copied: the runner keeps pushing into its own array and also emits onResult.
              onCloseHandled: (restoring) => {
                // Run after the restore decision. Two keepalives can arrive in either order.
                restoringOnClose = restoring;
                window.removeEventListener("pagehide", onPageHide);
                window.addEventListener("pagehide", onPageHide);
              },
              onStart: (run) => patchLive(() => ({ ...run, results: [...run.results] })),
              onOutcome: (o) =>
                patchLive((r) => ({
                  ...r,
                  outcomes: r.outcomes.map((x) =>
                    x.label === o.label ? o : x,
                  ),
                })),
              onResult: (res) =>
                patchLive((r) => ({ ...r, results: [...r.results, res] })),
              onProgress: (text) => patchLive((r) => r, text),
              onRestoreError: (message) =>
                set({
                  error: `The run finished but your chat model could not be restored: ${message}`,
                }),
              ownsServer: () => leaseLost === null,
              leaseHolder: holder,
            },
            runController.signal,
          );
          const outside = leaseLost
            ? 0
            : await takeBenchLease(holder, true).catch(() => 0);
          const run: BenchRun = outside
            ? { ...measured, meta: { ...measured.meta, outsideRequests: outside } }
            : measured;
          // Failure and skip reasons are worth keeping in History; a bare cancel is not.
          const worthSaving =
            run.results.length > 0 ||
            run.outcomes.some(
              (o) => o.state === "error" || o.state === "skipped",
            );
          if (worthSaving) {
            let saved = run;
            try {
              // Queued saves first: every PUT replaces all rows, so a late partial must not land after this.
              await save.drain();
              saved = await saveBenchRun(run, holder);
            } catch (err) {
              unsaved.add(run);
              set({
                error: `The run finished but could not be saved: ${err instanceof Error ? err.message : String(err)}`,
              });
            }
            set((s) => ({
              live: null,
              loaded: { ...s.loaded, [saved.id]: saved },
              selectedRunId: saved.id,
            }));
            await get().refreshRuns();
          } else {
            set({ live: null });
          }
        } catch (err) {
          set({
            live: null,
            error:
              err instanceof BenchSetupError || err instanceof Error
                ? err.message
                : String(err),
          });
        } finally {
          controller = null;
          window.clearInterval(renew);
          window.removeEventListener("pagehide", onPageHide);
          window.removeEventListener(AUTH_SESSION_ENDING_EVENT, onSignOut);
          if (leaseLost) set({ error: leaseLost });
          // A renewal still on its way would take the lease again after the release.
          void Promise.all(renewals).then(() => releaseBenchLease(holder));
        }
      },
      cancel: () => {
        controller?.abort();
        set((s) =>
          s.live
            ? {
                live: {
                  ...s.live,
                  progress: "Stopping after the current step",
                },
              }
            : s,
        );
      },
    }),
    {
      name: "unsloth_benchmarks",
      storage: createJSONStorage(() => benchmarkStorage),
      version: 2,
      partialize: (s) => ({ config: s.config, disabled: s.disabled }),
      merge: (persisted, current) => {
        const saved = (persisted ?? {}) as Partial<BenchmarksState>;
        return {
          ...current,
          config: { ...DEFAULT_CONFIG, ...(saved.config ?? {}) },
          disabled: Array.isArray(saved.disabled) ? saved.disabled : [],
        };
      },
    },
  ),
);
