// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Saved runs as Train's history cards: what was swept, on what, what won and by how much.

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useLocale } from "@/i18n";
import { cn } from "@/lib/utils";
import { Delete02Icon, WorkHistoryIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useMemo, useState } from "react";
import type { BenchRunSummary } from "../api/bench-runs-api";
import {
  type Family,
  SWEEP_TITLE,
  bestOf,
  familyOf,
  ctxNote,
  speedupOver,
  tied,
  modelShort,
  ranToEnd,
} from "../lib/bench-math";
import { useBenchmarksStore } from "../stores/benchmarks-store";
import { ago } from "../lib/ago";
import { EmptyPanel } from "./bench-parts";
import { useFamilyColors } from "./family-colors";

const ALL = "\u0000all";

const BADGE = {
  done: "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-400",
  partial: "bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-400",
  running: "bg-blue-100 text-blue-700 dark:bg-blue-950 dark:text-blue-400",
};

interface Scored {
  label: string;
  family: Family;
  tps: number;
  isBase: boolean;
  mean: number;
  min: number;
  max: number;
}

function scoreRun(run: BenchRunSummary): {
  rows: Scored[];
  best: Scored | null;
  even: boolean;
  speedup: number | null;
} {
  const families = new Map(
    run.config.variants.map((v) => [v.label, familyOf(v.load)]),
  );
  const rows = Object.entries(run.rowMeans ?? {})
    .map(([label, tps]) => ({
      label,
      tps,
      mean: tps,
      // Older servers send no ranges; a zero-width one ties only within the margin.
      min: run.rowRanges?.[label]?.[0] ?? tps,
      max: run.rowRanges?.[label]?.[1] ?? tps,
      family: families.get(label) ?? ("other" as Family),
      isBase: label === run.config.baseline,
    }))
    .sort((a, b) => b.tps - a.tps);
  // Only a row that ran every rep can win; a partial one stays in `rows`, unranked.
  const done = new Set(
    run.outcomes.filter((o) => o.state === "done").map((o) => o.label),
  );
  const ranked = rows.filter((r) => done.has(r.label));
  const base = ranked.find((r) => r.isBase) ?? null;
  const challenger = ranked.find((r) => !r.isBase) ?? null;
  const best = bestOf(ranked, run.config)?.best ?? null;
  // As the run's own page: no ratio when the fastest challenger ties the baseline.
  const even = Boolean(challenger && base && tied(challenger, base));
  const speedup = speedupOver(best, challenger, base);
  return { rows, best, even, speedup };
}

/** Slim bars in rank order, so a run of two rows doesn't fill the card with two blocks. */
function MiniBars({ rows }: { rows: Scored[] }): ReactElement | null {
  const colors = useFamilyColors();
  if (rows.length < 2) return null;
  const top = Math.max(...rows.map((r) => r.tps));
  return (
    <span
      className="flex h-10 max-w-[45%] shrink-0 items-end gap-[3px]"
      aria-hidden={true}
    >
      {rows.slice(0, 16).map((r) => (
        <span
          key={r.label}
          className="w-1.5 min-w-[3px] rounded-t-[2px]"
          style={{
            height: `${Math.max(8, (r.tps / top) * 100)}%`,
            background: colors[r.family],
            opacity: r.isBase ? 0.45 : 1,
          }}
        />
      ))}
    </span>
  );
}

export function HistoryGrid({
  onOpen,
}: {
  onOpen: (id: string) => void;
}): ReactElement {
  const runs = useBenchmarksStore((s) => s.runs);
  const runsLoaded = useBenchmarksStore((s) => s.runsLoaded);
  const live = useBenchmarksStore((s) => s.live);
  const selectedRunId = useBenchmarksStore((s) => s.selectedRunId);
  const deleteRun = useBenchmarksStore((s) => s.deleteRun);
  const locale = useLocale();
  const [model, setModel] = useState(ALL);
  const [sweep, setSweep] = useState(ALL);
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);

  const models = useMemo(
    () => [...new Set(runs.map((r) => modelShort(r.model)))],
    [runs],
  );
  const sweeps = useMemo(
    () => [...new Set(runs.map((r) => r.config.sweep))],
    [runs],
  );
  // Deleting the last match can also hide the selector that would clear it.
  if (runsLoaded && model !== ALL && !models.includes(model)) setModel(ALL);
  if (runsLoaded && sweep !== ALL && !sweeps.some((s) => s === sweep)) setSweep(ALL);
  const shown = runs.filter(
    (r) =>
      (model === ALL || modelShort(r.model) === model) &&
      (sweep === ALL || r.config.sweep === sweep),
  );

  if (!runsLoaded) {
    return (
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3 4xl:grid-cols-4">
        {["a", "b", "c"].map((k) => (
          <div
            key={k}
            className="elevated-card h-40 animate-pulse bg-card"
          />
        ))}
      </div>
    );
  }
  if (runs.length === 0) {
    return (
      <EmptyPanel
        icon={WorkHistoryIcon}
        title="No saved runs yet"
        body="Every sweep is kept here as it runs, so you can come back to it or compare models later."
      />
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        {models.length > 1 && (
          <Select value={model} onValueChange={setModel}>
            <SelectTrigger className="h-9 w-auto min-w-[calc(180px*var(--ui-space-scale,1))]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>All models</SelectItem>
              {models.map((m) => (
                <SelectItem key={m} value={m}>
                  {m}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        )}
        {sweeps.length > 1 && (
          <Select value={sweep} onValueChange={setSweep}>
            <SelectTrigger className="h-9 w-auto min-w-[calc(180px*var(--ui-space-scale,1))]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL}>All sweeps</SelectItem>
              {sweeps.map((s) => (
                <SelectItem key={s} value={s}>
                  {SWEEP_TITLE[s]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        )}
        <span className="ml-auto text-ui-12 tabular-nums text-muted-foreground">
          {shown.length === runs.length
            ? `${runs.length} run${runs.length === 1 ? "" : "s"}`
            : `${shown.length} of ${runs.length} runs`}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3 4xl:grid-cols-4">
        {shown.map((run) => {
          const { rows, best, even, speedup } = scoreRun(run);
          const running = live?.run.id === run.id;
          const state = running
            ? "running"
            : run.finishedAt && ranToEnd(run)
              ? "done"
              : "partial";
          return (
            <div
              key={run.id}
              className={cn(
                "elevated-card group relative bg-card transition-colors hover:bg-accent/30",
                run.id === selectedRunId &&
                  "ring-2 ring-[color-mix(in_oklab,var(--foreground)_calc(25%*var(--contrast-edge-gain,1)),transparent)]",
              )}
            >
              <button
                type="button"
                onClick={() => onOpen(run.id)}
                className="flex h-full w-full flex-col justify-between gap-5 rounded-[inherit] p-4 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <span className="flex w-full items-start justify-between gap-3">
                  <span className="flex min-w-0 flex-col gap-0.5">
                    <span className="flex min-w-0 items-center gap-2">
                      <span className="truncate text-sm font-medium text-foreground">
                        {SWEEP_TITLE[run.config.sweep]}
                      </span>
                      {/* Finished is the normal case, so only the others carry a badge. */}
                      {state !== "done" && (
                        <span
                          className={cn(
                            "inline-flex shrink-0 items-center rounded-full px-2 py-0.5 text-ui-10 font-semibold",
                            BADGE[state],
                          )}
                        >
                          {state === "running" ? "Running" : run.finishedAt ? "Stopped early" : "Incomplete"}
                        </span>
                      )}
                    </span>
                    <span
                      className="truncate text-xs text-muted-foreground"
                      title={run.model}
                    >
                      {modelShort(run.model)}
                      {run.ggufVariant ? ` · ${run.ggufVariant}` : ""}
                    </span>
                    <span className="truncate text-xs text-muted-foreground/80">
                      {[run.kv && `KV ${run.kv}`, ctxNote(run), run.meta.gpu]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                  </span>
                  <span
                    className={cn(
                      "shrink-0 text-ui-11 leading-5 text-muted-foreground transition-opacity",
                      !running && "group-hover:opacity-0 pointer-coarse:pr-6",
                    )}
                    title={new Date(run.createdAt).toLocaleString()}
                  >
                    {ago(run.createdAt, locale)}
                  </span>
                </span>
                <span className="flex w-full items-end justify-between gap-4">
                  <span className="flex min-w-0 flex-col gap-0.5">
                    {best ? (
                      <>
                        <span className="flex items-baseline gap-1">
                          <span className="font-heading text-ui-21 font-semibold leading-tight tracking-[-0.02em] tabular-nums text-foreground">
                            {best.tps.toFixed(best.tps >= 100 ? 0 : 1)}
                          </span>
                          <span className="text-ui-12 text-muted-foreground">
                            tok/s
                          </span>
                        </span>
                        <span
                          className="truncate text-ui-11p5 text-muted-foreground"
                          title={best.label}
                        >
                          {best.label}
                          {even
                            ? " · even"
                            : best.isBase || speedup === null || speedup <= 1
                              ? ""
                              : ` · ${speedup.toFixed(2)}×`}
                        </span>
                      </>
                    ) : (
                      <span className="text-ui-12 text-muted-foreground">
                        Nothing measured
                      </span>
                    )}
                  </span>
                  <MiniBars rows={rows} />
                </span>
              </button>
              {!running && (
                <button
                  type="button"
                  className="absolute right-3 top-3 z-10 rounded-full p-1.5 text-muted-foreground/70 opacity-0 transition-opacity hover:bg-destructive/10 hover:text-destructive group-hover:opacity-100 focus-visible:opacity-100 pointer-coarse:opacity-100"
                  aria-label="Delete this run"
                  onClick={() => setDeleteTarget(run.id)}
                >
                  <HugeiconsIcon icon={Delete02Icon} className="size-3.5" />
                </button>
              )}
            </div>
          );
        })}
      </div>

      <AlertDialog
        open={deleteTarget !== null}
        onOpenChange={(open) => {
          if (!open) setDeleteTarget(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete this run?</AlertDialogTitle>
            <AlertDialogDescription>
              Its measurements are removed from studio.db. This can't be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                if (deleteTarget) void deleteRun(deleteTarget);
                setDeleteTarget(null);
              }}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
