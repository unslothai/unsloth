// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo, useRef } from "react";
import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { toast } from "@/lib/toast";
import { fetchGalleryBlob } from "../api";
import {
  availableAxes,
  MAX_COMPARE_CELLS,
  NOTHING,
  planCompare,
  type AxisInput,
  type CompareContext,
} from "./compare-axes";
import { createCompareRun, gridParameters, gridTitles, sliceCells, type CompareRun, type CompareRunState } from "./compare-run";
import { cellDone, type GridResult, keepGrids, useCompareStore } from "./compare-store";
import { joinAxisList } from "./compare-values";
import { drawCellsInTurn, drawGrid, gridLayout, withPngText } from "./compose-grid";

export interface ComparePanelProps {
  context: CompareContext;
  busy: boolean;
  seedFieldEmpty: boolean;
  // The form's typed Variation seed, null when empty or the model has none.
  variationSeed: number | null;
  modelName: string | null;
  width: number;
  height: number;
  steps: number;
  guidance: number;
  onRun: (run: CompareRun) => Promise<void>;
}

const AXIS_NAMES = ["X", "Y", "Z"] as const;

const HINT =
  "Generate the same prompt across up to three settings and lay the results out as a labelled grid " +
  "(AUTOMATIC1111's X/Y/Z plot). Values are comma separated; number axes also take ranges: 1-5, 10-30 (+10), " +
  "1-10 [4] (four evenly spaced). Z makes one grid per value. Prompt S/R swaps its first value in the prompt for " +
  "each value in turn. Every cell runs at batch size 1 with one shared seed and is saved to the gallery with its own recipe.";

async function composeGrid(
  run: CompareRunState,
  iz: number,
  title: string,
  options: { legend: boolean; margin: number },
  infotext: string,
): Promise<GridResult | null> {
  const plan = run.plan;
  const records = sliceCells(plan, run.results, iz);
  const first = records.find(Boolean);
  if (!first) return null;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const measure = (text: string, size: number) => {
    ctx.font = `${size}px ui-sans-serif, system-ui, sans-serif`;
    return ctx.measureText(text).width;
  };
  const layout = gridLayout(
    {
      cols: plan.axes[0].values.length,
      rows: plan.axes[1].values.length,
      cellWidth: first.width,
      cellHeight: first.height,
      colLabels: plan.axes[0].labels,
      rowLabels: plan.axes[1].labels,
      title,
      legend: options.legend,
      margin: options.margin,
    },
    measure,
  );
  canvas.width = layout.width;
  canvas.height = layout.height;
  // One cell is decoded at a time at drawn size; 64 full-size decodes would take gigabytes.
  drawGrid(ctx, layout, records.map(() => null));
  await drawCellsInTurn(
    records,
    async (r, i) => {
      const rect = layout.cells[i];
      return createImageBitmap(await fetchGalleryBlob(r.url), {
        resizeWidth: rect.w,
        resizeHeight: rect.h,
        resizeQuality: "high",
      });
    },
    (bitmap, i) => {
      const rect = layout.cells[i];
      ctx.drawImage(bitmap, rect.x, rect.y, rect.w, rect.h);
      bitmap.close();
    },
  );
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"));
  if (!blob) return null;
  const png = withPngText(new Uint8Array(await blob.arrayBuffer()), "parameters", infotext);
  const out = new Blob([Uint8Array.from(png).buffer], { type: "image/png" });
  return { title, blob: out, url: URL.createObjectURL(out), width: layout.width, height: layout.height };
}

export default function ComparePanel(props: ComparePanelProps) {
  const { context, busy } = props;
  const { enabled, axes, legend, keepRandom, margin, running, grids } = useCompareStore();
  const set = useCompareStore.setState;
  const mounted = useRef(true);

  const defs = useMemo(() => availableAxes(context), [context]);
  const effective = axes.map((a) => (defs.some((d) => d.id === a.axisId) ? a : { axisId: NOTHING, text: "" }));
  // The real plan is drawn again on click for fresh seeds.
  const preview = planCompare(effective, context, { keepRandomSeeds: keepRandom, rng: () => 0 });

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const setAxis = (i: number, next: Partial<AxisInput>) =>
    set((prev) => ({ axes: prev.axes.map((a, j) => (j === i ? { ...effective[j], ...next } : effective[j] ?? a)) }));
  const swap = (a: number, b: number) => {
    const next = [...effective];
    [next[a], next[b]] = [next[b], next[a]];
    set({ axes: next });
  };

  const run = async () => {
    if (useCompareStore.getState().running) return;
    const result = planCompare(effective, context, { keepRandomSeeds: keepRandom });
    if (!result.ok) {
      toast.error(result.error);
      return;
    }
    const state = createCompareRun(result.plan, context, {
      keepRandomSeeds: keepRandom,
      seedFieldEmpty: props.seedFieldEmpty,
      variationSeed: props.variationSeed,
    });
    const tracked: CompareRunState = {
      ...state,
      onImages(i, images) {
        state.onImages(i, images);
        cellDone();
      },
    };
    set({ running: { done: 0, cells: result.plan.cellCount } });
    // Stay busy while composing: a second run would multiply canvas memory and race this result.
    try {
      await props.onRun(tracked);
      const done = state.results.filter(Boolean).length;
      if (done === 0) return;
      const plan = result.plan;
      const infotext = gridParameters(plan, context, state.requests, {
        steps: props.steps,
        guidance: props.guidance,
        width: props.width,
        height: props.height,
        model: props.modelName,
        keepRandomSeeds: keepRandom,
      });
      try {
        // One Z slice at a time to limit canvas memory.
        const made: GridResult[] = [];
        const titles = gridTitles(plan);
        for (let iz = 0; iz < titles.length; iz++) {
          const grid = await composeGrid(state, iz, titles[iz], { legend, margin }, infotext);
          if (grid) made.push(grid);
        }
        keepGrids(made);
        if (made.length && mounted.current) set({ open: true });
        else if (made.length)
          toast.success("Your compare grid is ready", { action: { label: "Show", onClick: () => set({ open: true }) } });
        if (done < plan.cellCount) toast.info(`Grid made from ${done} of ${plan.cellCount} cells`);
      } catch (err) {
        toast.error(err instanceof Error ? `Could not build the grid: ${err.message}` : "Could not build the grid");
      }
    } finally {
      set({ running: null });
    }
  };

  const count = preview.ok ? preview.plan.cellCount : preview.cellCount;
  const shape = preview.ok
    ? preview.plan.axes
        .filter((a) => a.def.id !== NOTHING)
        .map((a) => a.values.length)
        .join(" x ")
    : "";

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center gap-1">
        <label htmlFor="images-compare-toggle" className="text-xs font-medium text-muted-foreground">
          Compare grid
        </label>
        <InfoHint>{HINT}</InfoHint>
        <div className="ml-auto flex items-center gap-2">
          {grids.length > 0 && !running && (
            <Button type="button" variant="ghost" size="sm" className="h-6 px-2 text-xs" onClick={() => set({ open: true })}>
              Last grid
            </Button>
          )}
          <Switch id="images-compare-toggle" checked={enabled} onCheckedChange={(on) => set({ enabled: on })} aria-label="Compare grid" />
        </div>
      </div>
      {enabled && (
        <div className="space-y-2 rounded-lg border border-border bg-muted/30 p-2">
          {effective.map((axis, i) => {
            const def = defs.find((d) => d.id === axis.axisId);
            return (
              <div key={AXIS_NAMES[i]} className="flex items-center gap-1.5">
                <span className="w-3 shrink-0 text-xs font-medium text-muted-foreground">{AXIS_NAMES[i]}</span>
                <Select value={axis.axisId} onValueChange={(v) => setAxis(i, { axisId: v })}>
                  <SelectTrigger className="h-8 w-32 shrink-0 text-xs" aria-label={`${AXIS_NAMES[i]} type`}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent className="create-menu">
                    {defs.map((d) => (
                      <SelectItem key={d.id} value={d.id}>
                        {d.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Input
                  value={axis.axisId === NOTHING ? "" : axis.text}
                  disabled={axis.axisId === NOTHING}
                  placeholder={def?.placeholder}
                  aria-label={`${AXIS_NAMES[i]} values`}
                  onChange={(e) => setAxis(i, { text: e.target.value })}
                  className="h-8 min-w-0 flex-1 text-xs"
                />
                {def?.choices && (
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    className="h-8 shrink-0 px-2 text-xs"
                    title={`Fill every ${def.label.toLowerCase()}`}
                    onClick={() => setAxis(i, { text: joinAxisList(def.choices!.map((c) => c.label)) })}
                  >
                    All
                  </Button>
                )}
              </div>
            );
          })}
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs">
            <label className="flex items-center gap-1.5">
              <Switch size="sm" checked={legend} onCheckedChange={(on) => set({ legend: on })} />
              Draw legend
            </label>
            <label className="flex items-center gap-1.5" title="Every cell draws its own random seed when the Seed box is empty">
              <Switch size="sm" checked={keepRandom} onCheckedChange={(on) => set({ keepRandom: on })} />
              Keep -1 for seeds
            </label>
            <label className="flex items-center gap-1.5">
              Margin
              <Input
                type="number"
                min={0}
                max={200}
                step={2}
                value={margin}
                onChange={(e) => set({ margin: Math.max(0, Math.min(200, Math.round(Number(e.target.value) || 0))) })}
                className="h-7 w-16 text-xs"
                aria-label="Grid margin in pixels"
              />
            </label>
            <Button type="button" variant="ghost" size="sm" className="h-7 px-2 text-xs" onClick={() => swap(0, 1)}>
              Swap X/Y
            </Button>
          </div>
          <div className="flex items-center gap-2">
            <p
              className={preview.ok ? "flex-1 text-xs text-muted-foreground" : "flex-1 text-xs text-destructive"}
              role={preview.ok ? undefined : "alert"}
            >
              {running
                ? `${running.done} of ${running.cells} cells done`
                : preview.ok
                  ? `${shape} = ${count} cell${count === 1 ? "" : "s"} (limit ${MAX_COMPARE_CELLS})`
                  : preview.error}
            </p>
            <Button variant="dark" type="button" size="sm" disabled={busy || running !== null || !preview.ok} onClick={() => void run()}>
              {preview.ok ? `Generate grid (${count})` : "Generate grid"}
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
