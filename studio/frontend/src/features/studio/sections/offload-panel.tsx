// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SectionCard } from "@/components/section-card";
import { authFetch } from "@/features/auth";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { RamMemoryIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement } from "react";
import { useEffect, useState } from "react";
import {
  type OffloadCard,
  groupLayersByCard,
  layerPlacement,
  vramUsage,
} from "./offload-panel-layout";

/** `GET /api/train/offload`: unsloth_zoo BlockSwap.stats() from the last logged step. */
export interface OffloadState {
  active: boolean;
  total_layers?: number;
  swapped?: number[];
  state?: Record<string, "gpu" | "host" | "copying" | "held">;
  prefetch_depth?: number;
  auto_depth?: boolean;
  depth_settled?: boolean;
  host_bytes?: number;
  pinned_bytes?: number;
  pool_bytes?: number;
  timing?: boolean;
  copies?: number;
  copy_ms?: number;
  stall_ms?: number;
  compute_ms?: number;
  layers?: number;
  vram_allocated_bytes?: number;
  vram_peak_bytes?: number;
  vram_total_bytes?: number;
  vram_fraction?: number;
  /** Every visible card, and the torch ordinal each decoder layer runs on. */
  vram_devices?: OffloadCard[];
  layer_device?: Record<string, number>;
}

const GIB = 1024 ** 3;
// One sweep of the window takes about this long on screen; real layers run in milliseconds.
const SWEEP_MS = 4000;

export function useOffloadState(
  enabled: boolean,
  intervalMs = 2000,
): OffloadState {
  const [data, setData] = useState<OffloadState>({ active: false });
  useEffect(() => {
    if (!enabled) {
      setData({ active: false });
      return;
    }
    let cancelled = false;
    async function poll() {
      try {
        const res = await authFetch("/api/train/offload");
        if (!res.ok || cancelled) return;
        const json = (await res.json()) as OffloadState;
        if (!cancelled) setData(json);
      } catch {
        // Retry on the next poll.
      }
    }
    let lastPollAt = 0;
    const pollNow = () => {
      lastPollAt = Date.now();
      void poll();
    };
    pollNow();
    const timer = setInterval(() => {
      if (!document.hidden) pollNow();
    }, intervalMs);
    const onVisibilityChange = () => {
      if (!document.hidden && Date.now() - lastPollAt >= intervalMs) pollNow();
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      cancelled = true;
      clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [enabled, intervalMs]);
  return data;
}

function useSweep(count: number): number {
  const [pos, setPos] = useState(0);
  useEffect(() => {
    if (count <= 0) return;
    const step = SWEEP_MS / count;
    const start = performance.now();
    // One timer per position, not one per frame: nothing moves in between.
    let timer = window.setTimeout(() => tick(), step);
    const tick = () => {
      window.clearTimeout(timer);
      if (document.hidden) {
        return;
      }
      const passed = performance.now() - start;
      setPos(Math.floor((passed % SWEEP_MS) / step));
      timer = window.setTimeout(tick, step - (passed % step) + 1);
    };
    document.addEventListener("visibilitychange", tick);
    return () => {
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", tick);
    };
  }, [count]);
  return pos;
}

type Cell = ReturnType<typeof layerPlacement>[number];

const GPU_SLOT: Record<Cell, string> = {
  resident: "bg-wash-15",
  running: "bg-control-accent ring-2 ring-control-accent/40",
  copying: "bg-amber-500/80",
  host: "border border-dashed border-wash-10",
};
const RAM_SLOT: Record<Cell, string> = {
  resident: "",
  running: "border border-dashed border-wash-25",
  copying: "border border-dashed border-wash-25",
  host: "bg-wash-15",
};
const SLOT = "h-4 rounded-[3px] transition-colors duration-200";

function Stat({
  label,
  value,
}: { label: string; value: string }): ReactElement {
  return (
    <div className="flex flex-col gap-0.5 rounded-lg bg-muted/50 px-3 py-2">
      <span className="text-ui-11 text-muted-foreground">{label}</span>
      <span className="font-mono text-sm">{value}</span>
    </div>
  );
}

function VramBar({
  label,
  used,
  budget,
  total,
}: { label: string } & ReturnType<typeof vramUsage>): ReactElement {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex justify-between text-ui-11 text-muted-foreground">
        <span>{label}</span>
        <span className="font-mono">
          {(used / GIB).toFixed(1)} / {((budget ?? total) / GIB).toFixed(1)} GiB
        </span>
      </div>
      <div className="relative h-2 overflow-hidden rounded-full bg-muted">
        <div
          className="h-full rounded-full bg-control-accent"
          style={{ width: `${Math.min(100, (100 * used) / total)}%` }}
        />
        {budget != null && (
          <div
            className="absolute inset-y-0 w-0.5 bg-[color-mix(in_oklab,var(--foreground)_calc(70%*var(--contrast-wash-gain,1)),transparent)]"
            style={{ left: `${(100 * budget) / total}%` }}
          />
        )}
      </div>
    </div>
  );
}

function LayerStrip({
  cells,
  layers,
  label,
  cellName,
  layerName,
}: {
  cells: ReturnType<typeof layerPlacement>;
  layers: number[];
  label: string;
  cellName: (cell: Cell) => string;
  layerName: (layer: number) => string;
}): ReactElement | null {
  if (layers.length === 0) {
    return null;
  }

  return (
    <section
      className="min-w-0 overflow-x-auto px-0.5 py-1 focus-visible:outline focus-visible:-outline-offset-1"
      aria-label={label}
      // biome-ignore lint/a11y/noNoninteractiveTabindex: the strip needs keyboard scrolling.
      tabIndex={0}
    >
      <div
        className="grid gap-x-[3px] gap-y-1.5"
        style={{
          gridTemplateColumns: `auto repeat(${layers.length}, minmax(0.5rem, 1fr))`,
        }}
      >
        <div className="grid gap-1 pe-2 font-mono text-ui-10 text-muted-foreground">
          <span className="flex h-4 items-center">GPU</span>
          <span className="flex h-4 items-center">RAM</span>
        </div>
        {layers.map((layer) => {
          const cell = cells[layer];
          const name = `${layerName(layer)} · ${cellName(cell)}`;
          return (
            <div key={layer} className="grid gap-1" role="img" title={name}>
              <div
                className={cn(
                  SLOT,
                  GPU_SLOT[cell],
                  cell === "copying" &&
                    "motion-safe:animate-in fade-in-60 animation-duration-500 repeat-infinite direction-alternate",
                )}
              />
              <div className={cn(SLOT, RAM_SLOT[cell])} />
            </div>
          );
        })}
        <div className="col-[2/-1] flex items-center gap-2 text-ui-10 text-muted-foreground">
          <span>{layerName(layers[0])}</span>
          {layers.length > 1 && (
            <>
              <span aria-hidden="true" className="h-px flex-1 bg-border" />
              <span aria-hidden="true" className="rtl:-scale-x-100">
                →
              </span>
              <span>{layerName(layers[layers.length - 1])}</span>
            </>
          )}
        </div>
      </div>
    </section>
  );
}

export function OffloadPanel({
  isTrainingRunning,
}: { isTrainingRunning: boolean }): ReactElement | null {
  const t = useT();
  const s = useOffloadState(isTrainingRunning);
  const swapped = s.swapped ?? [];
  const total = s.total_layers ?? 0;
  const depth = s.prefetch_depth ?? 2;
  const pos = useSweep(swapped.length);
  if (!s.active || total === 0) return null;

  const cells = layerPlacement(total, swapped, depth, pos);
  const perCopy = s.copies ? (s.copy_ms ?? 0) / s.copies : null;
  const perLayer = s.layers ? (s.compute_ms ?? 0) / s.layers : null;
  const busy = (s.compute_ms ?? 0) + (s.stall_ms ?? 0);
  const waiting = busy > 0 ? (100 * (s.stall_ms ?? 0)) / busy : null;
  const vramTotal = s.vram_total_bytes ?? 0;
  const cards = s.vram_devices ?? [];
  const multi = cards.length > 1;
  const unassignedName = t(
    multi
      ? "studio.params.offloadPanelCardUnknown"
      : "studio.params.offloadPanelTitle",
  );
  const ms = (v: number | null) => (v == null ? "--" : `${v.toFixed(1)} ms`);
  const cellLabel: Record<Cell, string> = {
    resident: t("studio.params.offloadPanelGpu"),
    host: t("studio.params.offloadPanelHost"),
    copying: t("studio.params.offloadPanelCopying"),
    running: t("studio.params.offloadPanelRunning"),
  };
  const cellName = (cell: Cell) => cellLabel[cell];
  const layerName = (layer: number) =>
    t("studio.params.offloadPanelLayer", { index: layer + 1 });
  const legend: Cell[] = ["resident", "host", "copying", "running"];

  return (
    <SectionCard
      icon={<HugeiconsIcon icon={RamMemoryIcon} className="size-5" />}
      title={t("studio.params.offloadPanelTitle")}
      description={`${swapped.length} / ${total} ${t("studio.params.offloadPanelSwapped")} · ${t(
        "studio.params.offloadPanelDepth",
      )} ${depth}${s.auto_depth ? ` (${t("studio.params.offloadAuto")})` : ""}`}
      className="shadow-border border border-border/60 bg-card/90 ring-0 backdrop-blur-sm"
    >
      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-4">
          {groupLayersByCard(
            total,
            multi ? s.layer_device : undefined,
            multi ? cards : [],
          ).map(({ card, layers }) => {
            const name = card
              ? t("studio.params.offloadPanelCard", {
                  index: card.gpu_id ?? card.index,
                })
              : unassignedName;
            return (
              <div key={card?.index ?? "all"} className="flex flex-col gap-2">
                {multi && (
                  <div className="flex items-baseline gap-1.5 text-ui-11">
                    <span className="font-medium">{name}</span>
                    {card?.name && (
                      <span
                        className="truncate text-muted-foreground"
                        title={card.name}
                      >
                        {card.name}
                      </span>
                    )}
                  </div>
                )}
                <LayerStrip
                  cells={cells}
                  layers={layers}
                  label={name}
                  cellName={cellName}
                  layerName={layerName}
                />
                {multi && card && (card.total_bytes ?? 0) > 0 && (
                  <VramBar
                    label={t("studio.params.offloadPanelVram")}
                    {...vramUsage(
                      card.total_bytes,
                      card.peak_bytes,
                      card.allocated_bytes,
                      card.fraction,
                    )}
                  />
                )}
              </div>
            );
          })}
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-ui-11 text-muted-foreground">
          {legend.map((cell) => (
            <span key={cell} className="flex items-center gap-1.5">
              <span aria-hidden="true" className="grid gap-0.5">
                <span className={cn("h-2 w-3 rounded-[2px]", GPU_SLOT[cell])} />
                <span className={cn("h-2 w-3 rounded-[2px]", RAM_SLOT[cell])} />
              </span>
              {cellName(cell)}
            </span>
          ))}
        </div>
        {!multi && vramTotal > 0 && (
          <VramBar
            label={t("studio.params.offloadPanelVram")}
            {...vramUsage(
              vramTotal,
              s.vram_peak_bytes,
              s.vram_allocated_bytes,
              s.vram_fraction,
            )}
          />
        )}
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <Stat
            label={t("studio.params.offloadPanelCopy")}
            value={ms(perCopy)}
          />
          <Stat
            label={t("studio.params.offloadPanelCompute")}
            value={ms(perLayer)}
          />
          <Stat
            label={t("studio.params.offloadPanelStall")}
            value={waiting == null ? "--" : `${waiting.toFixed(1)}%`}
          />
          <Stat
            label={t("studio.params.offloadPanelPinned")}
            value={`${((s.pinned_bytes ?? 0) / GIB).toFixed(1)} / ${((s.host_bytes ?? 0) / GIB).toFixed(1)} GiB`}
          />
        </div>
        <p className="text-ui-11 text-muted-foreground">
          {t("studio.params.offloadPanelSweepNote")}
        </p>
      </div>
    </SectionCard>
  );
}
