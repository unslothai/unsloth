// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  formatGiB,
  formatTemperature,
  temperatureLevel,
  usageLevel,
} from "@/components/monitor-details";
import { useTemperatureUnit } from "@/lib/temperature-unit";
import { SegmentedPill } from "@/components/segmented-control";
import { Switch } from "@/components/ui/switch";
import { ToolbarTooltip } from "@/features/api-monitor/components/toolbar-tooltip";
import type {
  ApiMonitorEntry,
  ApiMonitorModel,
  ApiMonitorResponse,
} from "@/features/chat/types/api";
import { useMonitorOverlayStore } from "@/features/settings/stores/monitor-overlay-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import type { GpuDropout, SystemInfoResponse } from "@/hooks/use-system";
import { useT } from "@/i18n";
import {
  type MonitorGpu,
  monitorGpus,
  npuCard,
  shortCardName,
  unusableGpuNames,
} from "@/components/monitor-cards";
import { DismissDropout, GpuDropoutNote, useGpuDropouts } from "@/components/gpu-dropouts";
import { useNpuStatus } from "@/features/npu";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { Settings01Icon } from "@/lib/hugeicons-derived";
import { Copy01Icon } from "@/lib/copy-icon";
import { PauseIcon } from "@/lib/media-control-icons";
import { PlayIcon } from "@/lib/play-icon";
import { Tick02Icon } from "@/lib/tick-icon";
import { useTimeFormat } from "@/lib/time-format";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  CpuIcon,
  Edit03Icon,
  GpuIcon,
  HardDriveIcon,
  RamMemoryIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Link } from "@tanstack/react-router";
import type { LucideIcon } from "lucide-react";
import {
  type CSSProperties,
  type ReactElement,
  useEffect,
  useId,
  useMemo,
  useState,
} from "react";
import {
  type ContextFill,
  type ModelPhase,
  type MonitorSample,
  type RequestStatus,
  contextFill,
  formatRate,
  formatTokens,
  modelPhase,
  modelRows,
  monitorModels,
  niceCeiling,
  partialRateCoverage,
  recentRequests,
  requestStatus,
  requestTotals,
  samplesInWindow,
  thinSamples,
  totalQueue,
} from "./live-history";
import {
  ModelsTable,
  SessionStrip,
  SystemSection,
  sensorWidgets,
} from "./monitor-detailed";
import {
  HiddenCardsHint,
  LayoutEditBar,
  MonitorGrid,
  type MonitorWidget,
} from "./monitor-grid";
import {
  COLORS,
  CardChart,
  DIVIDER,
  LiveDot,
  MONITOR_ROOT,
  Meter,
  MetricCard,
  SURFACE,
  clampPercent,
  formatChartTime,
  formatClock,
  formatMs,
  formatTokPerSec,
  latest,
  peakSeries,
} from "./monitor-parts";
import {
  historyAvailable,
  useHistoryStatus,
  useKnownHistoryStatus,
  useMonitorHistoryStore,
  useRecordedHistory,
} from "./history-store";
import {
  endNow,
  fillGaps,
  recordedGpuKey,
  recordedSamples,
} from "./recorded-history";
import { monitorSummary } from "./monitor-summary";
import { TimeSeriesChart } from "./time-series";
import {
  type MonitorView,
  useLiveMonitorPolling,
  useLiveMonitorStore,
  useMonitorView,
} from "./use-live-monitor";
import {
  monitorWindows,
  pageRefreshMs,
  selectedWindowMs,
  useMonitorWindowStore,
  windowLabel,
} from "./window-store";

const VIEW_OPTIONS = [
  { value: "overview", label: "Overview" },
  { value: "detailed", label: "Detailed" },
] as const satisfies readonly { value: MonitorView; label: string }[];
const MAX_CHART_POINTS = 900;
const DAY_MS = 86_400_000;
const USAGE_TEXT = {
  ok: undefined,
  warm: "text-amber-600 dark:text-amber-400",
  hot: "text-red-600 dark:text-red-400",
} as const;

type HeaderStatus = {
  label: string;
  tone: "live" | "busy" | "warn" | "idle" | "error";
};

function headerStatus(
  phase: ModelPhase,
  failures: number,
  paused: boolean,
): HeaderStatus {
  if (paused) {
    return { label: "Paused", tone: "idle" };
  }
  if (failures >= 2) {
    return { label: "Reconnecting", tone: "error" };
  }
  switch (phase.kind) {
    case "generating":
      return { label: "Generating", tone: "busy" };
    case "prefill":
      return { label: "Reading prompt", tone: "busy" };
    case "loading":
      return { label: "Loading model", tone: "warn" };
    case "busy":
      return { label: "In flight", tone: "busy" };
    case "ready":
      return { label: "Ready", tone: "live" };
    default:
      return { label: "Live", tone: "live" };
  }
}

export function Segmented<T extends string | number>({
  legend,
  value,
  options,
  onChange,
}: {
  legend: string;
  value: T;
  options: readonly { value: T; label: string }[];
  onChange: (value: T) => void;
}): ReactElement {
  const group = useId();
  return (
    <fieldset className="flex min-w-0">
      <legend className="sr-only">{legend}</legend>
      <div className="hub-tab-toggle inline-flex h-8 items-center rounded-full">
        {options.map((option) => (
          <button
            key={option.value}
            type="button"
            aria-pressed={value === option.value}
            onClick={() => onChange(option.value)}
            className={cn(
              "relative inline-flex h-8 items-center rounded-full px-3 text-ui-12 font-medium tabular-nums transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
              value === option.value
                ? "text-foreground"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {value === option.value && <SegmentedPill group={group} />}
            <span className="cap-centered">{option.label}</span>
          </button>
        ))}
      </div>
    </fieldset>
  );
}

function PhaseReadout({
  phase,
  finished,
}: {
  phase: ModelPhase;
  finished: ApiMonitorEntry | undefined;
}): ReactElement {
  if (phase.kind === "prefill") {
    const percent = phase.percent;
    return (
      <div className="flex w-full max-w-72 flex-col gap-1.5">
        <div className="flex items-baseline justify-between gap-3 text-ui-12">
          <span className="text-foreground">Reading the prompt</span>
          <span className="tabular-nums text-muted-foreground">
            {phase.processed != null && phase.total != null
              ? `${formatTokens(phase.processed)} / ${formatTokens(phase.total)}`
              : percent != null
                ? `${Math.round(percent)}%`
                : ""}
          </span>
        </div>
        <div className="h-1.5 overflow-hidden rounded-full bg-muted">
          <div
            className={cn(
              "h-full rounded-full transition-[width] duration-500",
              percent == null && "w-1/3 animate-pulse",
            )}
            style={{
              backgroundColor: COLORS.secondary,
              ...(percent != null
                ? { width: `${clampPercent(percent)}%` }
                : {}),
            }}
          />
        </div>
      </div>
    );
  }
  if (phase.kind === "generating") {
    const detail = [
      phase.tokens != null ? `${formatTokens(phase.tokens)} tokens` : null,
      phase.rate != null ? `${formatTokPerSec(phase.rate)} tok/s` : null,
    ].filter(Boolean);
    const coverage = partialRateCoverage(phase);
    return (
      <div className="flex w-full max-w-72 flex-col gap-1.5" aria-live="polite">
        <div className="flex items-baseline justify-between gap-3 text-ui-12">
          <span className="flex items-center gap-2 text-foreground">
            <LiveDot tone="busy" />
            {coverage
              ? `${coverage} reporting a rate`
              : phase.streams > 1
                ? `${phase.streams} replies streaming`
                : "Streaming a reply"}
          </span>
          <span className="tabular-nums text-muted-foreground">
            {detail.join(" · ")}
          </span>
        </div>
        <div className="relative h-1.5 overflow-hidden rounded-full bg-muted">
          <div
            className="loading-bar-slide absolute inset-y-0 left-0 w-1/3 rounded-full"
            style={{ backgroundColor: COLORS.primary }}
          />
        </div>
      </div>
    );
  }
  const last =
    phase.kind === "ready" && finished?.completion_tokens != null
      ? `Last reply: ${formatTokens(finished.completion_tokens)} tokens${
          finished.tok_per_sec != null
            ? ` at ${formatTokPerSec(finished.tok_per_sec)} tok/s`
            : ""
        }`
      : null;
  const text =
    phase.kind === "loading"
      ? phase.progress != null
        ? `Loading ${Math.round(phase.progress)}%`
        : "Loading the model"
      : phase.kind === "busy"
        ? "In flight · no live rate"
        : phase.kind === "ready"
          ? (last ?? "Waiting for a request")
          : "Load a model to see it work";
  return (
    <span
      className="flex items-center gap-2 text-ui-12 text-muted-foreground"
      aria-live="polite"
    >
      {phase.kind === "loading" && <LiveDot tone="warn" />}
      {text}
    </span>
  );
}

function StatTile({
  label,
  value,
  unit,
  hint,
  accent,
}: {
  label: string;
  value: string;
  unit?: string;
  hint?: string;
  accent?: string;
}): ReactElement {
  return (
    <div className="flex min-w-0 flex-col gap-0.5 bg-card px-5 py-3.5 @max-5xl/monitor:px-3 @max-5xl/monitor:py-2">
      <span className="flex items-center gap-1.5 truncate text-ui-12 text-muted-foreground @max-5xl/monitor:text-ui-11">
        {accent && (
          <span
            className="size-1.5 shrink-0 rounded-full"
            style={{ backgroundColor: accent }}
          />
        )}
        {label}
      </span>
      <span className="flex items-baseline gap-1">
        <span
          className={cn(
            "truncate font-heading text-ui-21 @max-5xl/monitor:text-ui-16 font-semibold leading-tight tracking-[-0.02em] tabular-nums",
            value === "–" ? "text-muted-foreground/60" : "text-foreground",
          )}
        >
          {value}
        </span>
        {unit && value !== "–" && (
          <span className="text-ui-12 text-muted-foreground">{unit}</span>
        )}
      </span>
      <span className="min-h-[1lh] truncate text-ui-11 text-muted-foreground @max-5xl/monitor:hidden">
        {hint}
      </span>
    </div>
  );
}

function lastFinished(
  api: ApiMonitorResponse | null,
): ApiMonitorEntry | undefined {
  return recentRequests(api, Number.POSITIVE_INFINITY).find(
    (entry) =>
      entry.status === "completed" &&
      (entry.tok_per_sec != null || entry.ttft_ms != null),
  );
}

function modelFacts({
  context_length: context,
  queue,
}: Pick<ApiMonitorModel, "context_length" | "queue">): string {
  return [
    context ? `${formatTokens(context)} context` : null,
    queue ? `${queue.active}/${queue.capacity} slots busy` : null,
    queue && queue.queued > 0 ? `${queue.queued} queued` : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

function LoadedModelList({
  models,
}: { models: readonly ApiMonitorModel[] }): ReactElement {
  return (
    <ul
      aria-label="Loaded models"
      className="flex flex-col gap-1.5 px-5 pb-3 @max-5xl/monitor:gap-1 @max-5xl/monitor:px-3 @max-5xl/monitor:pb-2"
    >
      {models.map((entry, index) => (
        <li
          key={`${entry.model}#${index}`}
          className="flex min-w-0 items-center justify-between gap-4"
        >
          <span className="flex min-w-0 items-center gap-2">
            {entry.queue?.active ? (
              <LiveDot tone="busy" />
            ) : (
              <span
                aria-hidden={true}
                className="size-2 shrink-0 rounded-full bg-emerald-500"
              />
            )}
            <span
              className="truncate font-mono text-ui-12 text-foreground"
              title={entry.model}
            >
              {entry.model}
            </span>
          </span>
          <span className="shrink-0 text-ui-11 text-muted-foreground tabular-nums">
            {modelFacts(entry)}
          </span>
        </li>
      ))}
    </ul>
  );
}

function ModelCard({
  api,
  phase,
  samples,
  windowMs,
}: {
  api: ApiMonitorResponse | null;
  phase: ModelPhase;
  samples: readonly MonitorSample[];
  windowMs: number;
}): ReactElement {
  const decode = samples.map((sample) => sample.decode);
  const prefill = samples.map((sample) => sample.prefill);
  // Prompt reading is tens of times faster; on this axis it would flatten generation.
  const peak = Math.max(0, ...decode.map((v) => v ?? 0));
  const max = niceCeiling(peak * 1.1, 10);
  const finished = lastFinished(api);
  // Server clock: the browser's can be minutes off over a tunnel.
  const serverNow = api?.server_time ?? Date.now() / 1000;
  const inWindow = recentRequests(api, Number.POSITIVE_INFINITY).filter(
    (entry) => entry.started_at >= serverNow - windowMs / 1000,
  );
  const span = windowMs < DAY_MS ? `in ${windowLabel(windowMs)}` : "in the recent log";
  const outputInWindow = inWindow.reduce(
    (sum, entry) => sum + (entry.completion_tokens ?? 0),
    0,
  );
  const liveDecode = phase.kind === "generating" ? phase.rate : null;
  const lastDecode = phase.kind === "ready" ? finished?.tok_per_sec : null;
  const coverage = partialRateCoverage(phase);
  const livePrefill =
    phase.kind === "prefill" ? (latest(prefill) ?? null) : null;
  const models = monitorModels(api);
  const several = models.length > 1;
  const facts = modelFacts(
    several ? { queue: totalQueue(models) } : (models[0] ?? {}),
  );

  return (
    <section
      aria-label="Model"
      className={cn(SURFACE, "flex flex-col overflow-hidden")}
    >
      <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-3 px-5 pt-4 pb-3 @max-5xl/monitor:gap-x-4 @max-5xl/monitor:gap-y-1.5 @max-5xl/monitor:px-3 @max-5xl/monitor:pt-3 @max-5xl/monitor:pb-2">
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex min-w-0 flex-col">
            <span className="text-ui-11 text-muted-foreground @max-5xl/monitor:hidden">
              {several ? "Models" : "Model"}
            </span>
            <span
              className={cn(
                "truncate text-ui-14 font-medium @max-5xl/monitor:text-ui-12",
                !several && "font-mono",
                models.length > 0 ? "text-foreground" : "text-muted-foreground",
              )}
              title={several ? undefined : models[0]?.model}
            >
              {several
                ? `${models.length} models loaded`
                : (models[0]?.model ?? "No model loaded")}
            </span>
            {facts && (
              <span className="truncate text-ui-11 text-muted-foreground tabular-nums">
                {facts}
              </span>
            )}
          </div>
        </div>
        <PhaseReadout phase={phase} finished={finished} />
      </div>
      {several && <LoadedModelList models={models} />}

      <div className="flex flex-col gap-2 px-5 pb-4 @max-5xl/monitor:gap-1 @max-5xl/monitor:px-3 @max-5xl/monitor:pb-2.5">
        <div className="flex items-center gap-4 text-ui-11 text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <span
              className="h-0.5 w-3 rounded-full"
              style={{ backgroundColor: COLORS.primary }}
            />
            Generation speed
          </span>
          <span className="ml-auto tabular-nums">
            {formatTokens(max)} tok/s
          </span>
        </div>
        <div className="relative">
          <TimeSeriesChart
            ariaLabel="Generation tokens per second over time"
            className="h-36 w-full rounded-lg @max-5xl/monitor:h-16"
            times={samples.map((sample) => sample.t)}
            gaps={samples.map((sample) => sample.gap)}
            series={[
              { label: "Generation", color: COLORS.primary, values: decode },
            ]}
            windowMs={windowMs}
            max={max}
            gridLines={3}
            formatValue={(value) =>
              value == null ? "–" : `${formatTokPerSec(value)} tok/s`
            }
            formatTime={(t) => formatChartTime(t, windowMs)}
          />
          {peak === 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-ui-12 text-muted-foreground">
              {models.length > 0
                ? "Send a chat or an API request to see tokens per second"
                : "No tokens yet"}
            </div>
          )}
        </div>
      </div>

      <dl
        className={cn(
          "grid grid-cols-2 gap-px border-t bg-border/60 @lg/page:grid-cols-4 dark:bg-background",
          DIVIDER,
        )}
      >
        <StatTile
          label="Generation"
          accent={COLORS.primary}
          value={formatTokPerSec(liveDecode ?? lastDecode)}
          unit="tok/s"
          hint={
            liveDecode != null
              ? coverage
                ? `live · ${coverage} reporting`
                : "live"
              : lastDecode != null
                ? "last reply"
                : undefined
          }
        />
        <StatTile
          label="Prompt reading"
          accent={COLORS.secondary}
          value={formatTokPerSec(
            livePrefill ?? finished?.prompt_tok_per_sec,
            0,
          )}
          unit="tok/s"
          hint={
            livePrefill != null
              ? "live"
              : finished?.prompt_tok_per_sec != null
                ? "last reply"
                : undefined
          }
        />
        <StatTile
          label="First token"
          value={formatMs(finished?.ttft_ms)}
          hint={finished ? "last reply" : undefined}
        />
        <StatTile
          label="Requests"
          value={String(inWindow.length)}
          hint={`${formatTokens(outputInWindow)} tokens out ${span}`}
        />
      </dl>
    </section>
  );
}

function CpuCard({
  system,
  counters,
  samples,
  windowMs,
}: {
  system: SystemInfoResponse | null;
  counters: ReturnType<typeof useLiveMonitorStore.getState>["counters"];
  samples: readonly MonitorSample[];
  windowMs: number;
}): ReactElement {
  const temperatureUnit = useTemperatureUnit();
  const usage = system?.cpu?.usage_percent ?? null;
  const cores = counters?.cpu.per_core_percent ?? null;
  const load = counters?.cpu.load_average;
  const logical = system?.cpu?.logical_count ?? cores?.length ?? 0;
  const physical = system?.cpu?.physical_count ?? 0;
  const name = counters?.cpu.name;
  const caption = [
    name,
    physical > 0 && physical !== logical
      ? `${physical} cores · ${logical} threads`
      : logical > 0
        ? `${logical} cores`
        : null,
  ]
    .filter(Boolean)
    .join(" · ");
  const process = counters?.process?.cpu_percent;
  return (
    <MetricCard
      testId="monitor-cpu"
      icon={CpuIcon}
      title="CPU"
      badge={
        [
          counters?.cpu.temperature_c != null
            ? formatTemperature(counters.cpu.temperature_c, temperatureUnit)
            : null,
          load ? `load ${load[0].toFixed(2)}` : null,
        ]
          .filter(Boolean)
          .join(" · ") || undefined
      }
      value={usage == null ? "–" : String(Math.round(usage))}
      unit="%"
      caption={<span title={caption}>{caption || " "}</span>}
      chart={
        <CardChart
          label="CPU use over time"
          samples={samples}
          windowMs={windowMs}
          max={100}
          series={[
            {
              label: "CPU",
              color: COLORS.primary,
              values: samples.map((s) => s.cpu),
            },
            ...peakSeries(
              COLORS.primary,
              samples.map((s) => s.peak?.cpu),
            ),
          ]}
          formatValue={(value) =>
            value == null ? "–" : `${Math.round(value)}%`
          }
        />
      }
    >
      {cores && cores.length > 0 && (
        <div
          role="img"
          aria-label={`Per core: ${cores.map((value) => `${Math.round(value)}%`).join(", ")}`}
          className="flex h-8 items-end gap-[2px] @max-5xl/monitor:h-5"
        >
          {cores.map((value, index) => (
            <div
              // biome-ignore lint/suspicious/noArrayIndexKey: cores are positional.
              key={index}
              title={`Core ${index + 1}: ${Math.round(value)}%`}
              className="relative h-full min-w-[2px] flex-1 overflow-hidden rounded-[2px] bg-muted"
            >
              <div
                className="absolute inset-x-0 bottom-0 rounded-[2px] transition-[height] duration-500 ease-out"
                style={{
                  height: `${Math.max(4, clampPercent(value))}%`,
                  backgroundColor: COLORS.primary,
                  opacity: 0.35 + clampPercent(value) / 160,
                }}
              />
            </div>
          ))}
        </div>
      )}
      {process != null && (
        <div className="flex justify-between text-ui-11 text-muted-foreground">
          <span>Unsloth</span>
          <span className="tabular-nums text-foreground">
            {process.toFixed(1)}% of the machine
          </span>
        </div>
      )}
    </MetricCard>
  );
}

function MemoryCard({
  system,
  unified,
  samples,
  windowMs,
}: {
  system: SystemInfoResponse | null;
  unified: boolean;
  samples: readonly MonitorSample[];
  windowMs: number;
}): ReactElement {
  const memory = system?.memory;
  const total = memory?.total_gb ?? 0;
  const used = memory ? Math.max(0, total - memory.available_gb) : null;
  const processMb = memory?.process_tree_used_mb ?? memory?.process_used_mb;
  const unsloth =
    processMb != null ? Math.min(processMb / 1024, used ?? 0) : null;
  const swapTotal = memory?.swap_total_gb ?? 0;
  const swapUsed = memory?.swap_used_gb ?? 0;
  const usedPct = used != null && total > 0 ? (used / total) * 100 : null;
  const unslothPct = unsloth != null && total > 0 ? (unsloth / total) * 100 : 0;
  return (
    <MetricCard
      testId="monitor-memory"
      icon={RamMemoryIcon}
      title={unified ? "Unified memory" : "Memory"}
      badge={
        usedPct != null ? (
          <span className={USAGE_TEXT[usageLevel(usedPct)]}>
            {`${Math.round(usedPct)}% used`}
          </span>
        ) : undefined
      }
      value={used == null || total === 0 ? "–" : used.toFixed(1)}
      unit={`/ ${formatGiB(total)}`}
      caption={
        unified
          ? "Shared by the CPU and GPU"
          : memory
            ? `${formatGiB(memory.available_gb)} available`
            : undefined
      }
      chart={
        <CardChart
          label="Memory in use over time"
          samples={samples}
          windowMs={windowMs}
          max={total || 1}
          series={[
            {
              label: "In use",
              color: COLORS.secondary,
              values: samples.map((s) => s.ramUsedGb),
            },
            ...peakSeries(
              COLORS.secondary,
              samples.map((s) => s.peak?.ramUsedGb),
            ),
          ]}
          formatValue={(value) => (value == null ? "–" : formatGiB(value))}
        />
      }
    >
      <div className="flex flex-col gap-1.5">
        <div className="flex h-1.5 overflow-hidden rounded-full bg-muted">
          <div
            className="h-full transition-[width] duration-500"
            style={{
              width: `${clampPercent(unslothPct)}%`,
              backgroundColor: "var(--control-accent)",
            }}
          />
          <div
            className="h-full transition-[width] duration-500"
            style={{
              width: `${clampPercent((usedPct ?? 0) - unslothPct)}%`,
              backgroundColor: COLORS.secondary,
              opacity: 0.55,
            }}
          />
        </div>
        <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-ui-11 text-muted-foreground">
          {unsloth != null && (
            <span className="flex items-center gap-1.5">
              <span className="size-1.5 rounded-full bg-control-accent" />
              Unsloth{" "}
              <span className="tabular-nums text-foreground">
                {formatGiB(unsloth)}
              </span>
            </span>
          )}
          {used != null && unsloth != null && (
            <span className="flex items-center gap-1.5">
              <span
                className="size-1.5 rounded-full opacity-55"
                style={{ backgroundColor: COLORS.secondary }}
              />
              Other apps{" "}
              <span className="tabular-nums text-foreground">
                {formatGiB(Math.max(0, used - unsloth))}
              </span>
            </span>
          )}
        </div>
      </div>
      {swapTotal > 0 && (
        <Meter
          label="Swap"
          readout={`${formatGiB(swapUsed)} / ${formatGiB(swapTotal)}`}
          percent={(swapUsed / swapTotal) * 100}
          color={COLORS.tertiary}
        />
      )}
    </MetricCard>
  );
}

function GpuCard({
  gpu,
  energy,
  samples,
  windowMs,
}: {
  gpu: MonitorGpu;
  energy: number | null;
  samples: readonly MonitorSample[];
  windowMs: number;
}): ReactElement {
  const temperatureUnit = useTemperatureUnit();
  const { device, vramTotalGb } = gpu;
  const load = device.gpu_utilization_pct ?? null;
  const vramUsed = device.vram_used_gb ?? null;
  const temperature = device.temperature_c ?? null;
  const power = device.power_draw_w ?? null;
  const readings = samples.map((sample) =>
    sample.gpus.find((entry) => entry.key === gpu.key),
  );
  const showsLoad = load != null;
  const showsVram = !showsLoad && vramTotalGb !== null && vramUsed != null;
  const level = temperature != null ? temperatureLevel(temperature) : "ok";
  const link =
    device.pcie_link_gen && device.pcie_link_width
      ? `PCIe ${device.pcie_link_gen}.0 x${device.pcie_link_width}`
      : null;
  const value = showsLoad ? Math.round(load).toString() : (vramUsed?.toFixed(1) ?? "–");
  const unit = showsLoad
    ? "% load"
    : vramTotalGb !== null
      ? `/ ${formatGiB(vramTotalGb)}`
      : "GiB";
  return (
    <MetricCard
      testId="monitor-gpu"
      icon={GpuIcon}
      title={gpu.name}
      titleHint={[device.name, link].filter(Boolean).join(" · ")}
      badge={gpu.label ?? (gpu.ggufOnly ? "GGUF" : (link ?? undefined))}
      value={value}
      unit={unit}
      caption={[
        gpu.ggufOnly ? "GGUF models only" : null,
        temperature != null ? (
          <span key="temp" className={USAGE_TEXT[level]}>
            {formatTemperature(temperature, temperatureUnit)}
          </span>
        ) : null,
        power != null ? (
          <span key="power">{`${Math.round(power)} W`}</span>
        ) : null,
        energy != null ? (
          <span key="energy">{`${energy < 1 ? energy.toFixed(2) : energy.toFixed(1)} Wh used`}</span>
        ) : null,
      ].filter(Boolean)}
      chart={
        <CardChart
          label={`${gpu.name} over time`}
          samples={samples}
          windowMs={windowMs}
          max={showsLoad ? 100 : (vramTotalGb ?? device.memory_total_gb ?? 1)}
          series={[
            {
              label: showsLoad ? "Load" : "VRAM",
              color: COLORS.warm,
              values: readings.map(
                (reading) =>
                  (showsLoad ? reading?.load : reading?.vramUsedGb) ?? null,
              ),
            },
            ...peakSeries(
              COLORS.warm,
              readings.map((reading) =>
                showsLoad ? reading?.peak?.load : reading?.peak?.vramUsedGb,
              ),
            ),
          ]}
          formatValue={(reading) =>
            reading == null
              ? "–"
              : showsLoad
                ? `${Math.round(reading)}%`
                : formatGiB(reading)
          }
        />
      }
    >
      {vramTotalGb !== null && !showsVram && (
        <Meter
          label="VRAM"
          readout={
            vramUsed != null
              ? `${formatGiB(vramUsed)} / ${formatGiB(vramTotalGb)}`
              : `– / ${formatGiB(vramTotalGb)}`
          }
          percent={vramUsed != null ? (vramUsed / vramTotalGb) * 100 : null}
          color={COLORS.warm}
        />
      )}
      {vramTotalGb === null && showsLoad && vramUsed != null && (
        <div className="flex justify-between text-ui-11 text-muted-foreground">
          <span>GPU memory in use</span>
          <span className="tabular-nums text-foreground">
            {formatGiB(vramUsed)}
          </span>
        </div>
      )}
    </MetricCard>
  );
}

function NoGpuCard({
  system,
}: { system: SystemInfoResponse | null }): ReactElement {
  const unusable = unusableGpuNames(system);
  return (
    <MetricCard
      testId="monitor-gpu"
      icon={GpuIcon}
      title={unusable.length > 0 ? unusable.map(shortCardName).join(", ") : "GPU"}
      titleHint={unusable.join(", ") || undefined}
      value="–"
      caption={
        <span className="whitespace-normal">
          {system
            ? unusable.length > 0
              ? "Detected, but PyTorch cannot use it"
              : "No GPU found. Models run on the CPU."
            : "Checking this machine..."}
        </span>
      }
    />
  );
}

function GpuDropoutCard({ drop }: { drop: GpuDropout }): ReactElement {
  return (
    <MetricCard
      testId="monitor-gpu-dropout"
      icon={GpuIcon}
      title={shortCardName(drop.name)}
      titleHint={`${drop.name} · ${drop.pci_id}`}
      badge={<DismissDropout drop={drop} />}
      caption={<GpuDropoutNote drop={drop} />}
    />
  );
}

function NpuMetricCard({
  npu,
}: { npu: NonNullable<ReturnType<typeof npuCard>> }): ReactElement {
  return (
    <MetricCard
      testId="monitor-npu"
      icon={CpuIcon}
      title={npu.name}
      titleHint={npu.name}
      badge="NPU"
      value={npu.loadPercent === null ? "–" : String(Math.round(npu.loadPercent))}
      unit="% load"
      caption={
        npu.driver ? `Driver ${npu.driver}` : undefined
      }
    />
  );
}

function IoRow({
  label,
  first,
  second,
  samples,
  windowMs,
  pick,
}: {
  label: string;
  first: { label: string; value: number | null };
  second: { label: string; value: number | null };
  samples: readonly MonitorSample[];
  windowMs: number;
  pick: (sample: MonitorSample) => [number | null, number | null];
}): ReactElement {
  const pairs = samples.map(pick);
  const peak = Math.max(0, ...pairs.flatMap(([a, b]) => [a ?? 0, b ?? 0]));
  return (
    <div className="flex flex-col gap-1">
      <span className="text-ui-11 text-muted-foreground">{label}</span>
      <div className="grid grid-cols-2 gap-2">
        {[
          { ...first, color: COLORS.secondary },
          { ...second, color: COLORS.tertiary },
        ].map((side) => (
          <div key={side.label} className="flex min-w-0 flex-col">
            <span className="flex items-center gap-1.5 text-ui-11 text-muted-foreground">
              <span
                className="size-1.5 shrink-0 rounded-full"
                style={{ backgroundColor: side.color }}
              />
              {side.label}
            </span>
            <span
              className={cn(
                "truncate font-heading text-ui-17 font-semibold tabular-nums @max-5xl/monitor:text-ui-13",
                side.value == null
                  ? "text-muted-foreground/60"
                  : "text-foreground",
              )}
            >
              {formatRate(side.value)}
            </span>
          </div>
        ))}
      </div>
      <TimeSeriesChart
        ariaLabel={`${label} over time`}
        className="h-10 w-full @max-5xl/monitor:hidden"
        times={samples.map((sample) => sample.t)}
        gaps={samples.map((sample) => sample.gap)}
        windowMs={windowMs}
        max={niceCeiling(peak * 1.1, 1024)}
        series={[
          {
            label: first.label,
            color: COLORS.secondary,
            values: pairs.map(([a]) => a),
          },
          {
            label: second.label,
            color: COLORS.tertiary,
            values: pairs.map(([, b]) => b),
            fill: false,
          },
        ]}
        formatValue={(value) => formatRate(value)}
        formatTime={(t) => formatChartTime(t, windowMs)}
      />
    </div>
  );
}

function IoCard({
  system,
  counters,
  samples,
  windowMs,
}: {
  system: SystemInfoResponse | null;
  counters: ReturnType<typeof useLiveMonitorStore.getState>["counters"];
  samples: readonly MonitorSample[];
  windowMs: number;
}): ReactElement {
  const disk = system?.models_disk ?? system?.disk;
  const read = counters?.disk?.read_bytes_per_s ?? null;
  return (
    <MetricCard
      testId="monitor-io"
      icon={HardDriveIcon}
      title="Disk and network"
    >
      {disk && disk.total_gb > 0 && (
        <Meter
          label="Models drive"
          readout={`${Math.round(disk.free_gb)} of ${Math.round(disk.total_gb)} GB free`}
          percent={((disk.total_gb - disk.free_gb) / disk.total_gb) * 100}
          color={
            disk.free_gb / disk.total_gb < 0.1
              ? "var(--destructive)"
              : COLORS.tertiary
          }
        />
      )}
      <IoRow
        label="Disk"
        first={{ label: "Read", value: read }}
        second={{
          label: "Write",
          value: counters?.disk?.write_bytes_per_s ?? null,
        }}
        samples={samples}
        windowMs={windowMs}
        pick={(sample) => [sample.diskRead, sample.diskWrite]}
      />
      <IoRow
        label="Network"
        first={{
          label: "In",
          value: counters?.network?.recv_bytes_per_s ?? null,
        }}
        second={{
          label: "Out",
          value: counters?.network?.sent_bytes_per_s ?? null,
        }}
        samples={samples}
        windowMs={windowMs}
        pick={(sample) => [sample.netRecv, sample.netSent]}
      />
    </MetricCard>
  );
}

function ContextRing({
  fill,
  showModel,
}: {
  fill: ContextFill | null;
  showModel: boolean;
}): ReactElement {
  const radius = 52;
  const circumference = 2 * Math.PI * radius;
  const segments = fill
    ? [
        {
          key: "cached",
          label: "Cached prompt",
          value: fill.cached,
          color: COLORS.tertiary,
        },
        {
          key: "prompt",
          label: "New prompt",
          value: fill.prompt,
          color: COLORS.secondary,
        },
        {
          key: "output",
          label: "Output",
          value: fill.output,
          color: COLORS.primary,
        },
      ]
    : [];
  const used = segments.reduce((sum, segment) => sum + segment.value, 0);
  const percent = fill
    ? Math.min(100, (used / fill.contextLength) * 100)
    : null;
  let offset = 0;
  return (
    <section
      aria-label="Context window"
      className={cn(SURFACE, "flex flex-col gap-4 p-5 @max-5xl/monitor:gap-2.5 @max-5xl/monitor:p-3")}
    >
      <div className="flex items-baseline justify-between gap-3">
        <h2 className="text-ui-13 font-medium text-foreground">
          Context window
        </h2>
        <span className="text-ui-11 text-muted-foreground">
          {fill
            ? fill.live
              ? "Live request"
              : `Request at ${formatClock(fill.entry.started_at * 1000, false)}`
            : ""}
        </span>
      </div>
      {showModel && fill && (
        <span
          className="-mt-2 truncate font-mono text-ui-11 text-muted-foreground"
          title={fill.entry.model}
        >
          {fill.entry.model}
        </span>
      )}
      <div className="flex flex-wrap items-center gap-6 @max-5xl/monitor:gap-4">
        <div className="relative size-32 shrink-0 @max-5xl/monitor:size-16">
          <svg
            viewBox="0 0 120 120"
            className="size-full -rotate-90"
            aria-hidden={true}
          >
            <circle
              cx="60"
              cy="60"
              r={radius}
              fill="none"
              strokeWidth="9"
              className="stroke-muted"
            />
            {fill &&
              segments.map((segment) => {
                const length =
                  (Math.min(segment.value, fill.contextLength) /
                    fill.contextLength) *
                  circumference;
                const dash = Math.max(
                  0,
                  Math.min(length, circumference - offset),
                );
                const element = (
                  <circle
                    key={segment.key}
                    cx="60"
                    cy="60"
                    r={radius}
                    fill="none"
                    strokeWidth="9"
                    stroke={segment.color}
                    strokeDasharray={`${dash} ${circumference}`}
                    strokeDashoffset={-offset}
                    className="transition-[stroke-dasharray,stroke-dashoffset] duration-500"
                  />
                );
                offset += dash;
                return element;
              })}
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span
              className={cn(
                "font-heading text-ui-25 font-semibold leading-none tabular-nums @max-5xl/monitor:text-ui-13",
                percent == null
                  ? "text-muted-foreground/60"
                  : "text-foreground",
              )}
            >
              {percent == null
                ? "–"
                : `${percent < 10 ? percent.toFixed(1) : Math.round(percent)}%`}
            </span>
            <span className="mt-1 text-ui-11 text-muted-foreground @max-5xl/monitor:hidden">
              {fill
                ? `of ${formatTokens(fill.contextLength)}`
                : "no request yet"}
            </span>
          </div>
        </div>
        <ul className="flex min-w-36 flex-1 flex-col gap-2 text-ui-12 @max-5xl/monitor:grid @max-5xl/monitor:gap-x-6 @max-5xl/monitor:gap-y-1.5 @max-5xl/monitor:text-ui-11 @md/page:@max-5xl/monitor:grid-cols-2">
          {(fill
            ? segments
            : [
                {
                  key: "cached",
                  label: "Cached prompt",
                  value: null,
                  color: COLORS.tertiary,
                },
                {
                  key: "prompt",
                  label: "New prompt",
                  value: null,
                  color: COLORS.secondary,
                },
                {
                  key: "output",
                  label: "Output",
                  value: null,
                  color: COLORS.primary,
                },
              ]
          ).map((segment) => (
            <li key={segment.key} className="flex items-center gap-2">
              <span
                className="size-2 shrink-0 rounded-full"
                style={{ backgroundColor: segment.color }}
              />
              <span className="text-muted-foreground">{segment.label}</span>
              <span className="ml-auto tabular-nums text-foreground">
                {formatTokens(segment.value)}
              </span>
            </li>
          ))}
          <li className={cn("flex items-center gap-2 border-t pt-2 @max-5xl/monitor:border-0 @max-5xl/monitor:pt-0", DIVIDER)}>
            <span className="size-2 shrink-0 rounded-full bg-muted" />
            <span className="text-muted-foreground">Free</span>
            <span className="ml-auto tabular-nums text-foreground">
              {fill
                ? formatTokens(Math.max(0, fill.contextLength - used))
                : "–"}
            </span>
          </li>
        </ul>
      </div>
    </section>
  );
}

const STATUS_DOT: Record<RequestStatus, string> = {
  "In flight": "bg-muted-foreground/60 animate-pulse",
  Reading: "bg-cyan-500 animate-pulse",
  Generating: "bg-blue-500 animate-pulse",
  Done: "bg-emerald-500",
  "Max tokens": "bg-amber-500",
  Stopped: "bg-muted-foreground/60",
  Error: "bg-red-500",
};

const WIDE_COLUMNS = new Set(["Cached", "First token", "Duration"]);
const WIDE_ONLY = "@max-2xl/page:hidden";
const OVERVIEW_ROWS = 6;
const NARROW_ROWS = 4;
const DETAILED_ROWS = 12;

function RequestsCard({
  api,
  detailed,
}: {
  api: ApiMonitorResponse | null;
  detailed: boolean;
}): ReactElement {
  useTimeFormat();
  const [showAll, setShowAll] = useState(false);
  const all = recentRequests(api, Number.POSITIVE_INFINITY);
  const limit = detailed
    ? showAll
      ? all.length
      : DETAILED_ROWS
    : OVERVIEW_ROWS;
  const entries = all.slice(0, limit);
  const totals = requestTotals(all);
  const manyModels = new Set(all.map((entry) => entry.model)).size > 1;
  const recordingOff = api?.logging_enabled === false;
  const headers = [
    "Time",
    "Status",
    "Prompt",
    "Cached",
    "Output",
    "Tok/s",
    "First token",
    "Duration",
  ];
  const summary = [
    totals.outputRate != null
      ? `${formatTokPerSec(totals.outputRate)} tok/s generation`
      : null,
    totals.promptRate != null
      ? `${formatTokPerSec(totals.promptRate, 0)} tok/s prompt reading`
      : null,
    totals.reusedTokens > 0
      ? `${formatTokens(totals.reusedTokens)} prompt tokens reused from cache in ${totals.reusedRequests} of them`
      : null,
  ].filter(Boolean);
  return (
    <section
      aria-label="Recent requests"
      className={cn(SURFACE, "flex min-w-0 flex-col overflow-hidden")}
    >
      <div className="flex items-center justify-between gap-3 px-5 pt-4 pb-3 @max-5xl/monitor:px-3 @max-5xl/monitor:pt-3 @max-5xl/monitor:pb-2">
        <h2 className="text-ui-13 font-medium text-foreground">
          Recent requests
        </h2>
        <div className="flex items-center gap-3">
          {detailed && all.length > DETAILED_ROWS && (
            <button
              type="button"
              onClick={() => setShowAll((value) => !value)}
              className="text-ui-12 text-muted-foreground transition-colors hover:text-foreground"
            >
              {showAll ? "Show fewer" : `Show all ${all.length}`}
            </button>
          )}
          <Link
            to="/api-monitor"
            className="group/link inline-flex items-center gap-1 text-ui-12 text-muted-foreground transition-colors hover:text-foreground"
          >
            Open API monitor
            <HugeiconsIcon
              icon={ChevronRightStandardIcon}
              strokeWidth={1.75}
              className="size-3.5 transition-transform group-hover/link:translate-x-0.5"
            />
          </Link>
        </div>
      </div>
      {entries.length === 0 ? (
        <p className="px-5 pb-8 pt-6 text-center text-ui-12 text-muted-foreground @max-5xl/monitor:px-3 @max-5xl/monitor:pt-2 @max-5xl/monitor:pb-4">
          {recordingOff
            ? "Request recording is off in API settings."
            : "Chats and API calls show up here as they run."}
        </p>
      ) : (
        <div
          className={cn(
            "min-w-0 overflow-x-auto pb-2",
            showAll &&
              "max-h-[calc(480px*var(--ui-space-scale,1))] overflow-y-auto",
          )}
        >
          <table className="w-full border-collapse text-ui-12 @max-2xl/page:text-ui-11 @2xl/page:min-w-[calc(640px*var(--ui-space-scale,1))]">
            <thead>
              <tr className="text-left text-ui-11 text-muted-foreground">
                {headers.map((header, index) => (
                  <th
                    key={header}
                    scope="col"
                    className={cn(
                      "px-3 pb-2 font-normal first:pl-5 last:pr-5 @max-5xl/monitor:first:pl-3 @max-5xl/monitor:px-2",
                      index >= 2 && "text-right",
                      WIDE_COLUMNS.has(header) && WIDE_ONLY,
                    )}
                  >
                    {header}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {entries.map((entry, index) => {
                const status = requestStatus(entry);
                const running = entry.status === "running";
                const rate = running
                  ? entry.live_tok_per_sec
                  : entry.tok_per_sec;
                const output = running
                  ? entry.live_completion_tokens
                  : entry.completion_tokens;
                return (
                  <tr
                    key={entry.id}
                    className={cn(
                      "border-t tabular-nums transition-colors hover:bg-muted/40",
                      !detailed && index >= NARROW_ROWS && "@max-5xl/monitor:hidden",
                      DIVIDER,
                    )}
                  >
                    <td className="whitespace-nowrap py-2 pr-3 pl-5 text-muted-foreground @max-5xl/monitor:py-1.5 @max-5xl/monitor:pr-2 @max-5xl/monitor:pl-3">
                      {formatClock(entry.started_at * 1000)}
                    </td>
                    <td className="px-3 py-2 @max-5xl/monitor:px-2 @max-5xl/monitor:py-1.5">
                      <span className="flex items-center gap-1.5 whitespace-nowrap">
                        <span
                          className={cn(
                            "size-1.5 rounded-full",
                            STATUS_DOT[status],
                          )}
                        />
                        <span
                          className={cn(
                            "text-foreground",
                            status === "Error" &&
                              "text-red-600 dark:text-red-400",
                          )}
                          title={entry.error ?? undefined}
                        >
                          {status}
                        </span>
                        {(manyModels || !detailed) && (
                          <span
                            className="max-w-40 @max-2xl/page:max-w-24 @max-md/page:hidden truncate font-mono text-ui-11 text-muted-foreground"
                            title={entry.model}
                          >
                            {entry.model}
                          </span>
                        )}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-right text-foreground @max-5xl/monitor:px-2 @max-5xl/monitor:py-1.5">
                      {formatTokens(entry.prompt_tokens)}
                    </td>
                    <td className={cn("px-3 py-2 text-right text-muted-foreground", WIDE_ONLY)}>
                      {formatTokens(entry.cached_prompt_tokens)}
                    </td>
                    <td className="px-3 py-2 text-right text-foreground @max-5xl/monitor:px-2 @max-5xl/monitor:py-1.5">
                      {formatTokens(output)}
                    </td>
                    <td className="px-3 py-2 text-right text-foreground @max-5xl/monitor:px-2 @max-5xl/monitor:py-1.5">
                      {formatTokPerSec(rate)}
                    </td>
                    <td className={cn("px-3 py-2 text-right text-muted-foreground", WIDE_ONLY)}>
                      {formatMs(entry.ttft_ms)}
                    </td>
                    <td className={cn("py-2 pr-5 pl-3 text-right text-muted-foreground", WIDE_ONLY)}>
                      {formatMs(entry.duration_ms)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      {detailed && totals.finished > 1 && summary.length > 0 && (
        <p
          className={cn(
            "border-t px-5 py-3 text-ui-11 text-muted-foreground",
            DIVIDER,
          )}
        >
          {`Across ${totals.finished} finished requests: ${summary.join(" · ")}.`}
        </p>
      )}
    </section>
  );
}

const TOGGLE_PILL =
  "flex h-8 shrink-0 items-center gap-2.5 rounded-full border border-border/60 pr-1.5 pl-3 text-ui-12 font-medium text-foreground";

function RecordHistoryToggle(): ReactElement | null {
  const t = useT();
  const status = useKnownHistoryStatus();
  const descriptionId = useId();
  const [busy, setBusy] = useState(false);
  if (!status) {
    return null;
  }
  const label = t("settings.resources.monitorHistoryShort");
  const description = t("settings.resources.monitorHistoryDescription", {
    seconds: status.step_s,
    days: status.keep_days,
  });
  const toggle = async (): Promise<void> => {
    setBusy(true);
    try {
      await useMonitorHistoryStore.getState().setEnabled(!status.enabled);
    } catch (error) {
      toast.error(t("settings.resources.monitorHistoryError"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  };
  return (
    <ToolbarTooltip
      label={
        <span className="block max-w-64">{description}</span>
      }
    >
      <div className={TOGGLE_PILL}>
        <button
          type="button"
          className="cap-centered"
          disabled={busy}
          onClick={() => void toggle()}
        >
          {label}
        </button>
        <Switch
          className="scale-[0.8]"
          aria-label={label}
          aria-describedby={descriptionId}
          checked={status.enabled}
          disabled={busy}
          onCheckedChange={() => void toggle()}
        />
        <span id={descriptionId} className="sr-only">
          {description}
        </span>
      </div>
    </ToolbarTooltip>
  );
}

function LiveMonitorToggle(): ReactElement {
  const isOpen = useMonitorOverlayStore((state) => state.isOpen);
  const setIsOpen = useMonitorOverlayStore((state) => state.setIsOpen);
  const t = useT();
  const label = t("settings.resources.floatingWindow");
  return (
    <div
      className={TOGGLE_PILL}
      title="Show a small live card on every other page"
    >
      <button
        type="button"
        className="cap-centered"
        onClick={() => setIsOpen(!isOpen)}
      >
        {label}
      </button>
      <Switch
        className="scale-[0.8]"
        aria-label={label}
        checked={isOpen}
        onCheckedChange={setIsOpen}
      />
    </div>
  );
}

const ICON_BUTTON =
  "inline-flex size-8 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground aria-pressed:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";

export function IconButton({
  label,
  icon,
  onClick,
  pressed,
  sizePx = 18,
}: {
  label: string;
  icon: IconSvgElement | LucideIcon;
  onClick: () => void;
  pressed?: boolean;
  sizePx?: number;
}): ReactElement {
  const LucideGlyph = icon as LucideIcon;
  const glyph = {
    strokeWidth: 1.75,
    className: "size-[calc(var(--icon-px)*var(--ui-space-scale,1))]",
    style: { "--icon-px": `${sizePx}px` } as CSSProperties,
  };
  return (
    <ToolbarTooltip label={label}>
      <button
        type="button"
        onClick={onClick}
        aria-label={label}
        aria-pressed={pressed}
        className={ICON_BUTTON}
      >
        {Array.isArray(icon) ? (
          <HugeiconsIcon icon={icon} {...glyph} />
        ) : (
          <LucideGlyph {...glyph} />
        )}
      </button>
    </ToolbarTooltip>
  );
}

function CopySummaryButton({ build }: { build: () => string }): ReactElement {
  const { copied, copy } = useCopyFeedback();
  return (
    <IconButton
      label={copied ? "Copied" : "Copy summary"}
      icon={copied ? Tick02Icon : Copy01Icon}
      onClick={() => void copy(build())}
    />
  );
}

/** Another open monitor keeps the store moving while this view is paused. */
function useLiveReadings(paused: boolean) {
  const live = useLiveMonitorStore();
  const [wasPaused, setWasPaused] = useState(false);
  const [held, setHeld] = useState<typeof live | null>(null);
  if (paused !== wasPaused) {
    setWasPaused(paused);
    setHeld(paused ? live : null);
  }
  return held ?? live;
}

export function useMonitorCards(
  view: MonitorView,
  userPaused: boolean,
  hidden = false,
) {
  const paused = userPaused || hidden;
  useTimeFormat();
  const temperatureUnit = useTemperatureUnit();
  const detailed = view === "detailed";
  const customMinutes = useMonitorWindowStore((state) => state.customMinutes);
  const historyStatus = useHistoryStatus();
  const hasHistory = historyAvailable(historyStatus);
  const windowMs = selectedWindowMs(
    useMonitorWindowStore((state) => state.windowMs),
    customMinutes,
    hasHistory,
  );
  const recorded = useRecordedHistory(windowMs, hasHistory, {
    paused: userPaused,
    hidden,
  });
  const setWindowMs = useMonitorWindowStore((state) => state.setWindowMs);
  const windowOptions = monitorWindows(customMinutes, hasHistory).map((value) => ({
    value,
    label: windowLabel(value),
  }));
  useLiveMonitorPolling(
    pageRefreshMs(useMonitorWindowStore((state) => state.refreshMs)),
    paused,
  );
  const {
    samples: allSamples,
    system,
    counters,
    api,
    failures,
    energyWh: energyTotals,
  } = useLiveReadings(paused);
  const now = latest(allSamples)?.t ?? Date.now();
  const history = useMemo(
    () =>
      recorded &&
      recordedSamples(
        recorded,
        new Map(
          monitorGpus(system).map((gpu) => [recordedGpuKey(system, gpu), gpu.key]),
        ),
      ),
    [recorded, system],
  );
  const samples = useMemo(() => {
    if (hasHistory && windowMs >= DAY_MS) {
      return endNow(
        samplesInWindow(history ?? [], now, windowMs),
        latest(allSamples),
        (recorded?.bucket_s ?? 0) * 1000,
      );
    }
    const live = history ? fillGaps(allSamples, history) : allSamples;
    return thinSamples(samplesInWindow(live, now, windowMs), MAX_CHART_POINTS);
  }, [allSamples, hasHistory, history, now, recorded, windowMs]);
  const phase = modelPhase(api);
  const status = headerStatus(phase, failures, paused);
  const gpus = monitorGpus(system);
  const unified = gpus.length > 0 && gpus.every((gpu) => gpu.vramTotalGb === null);
  const [npuStatus] = useNpuStatus();
  const dropouts = useGpuDropouts(system);
  const npu = system ? npuCard(npuStatus, [], system.npu_load_percent) : null;
  const fill = contextFill(api);
  const stale = failures >= 2;
  const models = detailed ? modelRows(api) : [];
  const totals = requestTotals(recentRequests(api, Number.POSITIVE_INFINITY));
  const energyValues = Object.values(energyTotals);
  const energy =
    energyValues.length > 0
      ? energyValues.reduce((sum, wh) => sum + wh, 0)
      : null;

  const widgets: MonitorWidget[] = [
    {
      id: "model",
      title: "Model",
      span: 4,
      element: (
        <ModelCard
          api={api}
          phase={phase}
          samples={samples}
          windowMs={windowMs}
        />
      ),
    },
  ];
  if (detailed && models.length > 1) {
    widgets.push({
      id: "models",
      title: "Models",
      span: 4,
      element: <ModelsTable rows={models} />,
    });
  }
  for (const gpu of gpus) {
    widgets.push({
      id: `gpu-${gpu.key}`,
      title: gpu.label ?? gpu.name,
      span: 1,
      element: (
        <GpuCard
          gpu={gpu}
          energy={energyTotals[gpu.key] ?? null}
          samples={samples}
          windowMs={windowMs}
        />
      ),
    });
  }
  for (const drop of dropouts) {
    widgets.push({
      id: `gpu-dropout-${drop.pci_id}`,
      title: shortCardName(drop.name),
      span: 1,
      element: <GpuDropoutCard drop={drop} />,
    });
  }
  if (gpus.length === 0 && (dropouts.length === 0 || unusableGpuNames(system).length > 0)) {
    widgets.push({
      id: "gpu",
      title: "GPU",
      span: 1,
      element: <NoGpuCard system={system} />,
    });
  }
  if (npu) {
    widgets.push({
      id: "npu",
      title: npu.name,
      span: 1,
      element: <NpuMetricCard npu={npu} />,
    });
  }
  widgets.push(
    {
      id: "cpu",
      title: "CPU",
      span: 1,
      element: (
        <CpuCard
          system={system}
          counters={counters}
          samples={samples}
          windowMs={windowMs}
        />
      ),
    },
    {
      id: "memory",
      title: unified ? "Unified memory" : "Memory",
      span: 1,
      element: (
        <MemoryCard
          system={system}
          unified={unified}
          samples={samples}
          windowMs={windowMs}
        />
      ),
    },
  );
  widgets.push({
    id: "io",
    title: "Disk and network",
    span: 1,
    element: (
      <IoCard
        system={system}
        counters={counters}
        samples={samples}
        windowMs={windowMs}
      />
    ),
  });
  if (detailed) {
    widgets.push(
      ...sensorWidgets({
        energy: energyTotals,
        gpus,
        counters,
        samples,
        windowMs,
        temperatureUnit,
      }),
      {
        id: "session",
        title: "Session readings",
        span: 4,
        element: (
          <SessionStrip totals={totals} energy={energy} counters={counters} />
        ),
      },
    );
  }
  widgets.push(
    {
      id: "context",
      title: "Context window",
      span: 1,
      wideWhenNarrow: true,
      element: (
        <ContextRing
          fill={fill}
          showModel={
            new Set(
              recentRequests(api, Number.POSITIVE_INFINITY).map(
                (entry) => entry.model,
              ),
            ).size > 1
          }
        />
      ),
    },
    {
      id: "requests",
      title: "Recent requests",
      span: 3,
      element: <RequestsCard api={api} detailed={detailed} />,
    },
  );
  if (detailed) {
    widgets.push({
      id: "system",
      title: "System",
      span: 4,
      element: <SystemSection counters={counters} />,
    });
  }

  return {
    widgets,
    status,
    stale,
    windowMs,
    windowOptions,
    setWindowMs,
    summary: () => monitorSummary({ api, system, counters, gpus: gpus.map((gpu) => gpu.device), at: new Date() }),
  };
}

export function MonitorPage(): ReactElement {
  const [paused, setPaused] = useState(false);
  const [view, setView] = useMonitorView();
  const { widgets, status, stale, windowMs, windowOptions, setWindowMs, summary } =
    useMonitorCards(view, paused);
  const [editing, setEditing] = useState(false);

  useEffect(() => {
    if (!editing) {
      return;
    }
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        setEditing(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [editing]);

  return (
    <main className="monitor-page mx-auto flex w-full max-w-6xl 3xl:page-wide flex-col gap-5 page-top px-6 pb-10 max-sm:px-4 sm:px-10">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="page-title font-heading">
              Monitor
            </h1>
            <span
              className="glass-inset inline-flex items-center gap-1.5 rounded-full border border-border/50 bg-muted/40 px-2.5 py-0.5 text-ui-12 font-medium text-foreground dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]"
              aria-live="polite"
            >
              <LiveDot tone={status.tone} />
              {status.label}
            </span>
          </div>
          <p className="text-sm text-muted-foreground">
            Live hardware and model activity on this machine.
          </p>
        </div>
        <div className="flex w-full flex-wrap items-center gap-2">
          <Segmented
            legend="View"
            value={view}
            options={VIEW_OPTIONS}
            onChange={setView}
          />
          <Segmented
            legend="Time window"
            value={windowMs}
            options={windowOptions}
            onChange={setWindowMs}
          />
          <div className="flex flex-wrap items-center gap-2 sm:ml-auto">
            <LiveMonitorToggle />
            <RecordHistoryToggle />
            <div className="flex items-center gap-0.5">
              <CopySummaryButton build={summary} />
              <IconButton
                label={paused ? "Resume" : "Pause"}
                icon={paused ? PlayIcon : PauseIcon}
                sizePx={paused ? 16.5 : 18}
                pressed={paused}
                onClick={() => setPaused((value) => !value)}
              />
              <IconButton
                label={editing ? "Done customizing" : "Customize layout"}
                icon={Edit03Icon}
                pressed={editing}
                onClick={() => setEditing((value) => !value)}
              />
              <IconButton
                label="System settings"
                icon={Settings01Icon}
                sizePx={19}
                onClick={() =>
                  useSettingsDialogStore.getState().openDialog("resources")
                }
              />
            </div>
          </div>
        </div>
      </header>

      {editing && (
        <LayoutEditBar widgets={widgets} onDone={() => setEditing(false)} />
      )}

      <div
        className={cn(
          MONITOR_ROOT,
          "flex flex-col gap-5 transition-opacity",
          stale && "opacity-60",
        )}
      >
        <MonitorGrid widgets={widgets} editing={editing} />
        {!editing && (
          <HiddenCardsHint widgets={widgets} onShow={() => setEditing(true)} />
        )}
      </div>
    </main>
  );
}
