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
  ApiMonitorResponse,
} from "@/features/chat/types/api";
import { useMonitorOverlayStore } from "@/features/settings/stores/monitor-overlay-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import type { SystemInfoResponse } from "@/hooks/use-system";
import {
  type MonitorGpu,
  monitorGpus,
  npuCard,
  shortCardName,
  unusableGpuNames,
} from "@/components/monitor-cards";
import { useNpuStatus } from "@/features/npu";
import { type TranslationKey, useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { Settings01Icon } from "@/lib/hugeicons-derived";
import { Copy01Icon } from "@/lib/copy-icon";
import { PauseIcon } from "@/lib/media-control-icons";
import { PlayIcon } from "@/lib/play-icon";
import { Tick02Icon } from "@/lib/tick-icon";
import { useTimeFormat } from "@/lib/time-format";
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
  niceCeiling,
  partialRateCoverage,
  recentRequests,
  requestStatus,
  requestTotals,
  samplesInWindow,
  thinSamples,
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
  formatClock,
  formatMs,
  formatTokPerSec,
  latest,
} from "./monitor-parts";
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

const MAX_CHART_POINTS = 900;
const USAGE_TEXT = {
  ok: undefined,
  warm: "text-amber-600 dark:text-amber-400",
  hot: "text-red-600 dark:text-red-400",
} as const;

type HeaderStatus = {
  label: TranslationKey;
  tone: "live" | "busy" | "warn" | "idle" | "error";
};

function headerStatus(
  phase: ModelPhase,
  failures: number,
  paused: boolean,
): HeaderStatus {
  if (paused) {
    return { label: "monitorPage.paused", tone: "idle" };
  }
  if (failures >= 2) {
    return { label: "monitorPage.reconnecting", tone: "error" };
  }
  switch (phase.kind) {
    case "generating":
      return { label: "monitorPage.generating", tone: "busy" };
    case "prefill":
      return { label: "monitorPage.reading", tone: "busy" };
    case "loading":
      return { label: "monitorPage.loading", tone: "warn" };
    case "busy":
      return { label: "monitorPage.inFlight", tone: "busy" };
    case "ready":
      return { label: "monitorPage.ready", tone: "live" };
    default:
      return { label: "monitorPage.live", tone: "live" };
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
  const t = useT();
  if (phase.kind === "prefill") {
    const percent = phase.percent;
    return (
      <div className="flex w-full max-w-72 flex-col gap-1.5">
        <div className="flex items-baseline justify-between gap-3 text-ui-12">
          <span className="text-foreground">{t("monitorPage.readingPrompt")}</span>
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
      phase.tokens != null ? t("monitorPage.tokens", { count: formatTokens(phase.tokens) }) : null,
      phase.rate != null ? `${formatTokPerSec(phase.rate)} tok/s` : null,
    ].filter(Boolean);
    const coverage = partialRateCoverage(phase);
    return (
      <div className="flex w-full max-w-72 flex-col gap-1.5" aria-live="polite">
        <div className="flex items-baseline justify-between gap-3 text-ui-12">
          <span className="flex items-center gap-2 text-foreground">
            <LiveDot tone="busy" />
            {coverage
              ? t("monitorPage.rateCoverage", { coverage })
              : phase.streams > 1
                ? t("monitorPage.repliesStreaming", { count: phase.streams })
                : t("monitorPage.streamingReply")}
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
      ? finished.tok_per_sec != null
        ? t("monitorPage.lastReplyRate", {
            count: formatTokens(finished.completion_tokens),
            rate: formatTokPerSec(finished.tok_per_sec),
          })
        : t("monitorPage.lastReplyTokens", {
            count: formatTokens(finished.completion_tokens),
          })
      : null;
  const text =
    phase.kind === "loading"
      ? phase.progress != null
        ? t("monitorPage.loadingPercent", { percent: Math.round(phase.progress) })
        : t("monitorPage.loadingModel")
      : phase.kind === "busy"
        ? t("monitorPage.inFlightNoRate")
        : phase.kind === "ready"
          ? (last ?? t("monitorPage.waiting"))
          : t("monitorPage.loadToSee");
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
  const t = useT();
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
  const outputInWindow = inWindow.reduce(
    (sum, entry) => sum + (entry.completion_tokens ?? 0),
    0,
  );
  const liveDecode = phase.kind === "generating" ? phase.rate : null;
  const lastDecode = phase.kind === "ready" ? finished?.tok_per_sec : null;
  const coverage = partialRateCoverage(phase);
  const livePrefill =
    phase.kind === "prefill" ? (latest(prefill) ?? null) : null;
  const queue = api?.queue;
  const facts = [
    api?.context_length ? t("monitorPage.contextSize", { count: formatTokens(api.context_length) }) : null,
    queue ? t("monitorPage.slotsBusy", { active: queue.active, capacity: queue.capacity }) : null,
    queue && queue.queued > 0 ? t("monitorPage.queued", { count: queue.queued }) : null,
  ].filter(Boolean);

  return (
    <section
      aria-label={t("monitorPage.model")}
      className={cn(SURFACE, "flex flex-col overflow-hidden")}
    >
      <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-3 px-5 pt-4 pb-3 @max-5xl/monitor:gap-x-4 @max-5xl/monitor:gap-y-1.5 @max-5xl/monitor:px-3 @max-5xl/monitor:pt-3 @max-5xl/monitor:pb-2">
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex min-w-0 flex-col">
            <span className="text-ui-11 text-muted-foreground @max-5xl/monitor:hidden">
              {t("monitorPage.model")}
            </span>
            <span
              className={cn(
                "truncate font-mono text-ui-14 font-medium @max-5xl/monitor:text-ui-12",
                api?.active_model ? "text-foreground" : "text-muted-foreground",
              )}
              title={api?.active_model ?? undefined}
            >
              {api?.active_model ?? t("settings.resources.liveMonitor.noModelLoaded")}
            </span>
            {facts.length > 0 && (
              <span className="truncate text-ui-11 text-muted-foreground tabular-nums">
                {facts.join(" · ")}
              </span>
            )}
          </div>
        </div>
        <PhaseReadout phase={phase} finished={finished} />
      </div>

      <div className="flex flex-col gap-2 px-5 pb-4 @max-5xl/monitor:gap-1 @max-5xl/monitor:px-3 @max-5xl/monitor:pb-2.5">
        <div className="flex items-center gap-4 text-ui-11 text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <span
              className="h-0.5 w-3 rounded-full"
              style={{ backgroundColor: COLORS.primary }}
            />
            {t("monitorPage.generationSpeed")}
          </span>
          <span className="ml-auto tabular-nums">
            {formatTokens(max)} tok/s
          </span>
        </div>
        <div className="relative">
          <TimeSeriesChart
            ariaLabel={t("monitorPage.overTime", { name: t("monitorPage.generationSpeed") })}
            className="h-36 w-full rounded-lg @max-5xl/monitor:h-16"
            times={samples.map((sample) => sample.t)}
            gaps={samples.map((sample) => sample.gap)}
            series={[
              { label: t("monitorPage.generation"), color: COLORS.primary, values: decode },
            ]}
            windowMs={windowMs}
            max={max}
            gridLines={3}
            formatValue={(value) =>
              value == null ? "–" : `${formatTokPerSec(value)} tok/s`
            }
            formatTime={(t) => formatClock(t)}
          />
          {peak === 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-ui-12 text-muted-foreground">
              {api?.active_model
                ? t("monitorPage.sendToSee")
                : t("monitorPage.noTokens")}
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
          label={t("monitorPage.generation")}
          accent={COLORS.primary}
          value={formatTokPerSec(liveDecode ?? lastDecode)}
          unit="tok/s"
          hint={
            liveDecode != null
              ? coverage
                ? t("monitorPage.hintCoverage", { coverage })
                : t("monitorPage.hintLive")
              : lastDecode != null
                ? t("monitorPage.hintLastReply")
                : undefined
          }
        />
        <StatTile
          label={t("monitorPage.promptReading")}
          accent={COLORS.secondary}
          value={formatTokPerSec(
            livePrefill ?? finished?.prompt_tok_per_sec,
            0,
          )}
          unit="tok/s"
          hint={
            livePrefill != null
              ? t("monitorPage.hintLive")
              : finished?.prompt_tok_per_sec != null
                ? t("monitorPage.hintLastReply")
                : undefined
          }
        />
        <StatTile
          label={t("monitorPage.firstToken")}
          value={formatMs(finished?.ttft_ms)}
          hint={finished ? t("monitorPage.hintLastReply") : undefined}
        />
        <StatTile
          label={t("monitorPage.requests")}
          value={String(inWindow.length)}
          hint={t("monitorPage.tokensOut", {
            count: formatTokens(outputInWindow),
            window: windowLabel(windowMs),
          })}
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
  const t = useT();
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
      ? t("monitorPage.coresThreads", { cores: physical, threads: logical })
      : logical > 0
        ? t("monitorPage.cores", { count: logical })
        : null,
  ]
    .filter(Boolean)
    .join(" · ");
  const process = counters?.process?.cpu_percent;
  return (
    <MetricCard
      testId="monitor-cpu"
      icon={CpuIcon}
      title={t("settings.resources.liveMonitor.cpu")}
      badge={
        [
          counters?.cpu.temperature_c != null
            ? formatTemperature(counters.cpu.temperature_c, temperatureUnit)
            : null,
          load ? t("monitorPage.load", { value: load[0].toFixed(2) }) : null,
        ]
          .filter(Boolean)
          .join(" · ") || undefined
      }
      value={usage == null ? "–" : String(Math.round(usage))}
      unit="%"
      caption={<span title={caption}>{caption || " "}</span>}
      chart={
        <CardChart
          label={t("monitorPage.overTime", { name: t("settings.resources.liveMonitor.cpu") })}
          samples={samples}
          windowMs={windowMs}
          max={100}
          series={[
            {
              label: "CPU",
              color: COLORS.primary,
              values: samples.map((s) => s.cpu),
            },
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
          aria-label={cores.map((value) => `${Math.round(value)}%`).join(", ")}
          className="flex h-8 items-end gap-[2px] @max-5xl/monitor:h-5"
        >
          {cores.map((value, index) => (
            <div
              // biome-ignore lint/suspicious/noArrayIndexKey: cores are positional.
              key={index}
              title={`${index + 1}: ${Math.round(value)}%`}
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
          <span>{t("settings.resources.liveMonitor.unsloth")}</span>
          <span className="tabular-nums text-foreground">
            {t("monitorPage.ofMachine", { percent: process.toFixed(1) })}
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
  const t = useT();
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
      title={unified ? t("monitorPage.unifiedMemory") : t("settings.resources.liveMonitor.memory")}
      badge={
        usedPct != null ? (
          <span className={USAGE_TEXT[usageLevel(usedPct)]}>
            {t("monitorPage.percentUsed", { percent: Math.round(usedPct) })}
          </span>
        ) : undefined
      }
      value={used == null || total === 0 ? "–" : used.toFixed(1)}
      unit={`/ ${formatGiB(total)}`}
      caption={
        unified
          ? t("monitorPage.sharedPool")
          : memory
            ? t("monitorPage.available", { value: formatGiB(memory.available_gb) })
            : undefined
      }
      chart={
        <CardChart
          label={t("monitorPage.overTime", { name: t("settings.resources.liveMonitor.memory") })}
          samples={samples}
          windowMs={windowMs}
          max={total || 1}
          series={[
            {
              label: t("monitorPage.inUse"),
              color: COLORS.secondary,
              values: samples.map((s) => s.ramUsedGb),
            },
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
              {t("settings.resources.liveMonitor.unsloth")}{" "}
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
              {t("settings.resources.liveMonitor.otherApps")}{" "}
              <span className="tabular-nums text-foreground">
                {formatGiB(Math.max(0, used - unsloth))}
              </span>
            </span>
          )}
        </div>
      </div>
      {swapTotal > 0 && (
        <Meter
          label={t("settings.resources.liveMonitor.swap")}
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
  const t = useT();
  const temperatureUnit = useTemperatureUnit();
  const { device, vramTotalGb } = gpu;
  const load = device.gpu_utilization_pct ?? null;
  const vramUsed = device.vram_used_gb ?? null;
  const temperature = device.temperature_c ?? null;
  const power = device.power_draw_w ?? null;
  const series = (
    pick: (reading: MonitorSample["gpus"][number]) => number | null,
  ) =>
    samples.map((sample) => {
      const reading = sample.gpus.find((entry) => entry.key === gpu.key);
      return reading ? pick(reading) : null;
    });
  const showsLoad = load != null;
  const showsVram = !showsLoad && vramTotalGb !== null && vramUsed != null;
  const level = temperature != null ? temperatureLevel(temperature) : "ok";
  const link =
    device.pcie_link_gen && device.pcie_link_width
      ? `PCIe ${device.pcie_link_gen}.0 x${device.pcie_link_width}`
      : null;
  const value = showsLoad ? Math.round(load).toString() : (vramUsed?.toFixed(1) ?? "–");
  const unit = showsLoad
    ? t("monitorPage.percentLoad")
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
        gpu.ggufOnly ? t("monitorPage.ggufOnly") : null,
        temperature != null ? (
          <span key="temp" className={USAGE_TEXT[level]}>
            {formatTemperature(temperature, temperatureUnit)}
          </span>
        ) : null,
        power != null ? (
          <span key="power">{`${Math.round(power)} W`}</span>
        ) : null,
        energy != null ? (
          <span key="energy">
            {t("monitorPage.wattHours", { value: energy.toFixed(energy < 1 ? 2 : 1) })}
          </span>
        ) : null,
      ].filter(Boolean)}
      chart={
        <CardChart
          label={t("monitorPage.overTime", { name: gpu.name })}
          samples={samples}
          windowMs={windowMs}
          max={showsLoad ? 100 : (vramTotalGb ?? device.memory_total_gb ?? 1)}
          series={[
            {
              label: showsLoad
                ? t("monitorPage.loadSeries")
                : t("settings.resources.liveMonitor.vram"),
              color: COLORS.warm,
              values: series((reading) => (showsLoad ? reading.load : reading.vramUsedGb)),
            },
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
          label={t("settings.resources.liveMonitor.vram")}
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
          <span>{t("monitorPage.gpuMemoryInUse")}</span>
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
  const t = useT();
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
              ? t("settings.resources.liveMonitor.gpuUnusableDetail")
              : t("monitorPage.noGpu")
            : t("monitorPage.checking")}
        </span>
      }
    />
  );
}

function NpuMetricCard({
  npu,
}: { npu: NonNullable<ReturnType<typeof npuCard>> }): ReactElement {
  const t = useT();
  return (
    <MetricCard
      testId="monitor-npu"
      icon={CpuIcon}
      title={npu.name}
      titleHint={npu.name}
      badge={t("settings.resources.liveMonitor.npu")}
      value={npu.loadPercent === null ? "–" : String(Math.round(npu.loadPercent))}
      unit={t("monitorPage.percentLoad")}
      caption={
        npu.driver
          ? t("settings.resources.liveMonitor.npuDriver", { version: npu.driver })
          : undefined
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
  const t = useT();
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
        ariaLabel={t("monitorPage.overTime", { name: label })}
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
        formatTime={(t) => formatClock(t)}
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
  const t = useT();
  const disk = system?.models_disk ?? system?.disk;
  const read = counters?.disk?.read_bytes_per_s ?? null;
  return (
    <MetricCard
      testId="monitor-io"
      icon={HardDriveIcon}
      title={t("monitorPage.diskNetwork")}
    >
      {disk && disk.total_gb > 0 && (
        <Meter
          label={t("monitorPage.modelsDrive")}
          readout={t("monitorPage.diskFree", {
            free: Math.round(disk.free_gb),
            total: Math.round(disk.total_gb),
          })}
          percent={((disk.total_gb - disk.free_gb) / disk.total_gb) * 100}
          color={
            disk.free_gb / disk.total_gb < 0.1
              ? "var(--destructive)"
              : COLORS.tertiary
          }
        />
      )}
      <IoRow
        label={t("settings.resources.liveMonitor.disk")}
        first={{ label: t("monitorPage.read"), value: read }}
        second={{
          label: t("monitorPage.write"),
          value: counters?.disk?.write_bytes_per_s ?? null,
        }}
        samples={samples}
        windowMs={windowMs}
        pick={(sample) => [sample.diskRead, sample.diskWrite]}
      />
      <IoRow
        label={t("monitorPage.network")}
        first={{
          label: t("monitorPage.netIn"),
          value: counters?.network?.recv_bytes_per_s ?? null,
        }}
        second={{
          label: t("monitorPage.netOut"),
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
  const t = useT();
  const radius = 52;
  const circumference = 2 * Math.PI * radius;
  const segments = fill
    ? [
        {
          key: "cached",
          label: t("monitorPage.cachedPrompt"),
          value: fill.cached,
          color: COLORS.tertiary,
        },
        {
          key: "prompt",
          label: t("monitorPage.newPrompt"),
          value: fill.prompt,
          color: COLORS.secondary,
        },
        {
          key: "output",
          label: t("monitorPage.output"),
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
      aria-label={t("monitorPage.contextWindow")}
      className={cn(SURFACE, "flex flex-col gap-4 p-5 @max-5xl/monitor:gap-2.5 @max-5xl/monitor:p-3")}
    >
      <div className="flex items-baseline justify-between gap-3">
        <h2 className="text-ui-13 font-medium text-foreground">
          {t("monitorPage.contextWindow")}
        </h2>
        <span className="text-ui-11 text-muted-foreground">
          {fill
            ? fill.live
              ? t("monitorPage.liveRequest")
              : t("monitorPage.requestAt", { time: formatClock(fill.entry.started_at * 1000, false) })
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
                ? t("monitorPage.ofTotal", { total: formatTokens(fill.contextLength) })
                : t("monitorPage.noRequest")}
            </span>
          </div>
        </div>
        <ul className="flex min-w-36 flex-1 flex-col gap-2 text-ui-12 @max-5xl/monitor:grid @max-5xl/monitor:gap-x-6 @max-5xl/monitor:gap-y-1.5 @max-5xl/monitor:text-ui-11 @md/page:@max-5xl/monitor:grid-cols-2">
          {(fill
            ? segments
            : [
                {
                  key: "cached",
                  label: t("monitorPage.cachedPrompt"),
                  value: null,
                  color: COLORS.tertiary,
                },
                {
                  key: "prompt",
                  label: t("monitorPage.newPrompt"),
                  value: null,
                  color: COLORS.secondary,
                },
                {
                  key: "output",
                  label: t("monitorPage.output"),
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
            <span className="text-muted-foreground">{t("settings.resources.liveMonitor.freeLabel")}</span>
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

const STATUS_LABEL: Record<RequestStatus, TranslationKey> = {
  "In flight": "monitorPage.inFlight",
  Reading: "monitorPage.statusReading",
  Generating: "monitorPage.generating",
  Done: "monitorPage.statusDone",
  "Max tokens": "monitorPage.statusMaxTokens",
  Stopped: "monitorPage.statusStopped",
  Error: "monitorPage.statusError",
};

const WIDE_COLUMNS: ReadonlySet<TranslationKey> = new Set([
  "monitorPage.colCached",
  "monitorPage.firstToken",
  "monitorPage.colDuration",
] as const);
const REQUEST_COLUMNS: readonly TranslationKey[] = [
  "monitorPage.colTime",
  "monitorPage.colStatus",
  "monitorPage.colPrompt",
  "monitorPage.colCached",
  "monitorPage.output",
  "monitorPage.generation",
  "monitorPage.firstToken",
  "monitorPage.colDuration",
];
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
  const t = useT();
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
  const summary = [
    totals.outputRate != null
      ? t("monitorPage.sumGeneration", { rate: formatTokPerSec(totals.outputRate) })
      : null,
    totals.promptRate != null
      ? t("monitorPage.sumPrompt", { rate: formatTokPerSec(totals.promptRate, 0) })
      : null,
    totals.reusedTokens > 0
      ? t("monitorPage.sumReused", {
          tokens: formatTokens(totals.reusedTokens),
          count: totals.reusedRequests,
        })
      : null,
  ].filter(Boolean);
  return (
    <section
      aria-label={t("monitorPage.recentRequests")}
      className={cn(SURFACE, "flex min-w-0 flex-col overflow-hidden")}
    >
      <div className="flex items-center justify-between gap-3 px-5 pt-4 pb-3 @max-5xl/monitor:px-3 @max-5xl/monitor:pt-3 @max-5xl/monitor:pb-2">
        <h2 className="text-ui-13 font-medium text-foreground">
          {t("monitorPage.recentRequests")}
        </h2>
        <div className="flex items-center gap-3">
          {detailed && all.length > DETAILED_ROWS && (
            <button
              type="button"
              onClick={() => setShowAll((value) => !value)}
              className="text-ui-12 text-muted-foreground transition-colors hover:text-foreground"
            >
              {showAll ? t("monitorPage.showFewer") : t("monitorPage.showAll", { count: all.length })}
            </button>
          )}
          <Link
            to="/api-monitor"
            className="group/link inline-flex items-center gap-1 text-ui-12 text-muted-foreground transition-colors hover:text-foreground"
          >
            {t("monitorPage.openApiMonitor")}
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
            ? t("monitorPage.recordingOff")
            : t("monitorPage.requestsEmpty")}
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
                {REQUEST_COLUMNS.map((header, index) => (
                  <th
                    key={header}
                    scope="col"
                    className={cn(
                      "px-3 pb-2 font-normal first:pl-5 last:pr-5 @max-5xl/monitor:first:pl-3 @max-5xl/monitor:px-2",
                      index >= 2 && "text-right",
                      WIDE_COLUMNS.has(header) && WIDE_ONLY,
                    )}
                  >
                    {header === "monitorPage.generation" ? "Tok/s" : t(header)}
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
                          {t(STATUS_LABEL[status])}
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
          {t("monitorPage.across", { count: totals.finished, details: summary.join(" · ") })}
        </p>
      )}
    </section>
  );
}

function LiveMonitorToggle(): ReactElement {
  const t = useT();
  const isOpen = useMonitorOverlayStore((state) => state.isOpen);
  const setIsOpen = useMonitorOverlayStore((state) => state.setIsOpen);
  const label = t("settings.resources.floatingWindow");
  return (
    <div
      className="flex h-8 shrink-0 items-center gap-2.5 rounded-full border border-border/60 pr-1.5 pl-3 text-ui-12 font-medium text-foreground"
      title={t("monitorPage.floatingHint")}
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
  // The shared play icon is a Lucide component; the rest are Hugeicons data.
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
  const t = useT();
  const { copied, copy } = useCopyFeedback();
  return (
    <IconButton
      label={copied ? t("monitorPage.copied") : t("monitorPage.copySummary")}
      icon={copied ? Tick02Icon : Copy01Icon}
      onClick={() => void copy(build())}
    />
  );
}

/** Another open monitor keeps the store moving, so a paused view holds its last reading. */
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

export function useMonitorCards(view: MonitorView, paused: boolean) {
  const t = useT();
  useTimeFormat();
  const temperatureUnit = useTemperatureUnit();
  const detailed = view === "detailed";
  const customMinutes = useMonitorWindowStore((state) => state.customMinutes);
  const windowMs = selectedWindowMs(
    useMonitorWindowStore((state) => state.windowMs),
    customMinutes,
  );
  const setWindowMs = useMonitorWindowStore((state) => state.setWindowMs);
  const windowOptions = monitorWindows(customMinutes).map((value) => ({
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
  const samples = useMemo(
    () =>
      thinSamples(samplesInWindow(allSamples, now, windowMs), MAX_CHART_POINTS),
    [allSamples, now, windowMs],
  );
  const phase = modelPhase(api);
  const status = headerStatus(phase, failures, paused);
  const gpus = monitorGpus(system);
  const unified = gpus.length > 0 && gpus.every((gpu) => gpu.vramTotalGb === null);
  const [npuStatus] = useNpuStatus();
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
      title: t("monitorPage.model"),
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
      title: t("monitorPage.models"),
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
  if (gpus.length === 0) {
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
      title: t("settings.resources.liveMonitor.cpu"),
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
      title: unified ? t("monitorPage.unifiedMemory") : t("settings.resources.liveMonitor.memory"),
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
    title: t("monitorPage.diskNetwork"),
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
        t,
        energy: energyTotals,
        gpus,
        counters,
        samples,
        windowMs,
        temperatureUnit,
      }),
      {
        id: "session",
        title: t("monitorPage.sessionReadings"),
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
      title: t("monitorPage.contextWindow"),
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
      title: t("monitorPage.recentRequests"),
      span: 3,
      element: <RequestsCard api={api} detailed={detailed} />,
    },
  );
  if (detailed) {
    widgets.push({
      id: "system",
      title: t("monitorPage.system"),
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
  const t = useT();
  const [paused, setPaused] = useState(false);
  const [view, setView] = useMonitorView();
  const { widgets, status, stale, windowMs, windowOptions, setWindowMs, summary } = useMonitorCards(view, paused);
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
              {t("shell.navigation.monitor")}
            </h1>
            <span
              className="glass-inset inline-flex items-center gap-1.5 rounded-full border border-border/50 bg-muted/40 px-2.5 py-0.5 text-ui-12 font-medium text-foreground dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]"
              aria-live="polite"
            >
              <LiveDot tone={status.tone} />
              {t(status.label)}
            </span>
          </div>
          <p className="text-sm text-muted-foreground">
            {t("monitorPage.subtitle")}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 max-sm:w-full max-sm:justify-between">
          <Segmented
            legend={t("monitorPage.view")}
            value={view}
            options={[
              { value: "overview", label: t("monitorPage.overview") },
              { value: "detailed", label: t("monitorPage.detailed") },
            ]}
            onChange={setView}
          />
          <Segmented
            legend={t("monitorPage.timeWindow")}
            value={windowMs}
            options={windowOptions}
            onChange={setWindowMs}
          />
          <LiveMonitorToggle />
          <div className="flex items-center gap-0.5">
            <CopySummaryButton build={summary} />
            <IconButton
              label={paused ? t("monitorPage.resume") : t("monitorPage.pause")}
              icon={paused ? PlayIcon : PauseIcon}
              sizePx={paused ? 16.5 : 18}
              pressed={paused}
              onClick={() => setPaused((value) => !value)}
            />
            <IconButton
              label={editing ? t("monitorPage.customizeDone") : t("monitorPage.customize")}
              icon={Edit03Icon}
              pressed={editing}
              onClick={() => setEditing((value) => !value)}
            />
            <IconButton
              label={t("monitorPage.systemSettings")}
              icon={Settings01Icon}
              sizePx={19}
              onClick={() =>
                useSettingsDialogStore.getState().openDialog("resources")
              }
            />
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
