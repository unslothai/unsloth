// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { historyKey } from "./use-live-monitor";
import {
  formatGiB,
  formatTemperature,
  temperatureLevel,
  temperatureSuffix,
  temperatureValue,
} from "@/components/monitor-details";
import type { MonitorGpu } from "@/components/monitor-cards";
import { UNSLOTH_LLAMA_CPP_NAME } from "@/lib/llama-cpp-name";
import type { TemperatureUnit } from "@/lib/temperature-unit";
import { cn } from "@/lib/utils";
import {
  RamMemoryIcon,
  TemperatureIcon,
  ZapIcon,
} from "@hugeicons/core-free-icons";
import type { ReactElement } from "react";
import {
  type LiveCounters,
  type ModelRow,
  type MonitorSample,
  sampleGpu,
  type RequestTotals,
  formatTokens,
  modelDisplay,
} from "./live-history";
import type { MonitorWidget } from "./monitor-grid";
import {
  COLORS,
  CardChart,
  DIVIDER,
  MetricCard,
  ModelSwatch,
  PrecisionBadge,
  SURFACE,
  formatTokPerSec,
  peakSeries,
} from "./monitor-parts";

function gpuSeries(
  samples: readonly MonitorSample[],
  key: string,
  pick: (gpu: MonitorSample["gpus"][number]) => number | null,
): (number | null)[] {
  return samples.map((sample) => {
    const gpu = sampleGpu(sample, key);
    return gpu ? pick(gpu) : null;
  });
}

function gpuPeaks(
  samples: readonly MonitorSample[],
  key: string,
  field: "vramUsedGb" | "temperatureC" | "powerW",
): (number | null | undefined)[] {
  return samples.map((sample) => sampleGpu(sample, key)?.peak?.[field]);
}

export function formatMonitorWh(wh: number, estimated = false, liveWindow?: string): string {
  const value = `${estimated ? "≈" : ""}${wh.toFixed(wh < 1 ? 2 : 1)} Wh`;
  return liveWindow ? `Live ${liveWindow} · ${value}` : value;
}

function temperatureTone(celsius: number | null): string | undefined {
  if (celsius == null) {
    return undefined;
  }
  const level = temperatureLevel(celsius);
  return level === "hot"
    ? "text-red-600 dark:text-red-400"
    : level === "warm"
      ? "text-amber-600 dark:text-amber-400"
      : undefined;
}

export function sensorWidgets({
  packageRows,
  latestCpu,
  liveWindow,
  energy: energyTotals,
  estimatedGpus,
  cpuWh,
  powerLabel,
  temperatureLabel,
  gpus,
  counters,
  samples,
  windowMs,
  temperatureUnit,
}: {
  packageRows: readonly MonitorSample[];
  latestCpu: MonitorSample | undefined;
  liveWindow?: string;
  cpuWh: number | null;
  powerLabel: string;
  temperatureLabel: string;
  energy: Readonly<Record<string, number>>;
  estimatedGpus?: ReadonlySet<string>;
  gpus: readonly MonitorGpu[];
  counters: LiveCounters | null;
  samples: readonly MonitorSample[];
  windowMs: number;
  temperatureUnit: TemperatureUnit;
}): MonitorWidget[] {
  const cards: MonitorWidget[] = [];
  const cpuTemp = latestCpu?.cpuTempC ?? null;
  if (cpuTemp != null || samples.some((sample) => sample.cpuTempC != null)) {
    cards.push({
      id: "cpu-temp",
      title: temperatureLabel,
      span: 1,
      element: (
        <MetricCard
          testId="monitor-cpu-temperature"
          icon={TemperatureIcon}
          title={temperatureLabel}
          value={
            cpuTemp == null
              ? "–"
              : String(temperatureValue(cpuTemp, temperatureUnit))
          }
          unit={temperatureSuffix(temperatureUnit)}
          caption={
            <span className={temperatureTone(cpuTemp)}>
              {counters?.cpu.name ?? "Processor"}
            </span>
          }
          chart={
            <CardChart
              label={temperatureLabel}
              samples={samples}
              windowMs={windowMs}
              max={100}
              series={[
                {
                  label: "CPU",
                  color: COLORS.tertiary,
                  sensor: "cpuTempC",
                  values: samples.map((sample) => sample.cpuTempC),
                },
              ]}
              formatValue={(value) =>
                value == null ? "–" : formatTemperature(value, temperatureUnit)
              }
            />
          }
        />
      ),
    });
  }
  const cpuWatts = packageRows.map((sample) => sample.cpuPowerW ?? null);
  const draw = latestCpu?.cpuPowerW;
  if (draw != null || cpuWatts.some((value) => value != null)) {
    const peaks = packageRows.map((sample) => sample.peak?.cpuPowerW);
    const peak = Math.max(0, ...[...cpuWatts, ...peaks].map((value) => value ?? 0));
    cards.push({
      id: "cpu-power",
      title: powerLabel,
      span: 1,
      element: (
        <MetricCard
          testId="monitor-cpu-power"
          icon={ZapIcon}
          title={powerLabel}
          badge={cpuWh == null ? undefined : formatMonitorWh(cpuWh, false, liveWindow)}
          value={draw == null ? "–" : String(Math.round(draw))}
          unit="W"
          chart={
            <CardChart
              label={powerLabel}
              samples={packageRows}
              windowMs={windowMs}
              max={Math.max(10, Math.ceil(peak))}
              series={[
                { label: powerLabel, color: COLORS.tertiary, sensor: "cpuPowerW", values: cpuWatts },
                ...peakSeries(COLORS.tertiary, peaks),
              ]}
              formatValue={(value) => value == null ? "–" : `${Math.round(value)} W`}
            />
          }
        />
      ),
    });
  }
  for (const {
    key: slot,
    device,
    label,
    name: cardName,
    vramTotalGb: total,
  } of gpus) {
    const name = label ?? (gpus.length > 1 ? cardName : "GPU");
    const key = historyKey(slot, device);
    const temperature = device.temperature_c ?? null;
    const power = device.power_draw_w ?? null;
    const limit = device.power_limit_w ?? null;
    const temps = gpuSeries(samples, key, (gpu) => gpu.temperatureC);
    const watts = gpuSeries(samples, key, (gpu) => gpu.powerW);
    if (temperature != null || temps.some((value) => value != null)) {
      cards.push({
        id: `${slot}-temp`,
        title: `${name} temperature`,
        span: 1,
        element: (
          <MetricCard
            testId="monitor-gpu-temperature"
            icon={TemperatureIcon}
            title={`${name} temperature`}
            value={
              temperature == null
                ? "–"
                : String(temperatureValue(temperature, temperatureUnit))
            }
            unit={temperatureSuffix(temperatureUnit)}
            caption={
              <span className={temperatureTone(temperature)}>
                {device.name ?? "GPU"}
              </span>
            }
            chart={
              <CardChart
                label={`${name} temperature over time`}
                samples={samples}
                windowMs={windowMs}
                max={100}
                series={[
                  { label: "Temperature", color: COLORS.warm, sensor: "temperatureC:" + key, values: temps },
                  ...peakSeries(COLORS.warm, gpuPeaks(samples, key, "temperatureC")),
                ]}
                formatValue={(value) =>
                  value == null
                    ? "–"
                    : formatTemperature(value, temperatureUnit)
                }
              />
            }
          />
        ),
      });
    }
    if (power != null || watts.some((value) => value != null)) {
      const energy = energyTotals[key] ?? null;
      const peaks = gpuPeaks(samples, key, "powerW");
      const peak = Math.max(0, ...[...watts, ...peaks].map((value) => value ?? 0));
      cards.push({
        id: `${slot}-power`,
        title: `${name} power`,
        span: 1,
        element: (
          <MetricCard
            testId="monitor-gpu-power"
            icon={ZapIcon}
            title={`${name} power`}
            badge={
              energy != null
                ? `${formatMonitorWh(energy, estimatedGpus?.has(key), liveWindow)} used`
                : undefined
            }
            value={power == null ? "–" : String(Math.round(power))}
            unit={limit != null ? `/ ${Math.round(limit)} W` : "W"}
            caption={
              limit != null && power != null
                ? `${Math.round((power / limit) * 100)}% of the limit`
                : "Power draw"
            }
            chart={
              <CardChart
                label={`${name} power over time`}
                samples={samples}
                windowMs={windowMs}
                max={Math.max(peak, limit ?? Math.max(10, Math.ceil(peak * 1.2)))}
                series={[
                  { label: "Power", color: COLORS.tertiary, sensor: "powerW:" + key, values: watts },
                  ...peakSeries(COLORS.tertiary, peaks),
                ]}
                formatValue={(value) =>
                  value == null ? "–" : `${Math.round(value)} W`
                }
              />
            }
          />
        ),
      });
    }
    if (total !== null) {
      const used = device.vram_used_gb ?? null;
      cards.push({
        id: `${slot}-vram`,
        title: `${name} VRAM`,
        span: 1,
        element: (
          <MetricCard
            testId="monitor-gpu-vram"
            icon={RamMemoryIcon}
            title={`${name} VRAM`}
            value={used == null ? "–" : used.toFixed(1)}
            unit={`/ ${formatGiB(total)}`}
            caption={
              used != null
                ? `${Math.round((used / total) * 100)}% in use`
                : device.name
            }
            chart={
              <CardChart
                label={`${name} VRAM over time`}
                samples={samples}
                windowMs={windowMs}
                max={total}
                series={[
                  {
                    label: "VRAM",
                    color: COLORS.secondary,
                    sensor: "vramUsedGb:" + key,
                    values: gpuSeries(samples, key, (gpu) => gpu.vramUsedGb),
                  },
                  ...peakSeries(COLORS.secondary, gpuPeaks(samples, key, "vramUsedGb")),
                ]}
                formatValue={(value) =>
                  value == null ? "–" : formatGiB(value)
                }
              />
            }
          />
        ),
      });
    }
  }
  return cards;
}

export function SessionStrip({
  totals,
  energy,
  estimated,
  liveWindow,
  counters,
}: {
  totals: RequestTotals;
  energy: number | null;
  estimated?: boolean;
  liveWindow: string | null;
  counters: LiveCounters | null;
}): ReactElement {
  const load = counters?.cpu.load_average;
  const items: { label: string; value: string; hint?: string }[] = [
    {
      label: "Tokens generated",
      value: formatTokens(totals.outputTokens),
      hint: `in ${totals.finished} recent ${totals.finished === 1 ? "request" : "requests"}`,
    },
    {
      label: "Average generation",
      value:
        totals.outputRate == null
          ? "–"
          : `${formatTokPerSec(totals.outputRate)} tok/s`,
      hint: "recent · decode time",
    },
    {
      label: "Average prompt reading",
      value:
        totals.promptRate == null
          ? "–"
          : `${formatTokPerSec(totals.promptRate, 0)} tok/s`,
      hint: "recent · uncached tokens",
    },
    {
      label: "Prompt cache reuse",
      value: formatTokens(totals.reusedTokens),
      hint: `tokens, in ${totals.reusedRequests} of ${totals.finished} requests`,
    },
    {
      label: "GPU energy",
      value: energy == null ? "–" : formatMonitorWh(energy, estimated),
      hint: liveWindow ? `all GPUs · live ${liveWindow}` : "live samples only",
    },
    {
      label: "Load average",
      value: load ? load[0].toFixed(2) : "–",
      hint: load
        ? `5 min ${load[1].toFixed(2)} · 15 min ${load[2].toFixed(2)}`
        : "not reported on this system",
    },
  ];
  return (
    <section
      aria-label="Session readings"
      className={cn(
        SURFACE,
        "grid grid-cols-2 gap-px overflow-hidden bg-border/60 @3xl/page:grid-cols-3 @5xl/page:grid-cols-6 dark:bg-background",
      )}
    >
      {items.map((item) => (
        <div
          key={item.label}
          className="flex min-w-0 flex-col gap-0.5 bg-card px-5 py-3.5"
        >
          <span className="truncate text-ui-12 text-muted-foreground">
            {item.label}
          </span>
          <span
            className={cn(
              "truncate font-heading text-ui-17 font-semibold tabular-nums",
              item.value === "–"
                ? "text-muted-foreground/60"
                : "text-foreground",
            )}
          >
            {item.value}
          </span>
          <span className="truncate text-ui-11 text-muted-foreground">
            {item.hint}
          </span>
        </div>
      ))}
    </section>
  );
}

export function ModelsTable({
  rows,
  colors,
}: {
  rows: readonly ModelRow[];
  colors: ReadonlyMap<string, string>;
}): ReactElement {
  const showSlots = rows.some((row) => row.queue);
  const headers = [
    "Model",
    "Precision",
    "Context length",
    ...(showSlots ? ["Busy slots"] : []),
    "In flight",
    "Unknown phase",
    "Recent requests",
    "Latest reply tok/s",
    "Avg. reply tok/s",
    "Prompt tok/s",
    "Reused",
  ];
  return (
    <section
      aria-label="Models"
      className={cn(SURFACE, "flex min-w-0 flex-col overflow-hidden")}
    >
      <h2 className="px-5 pt-4 pb-3 text-ui-13 font-medium text-foreground">
        Models
      </h2>
      <div className="min-w-0 overflow-x-auto pb-2">
        <table className="w-full min-w-[calc(640px*var(--ui-space-scale,1))] border-collapse text-ui-12">
          <thead>
            <tr className="text-left text-ui-11 text-muted-foreground">
              {colors.size > 0 && (
                <th scope="col" className="w-px pb-2 pl-5">
                  <span className="sr-only">Chart color</span>
                </th>
              )}
              {headers.map((header, index) => (
                <th
                  key={header}
                  scope="col"
                  className={cn(
                    "px-2 pb-2 font-normal whitespace-nowrap first:pl-5 last:pr-5",
                    index > 1 && "text-right",
                  )}
                >
                  {header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr
                key={row.model}
                className={cn("border-t tabular-nums", DIVIDER)}
              >
                {colors.size > 0 && (
                  <td className="w-px pl-5 align-middle">
                    <ModelSwatch color={colors.get(row.model)} />
                  </td>
                )}
                <th
                  scope="row"
                  className="min-w-48 max-w-96 px-2 py-2 text-left font-mono text-ui-11 font-normal text-foreground first:pl-5 [overflow-wrap:anywhere]"
                  title={row.model}
                >
                  {modelDisplay(row.model).name}
                </th>
                <td className="px-2 py-2">
                  <PrecisionBadge value={modelDisplay(row.model).precision} />
                </td>
                <td
                  className="px-2 py-2 text-right whitespace-nowrap text-foreground"
                  title="Configured context length in tokens"
                >
                  {row.contextLength?.toLocaleString() ?? "–"}
                </td>
                {showSlots && (
                  <td
                    className="px-2 py-2 text-right text-foreground"
                    title={row.queue ? `${row.queue.queued} queued` : undefined}
                  >
                    {row.queue
                      ? `${row.queue.active}/${row.queue.capacity}`
                      : "–"}
                  </td>
                )}
                <td className="px-2 py-2 text-right text-foreground">
                  {row.running}
                </td>
                <td className="px-2 py-2 text-right text-muted-foreground">
                  {row.unknownPhase}
                </td>
                <td className="px-2 py-2 text-right text-foreground">
                  {row.requests}
                </td>
                <td
                  className="px-2 py-2 text-right text-foreground"
                  title="One reply at a time. See the chart for throughput across slots."
                >
                  {formatTokPerSec(row.lastRate)}
                </td>
                <td className="px-2 py-2 text-right text-foreground">
                  {formatTokPerSec(row.totals.outputRate)}
                </td>
                <td className="px-2 py-2 text-right text-muted-foreground">
                  {formatTokPerSec(row.totals.promptRate, 0)}
                </td>
                <td className="py-2 pr-5 pl-3 text-right text-muted-foreground">
                  {formatTokens(row.totals.reusedTokens)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function formatUptime(seconds: number): string {
  const days = Math.floor(seconds / 86_400);
  const hours = Math.floor((seconds % 86_400) / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (days > 0) {
    return `${days}d ${hours}h`;
  }
  if (hours > 0) {
    return `${hours}h ${minutes}m`;
  }
  return minutes > 0
    ? `${minutes}m ${Math.floor(seconds % 60)}s`
    : `${Math.floor(seconds)}s`;
}

function formatBytes(bytes: number): string {
  return bytes >= 1024 ** 3
    ? `${(bytes / 1024 ** 3).toFixed(2)} GiB`
    : `${Math.round(bytes / 1024 ** 2)} MiB`;
}

export function SystemSection({
  counters,
}: {
  counters: LiveCounters | null;
}): ReactElement {
  const software = counters?.software;
  const startedAt = counters?.process?.started_at;
  const processes = counters?.process?.processes ?? [];
  const facts = [
    {
      label: "Studio uptime",
      value:
        startedAt != null && counters
          ? formatUptime(Math.max(0, counters.sampled_at - startedAt))
          : null,
    },
    { label: "Studio", value: software?.studio },
    { label: UNSLOTH_LLAMA_CPP_NAME, value: software?.llama_cpp },
    { label: "NVIDIA driver", value: software?.nvidia_driver },
    { label: "CUDA", value: software?.cuda },
    { label: "ROCm", value: software?.rocm },
    { label: "Python", value: software?.python },
    { label: "System", value: software?.os },
  ].filter((fact) => fact.value);
  return (
    <section
      aria-label="System"
      className={cn(
        SURFACE,
        "grid min-w-0 grid-cols-1 overflow-hidden @4xl/page:grid-cols-[minmax(0,calc(320px*var(--ui-space-scale,1)))_minmax(0,1fr)]",
      )}
    >
      <div className="flex flex-col gap-3 p-5">
        <h2 className="text-ui-13 font-medium text-foreground">System</h2>
        <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
          {facts.map((fact) => (
            <div key={fact.label} className="flex min-w-0 flex-col gap-0.5">
              <dt className="truncate text-ui-11 text-muted-foreground">
                {fact.label}
              </dt>
              <dd
                className="truncate text-ui-13 text-foreground tabular-nums"
                title={fact.value ?? undefined}
              >
                {fact.value}
              </dd>
            </div>
          ))}
        </dl>
      </div>
      <div
        className={cn(
          "flex min-w-0 flex-col border-t @4xl/page:border-t-0 @4xl/page:border-l",
          DIVIDER,
        )}
      >
        <h2 className="px-5 pt-4 pb-3 text-ui-13 font-medium text-foreground">
          {processes.length === 1
            ? "1 Unsloth process"
            : `${processes.length} Unsloth processes`}
        </h2>
        <div className="min-w-0 overflow-x-auto pb-2">
          <table className="w-full border-collapse text-ui-12">
            <thead>
              <tr className="text-left text-ui-11 text-muted-foreground">
                {["Process", "PID", "CPU", "Memory", "Threads"].map(
                  (header, index) => (
                    <th
                      key={header}
                      scope="col"
                      className={cn(
                        "px-3 pb-2 font-normal first:pl-5 last:pr-5",
                        index > 0 && "text-right",
                      )}
                    >
                      {header}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {processes.map((process) => (
                <tr
                  key={process.pid}
                  className={cn("border-t tabular-nums", DIVIDER)}
                >
                  <td className="max-w-0 truncate py-2 pr-3 pl-5 font-mono text-ui-11 text-foreground">
                    {process.name}
                  </td>
                  <td className="px-3 py-2 text-right text-muted-foreground">
                    {process.pid}
                  </td>
                  <td className="px-3 py-2 text-right text-foreground">
                    {process.cpu_percent == null
                      ? "–"
                      : `${process.cpu_percent.toFixed(1)}%`}
                  </td>
                  <td className="px-3 py-2 text-right text-foreground">
                    {formatBytes(process.rss_bytes)}
                  </td>
                  <td className="py-2 pr-5 pl-3 text-right text-muted-foreground">
                    {process.threads}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
