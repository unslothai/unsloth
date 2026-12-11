// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatGiB, temperatureLevel } from "@/components/monitor-details";
import type { GpuDevice } from "@/hooks/use-system";
import { cn } from "@/lib/utils";
import {
  Layers01Icon,
  TemperatureIcon,
  ZapIcon,
} from "@hugeicons/core-free-icons";
import type { ReactElement } from "react";
import {
  type LiveCounters,
  type ModelRow,
  type MonitorSample,
  type RequestTotals,
  energyWh,
  formatTokens,
} from "./live-history";
import {
  COLORS,
  CardChart,
  DIVIDER,
  MetricCard,
  SURFACE,
  formatTokPerSec,
} from "./monitor-parts";
import { gpuKey } from "./use-live-monitor";

function gpuSeries(
  samples: readonly MonitorSample[],
  key: string,
  pick: (gpu: MonitorSample["gpus"][number]) => number | null,
): (number | null)[] {
  return samples.map((sample) => {
    const gpu = sample.gpus.find((entry) => entry.key === key);
    return gpu ? pick(gpu) : null;
  });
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

/** Temperature, power and VRAM history per card; a reading the card never reports gets no card. */
export function SensorCards({
  devices,
  unified,
  counters,
  samples,
  windowMs,
}: {
  devices: readonly GpuDevice[];
  unified: boolean;
  counters: LiveCounters | null;
  samples: readonly MonitorSample[];
  windowMs: number;
}): ReactElement | null {
  const cards: ReactElement[] = [];
  const many = devices.length > 1;
  const cpuTemp = counters?.cpu.temperature_c ?? null;
  if (cpuTemp != null || samples.some((sample) => sample.cpuTempC != null)) {
    cards.push(
      <MetricCard
        key="cpu-temp"
        testId="monitor-cpu-temperature"
        icon={TemperatureIcon}
        tint={COLORS.tertiary}
        title="CPU temperature"
        value={cpuTemp == null ? "–" : String(Math.round(cpuTemp))}
        unit="°C"
        caption={
          <span className={temperatureTone(cpuTemp)}>
            {counters?.cpu.name ?? "Processor"}
          </span>
        }
        chart={
          <CardChart
            label="CPU temperature over time"
            samples={samples}
            windowMs={windowMs}
            max={100}
            series={[
              {
                label: "CPU",
                color: COLORS.tertiary,
                values: samples.map((sample) => sample.cpuTempC),
              },
            ]}
            formatValue={(value) =>
              value == null ? "–" : `${Math.round(value)}°C`
            }
          />
        }
      />,
    );
  }
  devices.forEach((device, position) => {
    const key = gpuKey(device, position);
    const name = many ? `GPU ${position + 1}` : "GPU";
    const temperature = device.temperature_c ?? null;
    const power = device.power_draw_w ?? null;
    const limit = device.power_limit_w ?? null;
    const temps = gpuSeries(samples, key, (gpu) => gpu.temperatureC);
    const watts = gpuSeries(samples, key, (gpu) => gpu.powerW);
    if (temperature != null || temps.some((value) => value != null)) {
      cards.push(
        <MetricCard
          key={`${key}-temp`}
          testId="monitor-gpu-temperature"
          icon={TemperatureIcon}
          tint={COLORS.warm}
          title={`${name} temperature`}
          value={temperature == null ? "–" : String(Math.round(temperature))}
          unit="°C"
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
                { label: "Temperature", color: COLORS.warm, values: temps },
              ]}
              formatValue={(value) =>
                value == null ? "–" : `${Math.round(value)}°C`
              }
            />
          }
        />,
      );
    }
    if (power != null || watts.some((value) => value != null)) {
      const energy = energyWh(samples, key);
      const peak = Math.max(0, ...watts.map((value) => value ?? 0));
      cards.push(
        <MetricCard
          key={`${key}-power`}
          testId="monitor-gpu-power"
          icon={ZapIcon}
          tint={COLORS.tertiary}
          title={`${name} power`}
          badge={
            energy != null
              ? `${energy < 1 ? energy.toFixed(2) : energy.toFixed(1)} Wh used`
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
              max={limit ?? Math.max(10, Math.ceil(peak * 1.2))}
              series={[
                { label: "Power", color: COLORS.tertiary, values: watts },
              ]}
              formatValue={(value) =>
                value == null ? "–" : `${Math.round(value)} W`
              }
            />
          }
        />,
      );
    }
    const total = device.memory_total_gb ?? 0;
    if (!unified && total > 0) {
      const used = device.vram_used_gb ?? null;
      cards.push(
        <MetricCard
          key={`${key}-vram`}
          testId="monitor-gpu-vram"
          icon={Layers01Icon}
          tint={COLORS.secondary}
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
                  values: gpuSeries(samples, key, (gpu) => gpu.vramUsedGb),
                },
              ]}
              formatValue={(value) => (value == null ? "–" : formatGiB(value))}
            />
          }
        />,
      );
    }
  });
  if (cards.length === 0) {
    return null;
  }
  return (
    <div className="grid grid-cols-1 gap-5 @2xl/page:grid-cols-2 @5xl/page:grid-cols-4">
      {cards}
    </div>
  );
}

export function SessionStrip({
  totals,
  energy,
  counters,
}: {
  totals: RequestTotals;
  energy: number | null;
  counters: LiveCounters | null;
}): ReactElement {
  const load = counters?.cpu.load_average;
  const items: { label: string; value: string; hint?: string }[] = [
    {
      label: "Tokens generated",
      value: formatTokens(totals.outputTokens),
      hint: `in ${totals.finished} finished ${totals.finished === 1 ? "request" : "requests"}`,
    },
    {
      label: "Average generation",
      value:
        totals.outputRate == null
          ? "–"
          : `${formatTokPerSec(totals.outputRate)} tok/s`,
      hint: "weighted by reply length",
    },
    {
      label: "Average prompt reading",
      value:
        totals.promptRate == null
          ? "–"
          : `${formatTokPerSec(totals.promptRate, 0)} tok/s`,
      hint: "new prompt tokens only",
    },
    {
      label: "Prompt cache reuse",
      value: formatTokens(totals.reusedTokens),
      hint: `tokens, in ${totals.reusedRequests} of ${totals.finished} requests`,
    },
    {
      label: "GPU energy",
      value:
        energy == null
          ? "–"
          : `${energy < 1 ? energy.toFixed(2) : energy.toFixed(1)} Wh`,
      hint: "while Monitor was open",
    },
    {
      label: "Load average",
      value: load ? load[0].toFixed(2) : "–",
      hint: load
        ? `last minute; ${load[1].toFixed(2)} over 5, ${load[2].toFixed(2)} over 15`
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
}: { rows: readonly ModelRow[] }): ReactElement {
  const headers = [
    "Model",
    "Active",
    "Queued",
    "Requests",
    "Latest tok/s",
    "Average tok/s",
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
              {headers.map((header, index) => (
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
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr
                key={row.model}
                className={cn("border-t tabular-nums", DIVIDER)}
              >
                <td
                  className="max-w-0 truncate py-2 pr-3 pl-5 font-mono text-ui-11 text-foreground"
                  title={row.model}
                >
                  {row.model}
                </td>
                <td className="px-3 py-2 text-right text-foreground">
                  {row.running}
                </td>
                <td className="px-3 py-2 text-right text-muted-foreground">
                  {row.queued}
                </td>
                <td className="px-3 py-2 text-right text-foreground">
                  {row.requests}
                </td>
                <td className="px-3 py-2 text-right text-foreground">
                  {formatTokPerSec(row.lastRate)}
                </td>
                <td className="px-3 py-2 text-right text-foreground">
                  {formatTokPerSec(row.totals.outputRate)}
                </td>
                <td className="px-3 py-2 text-right text-muted-foreground">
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
