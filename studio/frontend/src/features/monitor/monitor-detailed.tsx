// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  formatGiB,
  formatTemperature,
  temperatureLevel,
  temperatureSuffix,
  temperatureValue,
} from "@/components/monitor-details";
import type { MonitorGpu } from "@/components/monitor-cards";
import { type TranslationKey, useT } from "@/i18n";
import "@/i18n/en/surfaces";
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
  type RequestTotals,
  formatTokens,
} from "./live-history";
import type { MonitorWidget } from "./monitor-grid";
import {
  COLORS,
  CardChart,
  DIVIDER,
  MetricCard,
  SURFACE,
  formatTokPerSec,
} from "./monitor-parts";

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

export function sensorWidgets({
  t,
  energy: energyTotals,
  gpus,
  counters,
  samples,
  windowMs,
  temperatureUnit,
}: {
  t: ReturnType<typeof useT>;
  energy: Readonly<Record<string, number>>;
  gpus: readonly MonitorGpu[];
  counters: LiveCounters | null;
  samples: readonly MonitorSample[];
  windowMs: number;
  temperatureUnit: TemperatureUnit;
}): MonitorWidget[] {
  const cards: MonitorWidget[] = [];
  const cpuTemp = counters?.cpu.temperature_c ?? null;
  if (cpuTemp != null || samples.some((sample) => sample.cpuTempC != null)) {
    cards.push({
      id: "cpu-temp",
      title: t("monitorPage.cpuTemperature"),
      span: 1,
      element: (
        <MetricCard
          testId="monitor-cpu-temperature"
          icon={TemperatureIcon}
          title={t("monitorPage.cpuTemperature")}
          value={
            cpuTemp == null
              ? "–"
              : String(temperatureValue(cpuTemp, temperatureUnit))
          }
          unit={temperatureSuffix(temperatureUnit)}
          caption={
            <span className={temperatureTone(cpuTemp)}>
              {counters?.cpu.name ?? t("settings.resources.liveMonitor.cpu")}
            </span>
          }
          chart={
            <CardChart
              label={t("monitorPage.overTime", { name: t("monitorPage.cpuTemperature") })}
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
                value == null ? "–" : formatTemperature(value, temperatureUnit)
              }
            />
          }
        />
      ),
    });
  }
  for (const { key, device, label, name: cardName, vramTotalGb: total } of gpus) {
    const name = label ?? (gpus.length > 1 ? cardName : "GPU");
    const temperature = device.temperature_c ?? null;
    const power = device.power_draw_w ?? null;
    const limit = device.power_limit_w ?? null;
    const temps = gpuSeries(samples, key, (gpu) => gpu.temperatureC);
    const watts = gpuSeries(samples, key, (gpu) => gpu.powerW);
    if (temperature != null || temps.some((value) => value != null)) {
      cards.push({
        id: `${key}-temp`,
        title: t("monitorPage.gpuTemperature", { gpu: name }),
        span: 1,
        element: (
          <MetricCard
            testId="monitor-gpu-temperature"
            icon={TemperatureIcon}
            title={t("monitorPage.gpuTemperature", { gpu: name })}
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
                label={t("monitorPage.overTime", {
                  name: t("monitorPage.gpuTemperature", { gpu: name }),
                })}
                samples={samples}
                windowMs={windowMs}
                max={100}
                series={[
                  { label: t("settings.resources.liveMonitor.temperature"), color: COLORS.warm, values: temps },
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
    if (power != null || watts.some((value) => value != null)) {
      const energy = energyTotals[key] ?? null;
      const peak = Math.max(0, ...watts.map((value) => value ?? 0));
      cards.push({
        id: `${key}-power`,
        title: t("monitorPage.gpuPower", { gpu: name }),
        span: 1,
        element: (
          <MetricCard
            testId="monitor-gpu-power"
            icon={ZapIcon}
            title={t("monitorPage.gpuPower", { gpu: name })}
            badge={
              energy != null
                ? t("monitorPage.wattHours", { value: energy.toFixed(energy < 1 ? 2 : 1) })
                : undefined
            }
            value={power == null ? "–" : String(Math.round(power))}
            unit={limit != null ? `/ ${Math.round(limit)} W` : "W"}
            caption={
              limit != null && power != null
                ? t("monitorPage.ofLimit", { percent: Math.round((power / limit) * 100) })
                : t("monitorPage.powerDraw")
            }
            chart={
              <CardChart
                label={t("monitorPage.overTime", { name: t("monitorPage.gpuPower", { gpu: name }) })}
                samples={samples}
                windowMs={windowMs}
                max={limit ?? Math.max(10, Math.ceil(peak * 1.2))}
                series={[
                  { label: t("settings.resources.liveMonitor.power"), color: COLORS.tertiary, values: watts },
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
        id: `${key}-vram`,
        title: t("monitorPage.gpuVram", { gpu: name }),
        span: 1,
        element: (
          <MetricCard
            testId="monitor-gpu-vram"
            icon={RamMemoryIcon}
            title={t("monitorPage.gpuVram", { gpu: name })}
            value={used == null ? "–" : used.toFixed(1)}
            unit={`/ ${formatGiB(total)}`}
            caption={
              used != null
                ? t("monitorPage.percentInUse", { percent: Math.round((used / total) * 100) })
                : device.name
            }
            chart={
              <CardChart
                label={t("monitorPage.overTime", { name: t("monitorPage.gpuVram", { gpu: name }) })}
                samples={samples}
                windowMs={windowMs}
                max={total}
                series={[
                  {
                    label: t("settings.resources.liveMonitor.vram"),
                    color: COLORS.secondary,
                    values: gpuSeries(samples, key, (gpu) => gpu.vramUsedGb),
                  },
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
  counters,
}: {
  totals: RequestTotals;
  energy: number | null;
  counters: LiveCounters | null;
}): ReactElement {
  const t = useT();
  const load = counters?.cpu.load_average;
  const items: { label: string; value: string; hint?: string }[] = [
    {
      label: t("monitorPage.tokensGenerated"),
      value: formatTokens(totals.outputTokens),
      hint: t("monitorPage.inFinished", { count: totals.finished }),
    },
    {
      label: t("monitorPage.averageGeneration"),
      value:
        totals.outputRate == null
          ? "–"
          : `${formatTokPerSec(totals.outputRate)} tok/s`,
      hint: t("monitorPage.weighted"),
    },
    {
      label: t("monitorPage.averagePrompt"),
      value:
        totals.promptRate == null
          ? "–"
          : `${formatTokPerSec(totals.promptRate, 0)} tok/s`,
      hint: t("monitorPage.newTokensOnly"),
    },
    {
      label: t("monitorPage.cacheReuse"),
      value: formatTokens(totals.reusedTokens),
      hint: t("monitorPage.reusedIn", {
        count: totals.reusedRequests,
        total: totals.finished,
      }),
    },
    {
      label: t("monitorPage.gpuEnergy"),
      value:
        energy == null
          ? "–"
          : `${energy < 1 ? energy.toFixed(2) : energy.toFixed(1)} Wh`,
      hint: t("monitorPage.whileOpen"),
    },
    {
      label: t("monitorPage.loadAverage"),
      value: load ? load[0].toFixed(2) : "–",
      hint: load
        ? t("monitorPage.loadAverages", {
            five: load[1].toFixed(2),
            fifteen: load[2].toFixed(2),
          })
        : t("monitorPage.notReported"),
    },
  ];
  return (
    <section
      aria-label={t("monitorPage.sessionReadings")}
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

const MODEL_COLUMNS: readonly TranslationKey[] = [
  "monitorPage.model",
  "monitorPage.inFlight",
  "monitorPage.unknownPhase",
  "monitorPage.requests",
  "monitorPage.latestRate",
  "monitorPage.averageRate",
  "monitorPage.promptRate",
  "monitorPage.reused",
];

export function ModelsTable({
  rows,
}: { rows: readonly ModelRow[] }): ReactElement {
  const t = useT();
  return (
    <section
      aria-label={t("monitorPage.models")}
      className={cn(SURFACE, "flex min-w-0 flex-col overflow-hidden")}
    >
      <h2 className="px-5 pt-4 pb-3 text-ui-13 font-medium text-foreground">
        {t("monitorPage.models")}
      </h2>
      <div className="min-w-0 overflow-x-auto pb-2">
        <table className="w-full min-w-[calc(640px*var(--ui-space-scale,1))] border-collapse text-ui-12">
          <thead>
            <tr className="text-left text-ui-11 text-muted-foreground">
              {MODEL_COLUMNS.map((header, index) => (
                <th
                  key={header}
                  scope="col"
                  className={cn(
                    "px-3 pb-2 font-normal first:pl-5 last:pr-5",
                    index > 0 && "text-right",
                  )}
                >
                  {t(header)}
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
                  {row.unknownPhase}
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
  const t = useT();
  const software = counters?.software;
  const startedAt = counters?.process?.started_at;
  const processes = counters?.process?.processes ?? [];
  const facts = [
    {
      label: t("monitorPage.uptime"),
      value:
        startedAt != null && counters
          ? formatUptime(Math.max(0, counters.sampled_at - startedAt))
          : null,
    },
    { label: "Studio", value: software?.studio },
    { label: UNSLOTH_LLAMA_CPP_NAME, value: software?.llama_cpp },
    { label: t("monitorPage.nvidiaDriver"), value: software?.nvidia_driver },
    { label: "CUDA", value: software?.cuda },
    { label: "ROCm", value: software?.rocm },
    { label: "Python", value: software?.python },
    { label: t("monitorPage.system"), value: software?.os },
  ].filter((fact) => fact.value);
  return (
    <section
      aria-label={t("monitorPage.system")}
      className={cn(
        SURFACE,
        "grid min-w-0 grid-cols-1 overflow-hidden @4xl/page:grid-cols-[minmax(0,calc(320px*var(--ui-space-scale,1)))_minmax(0,1fr)]",
      )}
    >
      <div className="flex flex-col gap-3 p-5">
        <h2 className="text-ui-13 font-medium text-foreground">{t("monitorPage.system")}</h2>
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
          {t("monitorPage.processes", { count: processes.length })}
        </h2>
        <div className="min-w-0 overflow-x-auto pb-2">
          <table className="w-full border-collapse text-ui-12">
            <thead>
              <tr className="text-left text-ui-11 text-muted-foreground">
                {[
                  t("monitorPage.process"),
                  "PID",
                  t("settings.resources.liveMonitor.cpu"),
                  t("settings.resources.liveMonitor.memory"),
                  t("monitorPage.threads"),
                ].map(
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
