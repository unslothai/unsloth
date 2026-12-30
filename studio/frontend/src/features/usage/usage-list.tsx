// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { useLocale } from "@/i18n";
import { cn } from "@/lib/utils";
import { type ReactElement, useState } from "react";
import type { TimeLabel } from "./usage-chart";
import { ModelMark } from "./usage-model-mark";
import { costLabel, formatAmount } from "./usage-parts";
import {
  type BreakdownBy,
  LOCAL_PROVIDER,
  type UsageMetric,
  type UsageReport,
  type UsageTokens,
  amount,
  busyPeriods,
  byAmount,
  providerColors,
} from "./usage-report";

const FIRST_ROWS = 8;
const NUMBER = "w-20 shrink-0 text-right tabular-nums max-sm:w-15";

interface Item {
  id: string;
  label: string;
  detail?: string | null;
  tokens: UsageTokens;
  color: string;
  cost: string;
  mark?: ReactElement;
}

function useItems(
  report: UsageReport,
  by: BreakdownBy,
  metric: UsageMetric,
  timeLabel: TimeLabel,
): Item[] {
  const locale = useLocale();
  const neutral = "var(--muted-foreground)";
  if (by === "time") {
    return busyPeriods(report).map((tokens) => ({
      id: String(tokens.start),
      label: timeLabel(tokens.start, true),
      tokens,
      color: neutral,
      cost: tokens.cost ? costLabel(tokens, undefined, locale) : "–",
    }));
  }
  if (by === "models") {
    const color = providerColors(report.providers);
    const providers = new Map(report.providers.map((row) => [row.id, row]));
    return byAmount(report.models, metric).map((row) => ({
      id: row.id,
      label: row.label,
      detail: providers.get(row.provider)?.label,
      tokens: row,
      color: color(row.provider),
      cost: costLabel(row, row.provider, locale),
      mark: <ModelMark model={row} provider={providers.get(row.provider)} />,
    }));
  }
  return byAmount(report[by], metric).map((row) => ({
    id: row.id,
    label: row.label,
    detail: row.detail === row.label ? null : row.detail,
    tokens: row,
    color: neutral,
    cost: row.cost ? costLabel(row, LOCAL_PROVIDER, locale) : "–",
  }));
}

function UsageItem({
  item,
  fill,
  metric,
  onOpen,
}: {
  item: Item;
  fill: number;
  metric: UsageMetric;
  onOpen?: () => void;
}): ReactElement {
  const locale = useLocale();
  const count = (value: number) => formatAmount(value, "tokens", locale);
  const { tokens } = item;
  const content = (
    <>
      <span
        aria-hidden={true}
        className="absolute inset-y-0 left-0 right-49 max-sm:right-37"
      >
        <span
          className="block h-full min-w-1 rounded-xl"
          style={{
            width: `${fill * 100}%`,
            backgroundColor: `color-mix(in oklab, ${item.color} 14%, transparent)`,
          }}
        />
      </span>
      {item.mark ? <span className="relative flex">{item.mark}</span> : null}
      <span className="relative flex min-w-0 flex-1 flex-col">
        <span className="truncate text-ui-13 font-medium text-foreground">
          {item.label}
        </span>
        <span className="truncate text-ui-12 tabular-nums text-muted-foreground">
          {item.detail ? (
            <span className="max-sm:hidden">{`${item.detail} · `}</span>
          ) : null}
          {`${count(tokens.requests)} ${tokens.requests === 1 ? "request" : "requests"}`}
          <span className="max-sm:hidden">
            {` · ${count(tokens.inputTokens)} in, ${count(tokens.outputTokens)} out`}
          </span>
        </span>
      </span>
      <span
        className={cn(
          NUMBER,
          "relative text-ui-13",
          metric === "tokens"
            ? "font-medium text-foreground"
            : "text-muted-foreground",
        )}
        title={formatAmount(tokens.totalTokens, "tokens", locale, true)}
      >
        {count(tokens.totalTokens)}
      </span>
      <span
        className={cn(
          NUMBER,
          "relative text-ui-13",
          metric === "cost" && tokens.cost
            ? "font-medium text-foreground"
            : "text-muted-foreground",
        )}
      >
        {item.cost}
      </span>
    </>
  );
  const row =
    "relative flex w-full min-w-0 items-center gap-3 rounded-xl px-3 py-2 text-left";
  return onOpen ? (
    <button
      type="button"
      title={`Show details for ${item.label}`}
      onClick={onOpen}
      className={cn(
        row,
        "cursor-pointer transition-colors hover:bg-accent/50 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
      )}
    >
      {content}
    </button>
  ) : (
    <div className={row}>{content}</div>
  );
}

export function UsageList({
  report,
  metric,
  timeLabel,
  onModel,
}: {
  report: UsageReport;
  metric: UsageMetric;
  timeLabel: TimeLabel;
  onModel: (id: string) => void;
}): ReactElement {
  const [chosen, setBy] = useState<BreakdownBy>("models");
  const [all, setAll] = useState(false);
  const hasApi = report.keys.length > 0;
  const by =
    hasApi || chosen === "models" || chosen === "time" ? chosen : "models";
  const items = useItems(report, by, metric, timeLabel);
  const most = Math.max(...items.map(({ tokens }) => amount(tokens, metric)));
  return (
    <section aria-label="Usage breakdown" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-3">
        <SegmentedControl
          ariaLabel="Break down by"
          value={by}
          options={[
            { value: "models", label: "Models" },
            {
              value: "time",
              label: report.resolution === "hour" ? "Hours" : "Days",
            },
            ...(hasApi
              ? ([
                  { value: "keys", label: "API keys" },
                  { value: "endpoints", label: "Endpoints" },
                ] as const)
              : []),
          ]}
          onValueChange={(next) => {
            setBy(next);
            setAll(false);
          }}
          className={cn("max-w-full", hasApi ? "w-88" : "w-44")}
        />
        <span
          aria-hidden={true}
          className="ml-auto flex gap-3 pr-3 text-ui-12 text-muted-foreground max-sm:hidden"
        >
          <span className={NUMBER}>Tokens</span>
          <span className={NUMBER}>Cost</span>
        </span>
      </div>
      {by === "keys" || by === "endpoints" ? (
        <p className="px-3 text-ui-12 text-muted-foreground">
          API requests only.
        </p>
      ) : null}
      <ul className="flex flex-col gap-1">
        {(all ? items : items.slice(0, FIRST_ROWS)).map((item) => (
          <li key={item.id}>
            <UsageItem
              item={item}
              fill={most > 0 ? amount(item.tokens, metric) / most : 0}
              metric={metric}
              onOpen={item.mark ? () => onModel(item.id) : undefined}
            />
          </li>
        ))}
      </ul>
      {items.length > FIRST_ROWS ? (
        <Button
          type="button"
          size="sm"
          variant="ghost"
          className="self-center rounded-full text-muted-foreground"
          onClick={() => setAll(!all)}
        >
          {all ? "Show fewer" : `Show all ${items.length}`}
        </Button>
      ) : null}
    </section>
  );
}
