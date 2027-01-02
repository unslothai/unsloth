// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { useLocale } from "@/i18n";
import type { ReactElement } from "react";
import { type TimeLabel, UsageChart } from "./usage-chart";
import { ModelMark } from "./usage-model-mark";
import { UsageModelPrice } from "./usage-model-price";
import { KindBar, UsageStat, costLabel, formatAmount } from "./usage-parts";
import {
  LOCAL_PROVIDER,
  type UsageMetric,
  type UsageModel,
  type UsageReport,
  cacheShare,
  cacheUnknownInput,
  chargedPart,
  formatCost,
  providerColors,
  share,
  shareLabel,
} from "./usage-report";

export function UsageModelDialog({
  model,
  report,
  metric,
  timeLabel,
  onPriced,
  onClose,
}: {
  model: UsageModel;
  report: UsageReport;
  metric: UsageMetric;
  timeLabel: TimeLabel;
  onPriced: () => void;
  onClose: () => void;
}): ReactElement {
  const locale = useLocale();
  const provider = report.providers.find(({ id }) => id === model.provider);
  const shown: UsageMetric = model.cost ? metric : "tokens";
  const cached = cacheShare(model);
  return (
    <Dialog open={true} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-3xl">
        <div className="flex min-w-0 flex-col gap-1.5 pr-10">
          <DialogTitle className="flex min-w-0 items-center gap-2.5 text-xl leading-tight">
            <ModelMark model={model} provider={provider} />
            <span className="min-w-0 [overflow-wrap:anywhere]">
              {model.label}
            </span>
          </DialogTitle>
          <DialogDescription>
            {`${provider?.label ?? "Removed provider"} · ${shareLabel(
              share(model, report.totals, shown),
            )} of ${shown}`}
          </DialogDescription>
        </div>
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          <UsageStat
            label="Tokens"
            value={formatAmount(model.totalTokens, "tokens", locale)}
            title={formatAmount(model.totalTokens, "tokens", locale, true)}
          />
          <UsageStat
            label={chargedPart(model) === "all" ? "Charged" : "Estimated cost"}
            value={costLabel(model, model.provider, locale)}
          />
          {model.cost && model.pricedTokens > 0 ? (
            <UsageStat
              label="Per 1M tokens"
              value={formatCost(
                (model.cost.total / model.pricedTokens) * 1e6,
                locale,
              )}
            />
          ) : (
            <UsageStat
              label="Requests"
              value={formatAmount(model.requests, "tokens", locale)}
            />
          )}
          <UsageStat
            label="Input from cache"
            value={cached === null ? "–" : shareLabel(cached)}
            hint={cacheUnknownInput(model) > 0 ? "Where reported" : undefined}
          />
        </div>
        {model.provider === LOCAL_PROVIDER ? null : (
          <UsageModelPrice
            model={model}
            updatedAt={report.pricesUpdatedAt}
            onSaved={onPriced}
          />
        )}
        <UsageChart
          starts={report.series.map(({ start }) => start)}
          lines={[
            {
              id: model.id,
              label: model.label,
              color: providerColors(report.providers)(model.provider),
              values: shown === "cost" ? model.costSeries : model.tokenSeries,
            },
          ]}
          metric={shown}
          timeLabel={timeLabel}
          className="h-[calc(220px*var(--ui-space-scale,1))]"
        />
        <KindBar tokens={model} metric={shown} />
      </DialogContent>
    </Dialog>
  );
}
