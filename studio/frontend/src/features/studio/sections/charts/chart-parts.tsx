// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import { useT } from "@/i18n";
import { type ComponentProps, type ReactElement, useMemo } from "react";
import { CartesianGrid } from "recharts";
import { formatAxisMetric, formatStepTick } from "./utils";

// A new step redraws every chart: a part that is the same element as before is skipped.
export const CHART_GRID = (
  <CartesianGrid vertical={false} strokeDasharray="3 3" />
);
export const CHART_LEGEND = <ChartLegend content={<ChartLegendContent />} />;

export const stepTickFormatter = (value: unknown): string =>
  formatStepTick(Number(value));
export const metricTickFormatter = (value: unknown): string =>
  formatAxisMetric(Number(value));

/** `formatter` must keep its identity between steps. */
export function useStepTooltip(
  formatter: ComponentProps<typeof ChartTooltipContent>["formatter"],
): ReactElement {
  const t = useT();
  return useMemo(
    () => (
      <ChartTooltip
        content={
          <ChartTooltipContent
            labelFormatter={(_value, payload) =>
              t("studio.charts.step", {
                step: payload?.[0]?.payload?.step ?? "",
              })
            }
            formatter={formatter}
          />
        }
      />
    ),
    [formatter, t],
  );
}
