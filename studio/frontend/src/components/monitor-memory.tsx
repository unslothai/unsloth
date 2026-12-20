// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Progress } from "@/components/ui/progress";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import {
  STORAGE_COLORS,
  StorageBar,
  type StorageSegment,
} from "@/features/settings/components/storage-overview";
import { formatGiB, type UsageLevel } from "./monitor-details";
import type { MemorySegment } from "./monitor-share";

const LEVEL_FILL: Record<UsageLevel, string> = {
  ok: "bg-control-accent",
  warm: "bg-amber-500",
  hot: "bg-[#df4530] dark:bg-[#ef5b40]",
};

// Under a red theme accent the bar alone cannot say critical, so the number does.
const LEVEL_TEXT: Record<UsageLevel, string> = {
  ok: "text-muted-foreground",
  warm: "text-muted-foreground",
  hot: "text-[#df4530] dark:text-[#ef5b40]",
};

export function MeterRow({
  label,
  title,
  hint,
  readout,
  percent,
  marker,
  level = "ok",
  compact = false,
  children,
  footer,
  testId,
}: {
  label: string;
  title?: string;
  hint?: string;
  readout: string;
  percent?: number | null;
  marker?: number | null;
  level?: UsageLevel;
  compact?: boolean;
  children?: ReactNode;
  footer?: ReactNode;
  testId?: string;
}) {
  const row = (
    <div className={compact ? "space-y-1" : "space-y-1.5"} data-testid={testId}>
      <div className={cn("flex items-baseline justify-between gap-x-3 gap-y-1 text-ui-12 leading-4", marker !== undefined && "flex-wrap")}>
        <span className="min-w-0 truncate font-medium text-foreground" title={title}>
          {label}
        </span>
        <span
          className={cn(
            "tabular-nums",
            marker !== undefined ? "min-w-0 ml-auto text-right [overflow-wrap:anywhere]" : "shrink-0",
            LEVEL_TEXT[typeof percent === "number" ? level : "ok"],
          )}
        >
          {readout}
        </span>
      </div>
      {percent !== undefined && (
        <div className="relative">
          <Progress
            value={Math.max(0, Math.min(100, percent ?? 0))}
            aria-label={label}
            aria-valuetext={marker !== undefined ? readout : undefined}
            className={compact ? "h-1" : "h-1.5"}
            indicatorClassName={cn("rounded-full", LEVEL_FILL[level])}
          />
          {marker != null && (
            <span
              aria-hidden="true"
              className="pointer-events-none absolute -top-0.5 h-2 w-0.5 -translate-x-1/2 rounded-full bg-foreground ring-1 ring-background"
              style={{ left: `${marker}%` }}
            />
          )}
        </div>
      )}
      {children}
      {footer && (
        <div className="space-y-0.5 text-ui-11 leading-4 text-muted-foreground">
          {footer}
        </div>
      )}
    </div>
  );
  if (!hint) {
    return row;
  }
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>{row}</TooltipTrigger>
      <TooltipContent side="left" sideOffset={12} className="max-w-56">
        {hint}
      </TooltipContent>
    </Tooltip>
  );
}

// Settings' storage palette, read inside a function: a module-scope read can hit the chat import cycle.
function segmentColor(kind: MemorySegment["kind"], modelIndex: number): string {
  switch (kind) {
    case "model":
      return [
        STORAGE_COLORS.yellow,
        STORAGE_COLORS.orange,
        STORAGE_COLORS.green,
        STORAGE_COLORS.blue,
      ][Math.min(modelIndex, 3)];
    case "unsloth":
      return STORAGE_COLORS.yellow;
    case "app":
      return STORAGE_COLORS.purple;
    case "free":
      return STORAGE_COLORS.free;
    default:
      return STORAGE_COLORS.other;
  }
}

export function MemoryShareBar({
  segments,
  noModels = false,
  legend = "inline",
}: {
  segments: MemorySegment[];
  noModels?: boolean;
  legend?: "inline" | "list";
}) {
  const t = useT();
  const label = (segment: MemorySegment) => {
    switch (segment.kind) {
      case "model":
        return segment.name ?? "";
      case "app":
        return t("settings.resources.liveMonitor.unslothApp");
      case "unsloth":
        return t("settings.resources.liveMonitor.unsloth");
      case "other":
        return t("settings.resources.liveMonitor.otherApps");
      case "unattributed":
        return t("settings.resources.liveMonitor.otherInUse");
      case "free":
        return t("settings.resources.liveMonitor.freeLabel");
    }
  };
  let model = 0;
  const storageSegments: StorageSegment[] = segments.map((segment) => ({
    key: segment.id,
    label: label(segment),
    bytes: segment.gb,
    value: formatGiB(segment.gb),
    color: segmentColor(segment.kind, segment.kind === "model" ? model++ : 0),
  }));
  return (
    <div className="space-y-1.5" data-testid="monitor-share-bar">
      <StorageBar
        segments={storageSegments}
        legend={legend === "inline" ? "inline" : false}
        barClassName="h-1.5 rounded-full"
      />
      {legend === "list" && (
        <div className="space-y-0.5 text-ui-11 leading-4 text-muted-foreground">
          {storageSegments.map((segment) => (
            <div key={segment.key} className="flex items-center gap-1.5">
              <span className={cn("size-1.5 shrink-0 rounded-full", segment.color)} />
              <span className="min-w-0 flex-1 truncate" title={segment.label}>
                {segment.label}
              </span>
              <span className="shrink-0 tabular-nums">{segment.value}</span>
            </div>
          ))}
        </div>
      )}
      {noModels && (
        <div
          className="text-ui-11 leading-4 text-muted-foreground"
          data-testid="monitor-no-models"
        >
          {t("settings.resources.liveMonitor.noModelLoaded")}
        </div>
      )}
    </div>
  );
}
