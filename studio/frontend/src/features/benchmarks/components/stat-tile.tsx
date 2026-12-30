// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import type { ReactElement, ReactNode } from "react";

/** One card, a hairline between its tiles: the API monitor's stat strip. */
export function StatStrip({
  children,
}: {
  children: ReactNode;
}): ReactElement {
  return (
    <div className="@container/stats">
      <div className="elevated-card grid grid-cols-1 overflow-hidden bg-card @sm/stats:auto-cols-fr @sm/stats:grid-flow-col @sm/stats:grid-cols-none">
        {children}
      </div>
    </div>
  );
}

export function StatTile({
  label,
  value,
  unit,
  detail,
  detailTitle,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  detail?: ReactNode;
  detailTitle?: string;
}): ReactElement {
  return (
    <div className="flex min-w-0 flex-col gap-0.5 border-border/60 px-5 py-4 not-first:border-t @sm/stats:not-first:border-l @sm/stats:not-first:border-t-0 dark:border-background @max-lg/stats:px-4 @max-sm/stats:grid @max-sm/stats:grid-cols-[minmax(0,1fr)_auto] @max-sm/stats:gap-x-3 @max-sm/stats:py-3">
      <span className="truncate text-ui-12 text-muted-foreground">{label}</span>
      <span className="flex min-w-0 items-baseline gap-1 @max-sm/stats:row-span-2 @max-sm/stats:self-center">
        <span
          className={cn(
            "truncate font-heading text-ui-21 font-semibold leading-tight tracking-[-0.02em] tabular-nums text-foreground",
          )}
        >
          {value}
        </span>
        {unit && (
          <span className="shrink-0 text-ui-12 text-muted-foreground">
            {unit}
          </span>
        )}
      </span>
      <span
        className="line-clamp-2 min-h-[1lh] [overflow-wrap:anywhere] text-ui-11p5 leading-snug text-muted-foreground"
        title={detailTitle}
      >
        {detail}
      </span>
    </div>
  );
}
