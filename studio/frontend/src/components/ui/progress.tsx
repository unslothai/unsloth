// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { Progress as ProgressPrimitive } from "radix-ui";
import type * as React from "react";

import { cn } from "@/lib/utils";

function Progress({
  className,
  indicatorClassName,
  indeterminate = false,
  value,
  ...props
}: React.ComponentProps<typeof ProgressPrimitive.Root> & {
  indicatorClassName?: string;
  indeterminate?: boolean;
}) {
  return (
    <ProgressPrimitive.Root
      data-slot="progress"
      className={cn(
        "bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] h-3 rounded-full relative flex w-full items-center overflow-x-hidden",
        className,
      )}
      {...props}
      // Radix reads a missing value as indeterminate.
      value={indeterminate ? undefined : value}
    >
      <ProgressPrimitive.Indicator
        data-slot="progress-indicator"
        className={cn(
          "bg-control-accent",
          // tailwind-merge keeps both size-full and w-1/3.
          indeterminate
            ? "h-full w-1/3 loading-bar-slide"
            : "size-full flex-1 transition-all",
          indicatorClassName,
        )}
        style={
          indeterminate
            ? undefined
            : { transform: `translateX(-${100 - (value || 0)}%)` }
        }
      />
    </ProgressPrimitive.Root>
  );
}

function usageIndicatorClass(percent: number): string {
  if (percent >= 90) return "bg-[#df4530] dark:bg-[#ef5b40]";
  if (percent >= 70) return "bg-amber-500";
  return "bg-control-accent";
}

function UsageProgress({
  value,
  className,
  warns = true,
  ...props
}: Pick<React.ComponentProps<typeof Progress>, "aria-label" | "className"> & {
  value: number;
  /** False where full is normal, as VRAM is with a model loaded. */
  warns?: boolean;
}) {
  return (
    <Progress
      {...props}
      value={value}
      className={cn(
        "h-1.5 rounded-full bg-muted dark:bg-[rgb(0_0_0_/_calc(0.4*var(--contrast-wash-gain,1)))]",
        className,
      )}
      indicatorClassName={warns ? usageIndicatorClass(value) : "bg-control-accent"}
    />
  );
}

export { Progress, UsageProgress };
