// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Surfaces every Benchmarks tab shares, taken from Train and the API monitor.

export const BENCH_CARD = "elevated-card bg-card";

/** Setup beside the results from tablet width up; a phone stacks them. */
export const BENCH_GRID =
  "grid grid-cols-1 items-start gap-6 @min-[640px]/bench:grid-cols-[clamp(calc(264px*var(--ui-space-scale,1)),30cqw,calc(320px*var(--ui-space-scale,1)))_minmax(0,1fr)]";

export const HAIRLINE = "border-border/60 dark:border-background";

/** Train's start button. */
export const RUN_BUTTON =
  "w-full justify-center rounded-full text-ui-13p5 font-semibold tracking-tight bg-action text-background shadow-sm hover:bg-action hover:opacity-90 disabled:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] disabled:text-muted-foreground disabled:shadow-none dark:disabled:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] transition-colors duration-200";

/** A long list in a popover scrolls instead of leaving the window. */
export const DETAILS_POPOVER =
  "max-h-[min(60vh,var(--radix-popover-content-available-height))] overflow-y-auto";
