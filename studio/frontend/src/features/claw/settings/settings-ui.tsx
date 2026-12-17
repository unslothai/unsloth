// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement, ReactNode } from "react";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

// As Scheduled tasks' dialog: rows on one card; dark mode separates by fill, not outline.
export const CARD =
  "flex flex-col divide-y divide-border overflow-hidden rounded-[20px] border border-border dark:divide-y-0 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]";
export const BARE_SELECT =
  "-mr-1.5 h-9 w-auto gap-1.5 border-none bg-transparent px-3.5 text-ui-15 text-muted-foreground shadow-none hover:text-foreground focus-visible:ring-1 dark:bg-transparent";

export function SettingsSection({
  title,
  aside,
  children,
}: {
  title: string;
  aside?: ReactNode;
  children: ReactNode;
}): ReactElement {
  return (
    <section className="flex flex-col gap-2.5">
      <div className="flex min-h-8 items-center justify-between gap-3 px-1">
        <h3 className="font-heading text-ui-15 font-semibold">{title}</h3>
        {aside}
      </div>
      <div className={CARD}>{children}</div>
    </section>
  );
}

/** A label on the left, its control on the right, an optional note under both. */
export function SettingsRow({
  label,
  hint,
  description,
  children,
  className,
}: {
  label: ReactNode;
  hint?: string;
  description?: ReactNode;
  children?: ReactNode;
  className?: string;
}): ReactElement {
  return (
    <div className={className}>
      <div
        className={cn(
          "flex min-h-14 flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 py-2 [&>:last-child]:ms-auto",
          description && "pb-0",
        )}
      >
        {/* Shrinks before the control wraps under it; a wide control still takes its own line. */}
        <span className="flex min-w-0 flex-[1_1_12rem] items-center gap-1.5 text-ui-15 text-foreground">
          {label}
          {hint ? (
            <Tooltip>
              <TooltipTrigger asChild={true}>
                <button
                  type="button"
                  aria-label={hint}
                  className="relative inline-flex rounded text-muted-foreground transition-colors after:absolute after:-inset-1.5 after:content-[''] hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                >
                  <HugeiconsIcon icon={InformationCircleIcon} className="size-[var(--ui-icon-size-hint)]" />
                </button>
              </TooltipTrigger>
              <TooltipContent className="max-w-[calc(300px*var(--ui-space-scale,1))] text-ui-11 leading-snug">
                {hint}
              </TooltipContent>
            </Tooltip>
          ) : null}
        </span>
        {children}
      </div>
      {description ? (
        <div className="px-5 pt-1 pb-3 text-ui-13 leading-snug text-muted-foreground">{description}</div>
      ) : null}
    </div>
  );
}
