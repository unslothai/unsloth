// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon } from "@hugeicons/react";

interface CopyableErrorChipProps {
  message: string;
  className?: string;
}

export function CopyableErrorChip({
  message,
  className,
}: CopyableErrorChipProps) {
  const { copied, copy } = useCopyFeedback(1800);

  return (
    <Popover>
      <PopoverTrigger asChild={true}>
        {/* No aria-label: the visible text names the button, so readers get the untruncated error. */}
        <button
          type="button"
          className={cn(
            "flex max-w-[calc(28rem*var(--ui-space-scale,1))] min-w-0 cursor-pointer items-center rounded-full text-left text-xs text-destructive transition-colors hover:bg-destructive/10 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
            className,
          )}
        >
          <span className="min-w-0 flex-1 truncate">{message}</span>
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        side="bottom"
        className="w-[min(36rem,calc(100vw-1rem))] gap-2"
      >
        <div className="flex items-start justify-between gap-2">
          <span className="text-xs font-medium text-destructive">Error</span>
          <button
            type="button"
            onClick={() => void copy(message)}
            aria-label={copied ? "Copied" : "Copy error message"}
            className={cn(
              "btn-fill inline-flex items-center gap-1 rounded-full px-2 py-1 text-ui-11 text-muted-foreground transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
              copied && "text-emerald-600 dark:text-emerald-500",
            )}
          >
            <HugeiconsIcon
              icon={copied ? Tick02Icon : Copy01Icon}
              className="size-3.5"
            />
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
        <p className="max-h-64 overflow-y-auto select-text whitespace-pre-wrap wrap-break-word text-xs text-destructive">
          {message}
        </p>
      </PopoverContent>
    </Popover>
  );
}
