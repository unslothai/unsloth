// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Spinner } from "@/components/ui/spinner";
import { cn } from "@/lib/utils";
import { CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

export function ConnectSteps({ steps, current, hint }: { steps: readonly string[]; current: number; hint?: string }) {
  return (
    <div className="mx-auto flex w-fit max-w-full flex-col gap-4 py-1" role="status" data-connect-step={current}>
      <ol className="flex flex-col gap-3.5">
        {steps.map((step, index) => (
          <li
            key={step}
            aria-current={index === current ? "step" : undefined}
            className={cn("flex items-center gap-2.5 text-sm transition-colors duration-300", index > current && "text-muted-foreground/60")}
          >
            <span className="flex size-5 shrink-0 items-center justify-center">
              {index < current ? (
                <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={2} className="size-5 text-primary motion-safe:animate-in motion-safe:zoom-in-50" />
              ) : index === current ? (
                <Spinner className="size-4" />
              ) : (
                <span className="size-1.5 rounded-full bg-current" />
              )}
            </span>
            <span className="min-w-0 truncate">{step}</span>
          </li>
        ))}
      </ol>
      {hint && <p className="max-w-xs ps-7.5 text-sm text-pretty text-muted-foreground">{hint}</p>}
    </div>
  );
}
