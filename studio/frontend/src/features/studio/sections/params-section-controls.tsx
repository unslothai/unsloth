// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Slider } from "@/components/ui/slider";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement, ReactNode } from "react";

export function ParamsRow({
  label,
  htmlFor,
  tooltip,
  children,
}: {
  label: string;
  htmlFor?: string;
  tooltip?: ReactNode;
  children: ReactNode;
}): ReactElement {
  return (
    <div className="flex min-h-9 items-center justify-between">
      <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
        {htmlFor ? <label htmlFor={htmlFor}>{label}</label> : label}
        {tooltip && (
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <button
                type="button"
                className="text-foreground/70 hover:text-foreground"
              >
                <HugeiconsIcon
                  icon={InformationCircleIcon}
                  className="size-3"
                />
              </button>
            </TooltipTrigger>
            <TooltipContent>{tooltip}</TooltipContent>
          </Tooltip>
        )}
      </span>
      {children}
    </div>
  );
}

export function ParamsSliderRow({
  label,
  tooltip,
  value,
  onChange,
  min,
  max,
  step,
  format,
  disabled,
  testId,
}: {
  label: string;
  tooltip?: ReactNode;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step: number;
  format?: (value: number) => string;
  disabled?: boolean;
  testId?: string;
}): ReactElement {
  return (
    <ParamsRow label={label} tooltip={tooltip}>
      <div className="flex items-center gap-3">
        <Slider
          value={[value]}
          onValueChange={([nextValue]) => onChange(nextValue)}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          data-testid={testId ? `${testId}-slider` : undefined}
          className="w-32"
        />
        <input
          type="number"
          value={format ? format(value) : value}
          onChange={(event) => onChange(Number(event.target.value))}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          data-testid={testId ? `${testId}-input` : undefined}
          // w-12 fits 11px mono, not the 16px coarse-pointer focus-zoom floor.
          className="w-12 pointer-coarse:w-16 text-right font-mono text-xs font-medium bg-muted/50 border border-border rounded-full px-1.5 py-0.5 focus:outline-none focus:ring-1 focus:ring-ring disabled:opacity-50 [&::-webkit-inner-spin-button]:appearance-none"
        />
      </div>
    </ParamsRow>
  );
}
